"""
CPAR Segmentation Model

Architecture: nnUNet-style encoder-decoder + prompt fusion via cross-attention + FiLM
Intentionally simple — the contribution is the loss, not the architecture.
"""
import torch
import torch.nn as nn
from .prompt_tokenizer import SharedPromptTokenizer


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, ndim: int = 3):
        super().__init__()
        Conv = nn.Conv3d if ndim == 3 else nn.Conv2d
        Norm = nn.InstanceNorm3d if ndim == 3 else nn.InstanceNorm2d
        self.block = nn.Sequential(
            Conv(in_ch, out_ch, 3, padding=1),
            Norm(out_ch),
            nn.LeakyReLU(0.01, inplace=True),
            Conv(out_ch, out_ch, 3, padding=1),
            Norm(out_ch),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, ndim: int = 3):
        super().__init__()
        Pool = nn.MaxPool3d if ndim == 3 else nn.MaxPool2d
        self.pool = Pool(2)
        self.conv = ConvBlock(in_ch, out_ch, ndim)

    def forward(self, x):
        return self.conv(self.pool(x))


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, ndim: int = 3):
        super().__init__()
        ConvT = nn.ConvTranspose3d if ndim == 3 else nn.ConvTranspose2d
        self.up = ConvT(in_ch, out_ch, 2, stride=2)
        self.conv = ConvBlock(out_ch * 2, out_ch, ndim)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation conditioned on prompt tokens."""

    def __init__(self, feature_dim: int, cond_dim: int):
        super().__init__()
        self.gamma_proj = nn.Linear(cond_dim, feature_dim)
        self.beta_proj = nn.Linear(cond_dim, feature_dim)

    def forward(self, features: torch.Tensor, condition: torch.Tensor):
        # features: (B, C, *spatial)
        # condition: (B, cond_dim)
        gamma = self.gamma_proj(condition).unsqueeze(-1)  # (B, C, 1)
        beta = self.beta_proj(condition).unsqueeze(-1)  # (B, C, 1)

        # Reshape for spatial dims
        spatial_dims = features.dim() - 2
        for _ in range(spatial_dims - 1):
            gamma = gamma.unsqueeze(-1)
            beta = beta.unsqueeze(-1)

        return features * (1 + gamma) + beta


class PromptCrossAttention(nn.Module):
    """Cross-attention between image features and prompt tokens at bottleneck."""

    def __init__(self, feature_dim: int, prompt_dim: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (feature_dim // num_heads) ** -0.5

        self.q_proj = nn.Linear(feature_dim, feature_dim)
        self.k_proj = nn.Linear(prompt_dim, feature_dim)
        self.v_proj = nn.Linear(prompt_dim, feature_dim)
        self.out_proj = nn.Linear(feature_dim, feature_dim)
        self.norm = nn.LayerNorm(feature_dim)

    def forward(self, features: torch.Tensor, prompt_tokens: torch.Tensor):
        """
        features: (B, C, *spatial) — flatten spatial for attention
        prompt_tokens: (B, K, D)
        """
        B, C = features.shape[:2]
        spatial_shape = features.shape[2:]
        N = 1
        for s in spatial_shape:
            N *= s

        # Flatten spatial
        feat_flat = features.flatten(2).transpose(1, 2)  # (B, N, C)

        q = self.q_proj(feat_flat)  # (B, N, C)
        k = self.k_proj(prompt_tokens)  # (B, K, C)
        v = self.v_proj(prompt_tokens)  # (B, K, C)

        # Multi-head attention
        head_dim = C // self.num_heads
        q = q.view(B, N, self.num_heads, head_dim).transpose(1, 2)
        k = k.view(B, -1, self.num_heads, head_dim).transpose(1, 2)
        v = v.view(B, -1, self.num_heads, head_dim).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)

        out = self.out_proj(out)
        out = self.norm(out + feat_flat)

        # Reshape back
        return out.transpose(1, 2).view(B, C, *spatial_shape)


class CPARSegModel(nn.Module):
    """
    nnUNet-style encoder-decoder with prompt fusion.
    Supports point, box, and text prompts via SharedPromptTokenizer.
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 32,
        num_levels: int = 4,
        prompt_dim: int = 256,
        num_prompt_tokens: int = 4,
        spatial_dim: int = 3,
        text_embed_dim: int = 512,
    ):
        super().__init__()
        self.spatial_dim = spatial_dim
        self.prompt_dim = prompt_dim

        # Prompt tokenizer
        self.prompt_tokenizer = SharedPromptTokenizer(
            embed_dim=prompt_dim,
            num_tokens=num_prompt_tokens,
            spatial_dim=spatial_dim,
            text_embed_dim=text_embed_dim,
        )

        # Encoder
        channels = [base_channels * (2**i) for i in range(num_levels + 1)]
        self.init_conv = ConvBlock(in_channels, channels[0], spatial_dim)
        self.encoders = nn.ModuleList(
            [DownBlock(channels[i], channels[i + 1], spatial_dim) for i in range(num_levels)]
        )

        # Bottleneck prompt fusion
        bottleneck_ch = channels[-1]
        self.prompt_cross_attn = PromptCrossAttention(
            bottleneck_ch, prompt_dim, num_heads=4
        )

        # Decoder with FiLM conditioning in deepest 2 levels
        self.decoders = nn.ModuleList()
        self.film_layers = nn.ModuleList()
        for i in range(num_levels):
            dec_in = channels[num_levels - i]
            dec_out = channels[num_levels - i - 1]
            self.decoders.append(UpBlock(dec_in, dec_out, spatial_dim))
            if i < 2:  # FiLM in 2 deepest decoder stages
                self.film_layers.append(FiLMLayer(dec_out, prompt_dim))
            else:
                self.film_layers.append(None)

        # Output head
        Conv = nn.Conv3d if spatial_dim == 3 else nn.Conv2d
        self.out_conv = Conv(channels[0], 1, 1)

        # Prompt pooling for FiLM conditioning
        self.prompt_pool = nn.Sequential(
            nn.Linear(prompt_dim * num_prompt_tokens, prompt_dim),
            nn.GELU(),
        )

    def forward(
        self, image: torch.Tensor, prompt_type: str, prompt_data: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            image: (B, 1, *spatial)
            prompt_type: "point", "box", or "text"
            prompt_data: type-specific tensor
        Returns:
            logits: (B, 1, *spatial)
        """
        # Encode prompt
        prompt_tokens = self.prompt_tokenizer(prompt_type, prompt_data)  # (B, K, D)
        prompt_pooled = self.prompt_pool(prompt_tokens.flatten(1))  # (B, D)

        # Encoder
        skips = []
        x = self.init_conv(image)
        skips.append(x)
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)

        # Bottleneck prompt fusion
        x = self.prompt_cross_attn(x, prompt_tokens)

        # Decoder with FiLM
        for i, (dec, film) in enumerate(zip(self.decoders, self.film_layers)):
            skip = skips[-(i + 2)]
            x = dec(x, skip)
            if film is not None:
                x = film(x, prompt_pooled)

        return self.out_conv(x)
