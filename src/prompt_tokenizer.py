"""
Shared Prompt Tokenizer: maps point/box/text into uniform constraint tokens.

Type-specific stems → shared projector → common token space R^{K×D}
"""
import torch
import torch.nn as nn
import numpy as np


class FourierFeatures(nn.Module):
    def __init__(self, input_dim: int, num_frequencies: int = 64):
        super().__init__()
        self.num_frequencies = num_frequencies
        self.register_buffer(
            "freq_bands",
            torch.linspace(1.0, num_frequencies, num_frequencies) * np.pi,
        )
        self.output_dim = input_dim * num_frequencies * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, input_dim)
        x_expanded = x.unsqueeze(-1) * self.freq_bands  # (B, input_dim, F)
        return torch.cat([x_expanded.sin(), x_expanded.cos()], dim=-1).flatten(1)


class PointStem(nn.Module):
    def __init__(self, spatial_dim: int = 3, embed_dim: int = 256):
        super().__init__()
        self.fourier = FourierFeatures(spatial_dim, num_frequencies=32)
        self.mlp = nn.Sequential(
            nn.Linear(self.fourier.output_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        # coords: (B, 3) normalized to [0, 1]
        feat = self.fourier(coords)
        return self.mlp(feat)  # (B, D)


class BoxStem(nn.Module):
    def __init__(self, spatial_dim: int = 3, embed_dim: int = 256):
        super().__init__()
        # box = (center_x, center_y, center_z, size_x, size_y, size_z)
        self.fourier = FourierFeatures(spatial_dim * 2, num_frequencies=32)
        self.mlp = nn.Sequential(
            nn.Linear(self.fourier.output_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, box: torch.Tensor) -> torch.Tensor:
        # box: (B, 6) — center + size, normalized to [0, 1]
        feat = self.fourier(box)
        return self.mlp(feat)  # (B, D)


class TextStem(nn.Module):
    def __init__(self, text_embed_dim: int = 512, embed_dim: int = 256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(text_embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, text_embedding: torch.Tensor) -> torch.Tensor:
        # text_embedding: (B, text_embed_dim) from frozen BiomedCLIP
        return self.proj(text_embedding)  # (B, D)


class SharedPromptTokenizer(nn.Module):
    def __init__(
        self,
        embed_dim: int = 256,
        num_tokens: int = 4,
        spatial_dim: int = 3,
        text_embed_dim: int = 512,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_tokens = num_tokens

        self.point_stem = PointStem(spatial_dim, embed_dim)
        self.box_stem = BoxStem(spatial_dim, embed_dim)
        self.text_stem = TextStem(text_embed_dim, embed_dim)

        # Shared projector
        self.shared_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim * num_tokens),
        )

        # Learned prompt-type embeddings
        self.type_embeddings = nn.Embedding(3, embed_dim)  # 0=point, 1=box, 2=text

    def forward(
        self, prompt_type: str, prompt_data: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            prompt_type: one of "point", "box", "text"
            prompt_data: type-specific input tensor
        Returns:
            tokens: (B, K, D) uniform constraint tokens
        """
        if prompt_type == "point":
            stem_out = self.point_stem(prompt_data)
            type_idx = 0
        elif prompt_type == "box":
            stem_out = self.box_stem(prompt_data)
            type_idx = 1
        elif prompt_type == "text":
            stem_out = self.text_stem(prompt_data)
            type_idx = 2
        else:
            raise ValueError(f"Unknown prompt type: {prompt_type}")

        # Shared projection → K tokens
        tokens = self.shared_proj(stem_out)  # (B, K*D)
        B = tokens.shape[0]
        tokens = tokens.view(B, self.num_tokens, self.embed_dim)  # (B, K, D)

        # Add type embedding
        type_emb = self.type_embeddings(
            torch.tensor(type_idx, device=tokens.device)
        )  # (D,)
        tokens = tokens + type_emb.unsqueeze(0).unsqueeze(0)

        return tokens
