"""
CPAR Loss: Cross-Prompt Agreement Regularization

L_total = L_seg + lambda_cpar * L_CPAR

L_CPAR = (1/C(|M|,2)) * sum_{m<n} JS(q_m, q_n)
JS(a,b) = 0.5*KL(a||u) + 0.5*KL(b||u), u=(a+b)/2
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class SegmentationLoss(nn.Module):
    def __init__(self, lambda_dice: float = 1.0, lambda_bce: float = 1.0):
        super().__init__()
        self.lambda_dice = lambda_dice
        self.lambda_bce = lambda_bce

    def dice_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_flat = pred.flatten(1)
        target_flat = target.flatten(1)
        intersection = (pred_flat * target_flat).sum(1)
        return 1 - (2 * intersection + 1) / (
            pred_flat.sum(1) + target_flat.sum(1) + 1
        )

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, 1, *spatial) raw logits
            target: (B, 1, *spatial) binary mask
        """
        pred = torch.sigmoid(logits)
        dice = self.dice_loss(pred, target).mean()
        bce = F.binary_cross_entropy_with_logits(logits, target)
        return self.lambda_dice * dice + self.lambda_bce * bce


class CPARLoss(nn.Module):
    """
    Cross-Prompt Agreement Regularization via Jensen-Shannon divergence.
    """

    def __init__(self, temperature: float = 1.0, eps: float = 1e-6):
        super().__init__()
        self.temperature = temperature
        self.eps = eps

    def js_divergence(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Voxelwise JS divergence between two probability maps."""
        # Clamp for numerical stability
        p = p.clamp(self.eps, 1 - self.eps)
        q = q.clamp(self.eps, 1 - self.eps)
        m = 0.5 * (p + q)

        kl_pm = p * torch.log(p / m) + (1 - p) * torch.log((1 - p) / (1 - m))
        kl_qm = q * torch.log(q / m) + (1 - q) * torch.log((1 - q) / (1 - m))

        return 0.5 * (kl_pm + kl_qm).mean()

    def forward(self, logits_list: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            logits_list: list of logit maps from different prompt types
                         each (B, 1, *spatial)
        Returns:
            CPAR loss (scalar)
        """
        probs = [torch.sigmoid(l / self.temperature) for l in logits_list]
        n = len(probs)
        if n < 2:
            return torch.tensor(0.0, device=logits_list[0].device)

        loss = torch.tensor(0.0, device=logits_list[0].device)
        count = 0
        for i in range(n):
            for j in range(i + 1, n):
                loss = loss + self.js_divergence(probs[i], probs[j])
                count += 1

        return loss / count
