"""
Custom loss functions for imbalanced classification.
"""
from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal Loss for addressing class imbalance in binary classification.

    Introduced in "Focal Loss for Dense Object Detection" (Lin et al., 2017).
    Down-weights easy examples to focus training on hard negatives.

    Args:
        alpha: Class-balance weight for the rare (positive) class. Default 0.25.
        gamma: Focusing parameter. Higher → more focus on hard examples. Default 2.0.
        reduction: ``'mean'`` | ``'sum'`` | ``'none'``. Default ``'mean'``.
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        reduction: Literal["mean", "sum", "none"] = "mean",
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss.

        Args:
            logits: Raw model outputs of shape ``(batch, num_classes)``.
            targets: Ground-truth class indices of shape ``(batch,)``.

        Returns:
            Scalar loss (or per-sample tensor when ``reduction='none'``).
        """
        probs = F.softmax(logits, dim=1)
        targets_oh = F.one_hot(targets, num_classes=logits.size(1)).float()
        pt = (targets_oh * probs).sum(dim=1)
        loss = -self.alpha * ((1 - pt) ** self.gamma) * torch.log(pt + 1e-6)
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss
