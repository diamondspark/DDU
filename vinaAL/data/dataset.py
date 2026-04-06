"""
PyTorch Dataset classes for the vinaAL pipeline.
"""
from __future__ import annotations

from typing import Dict

import torch
from torch.utils.data import Dataset


class MolFormerDataset(Dataset):
    """Dataset wrapping pre-tokenised MoLFormer inputs and labels.

    Args:
        inputs: Dict with ``input_ids`` and ``attention_mask`` tensors as
            returned by a HuggingFace tokenizer.
        labels: 1-D long tensor of class labels.
    """

    def __init__(self, inputs: Dict[str, torch.Tensor], labels: torch.Tensor) -> None:
        self.inputs = inputs
        self.labels = labels

    def __len__(self) -> int:
        return len(self.inputs["input_ids"])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": self.inputs["input_ids"][idx],
            "attention_mask": self.inputs["attention_mask"][idx],
            "labels": self.labels[idx],
        }
