"""
MoLFormer-based neural network models for docking score prediction.

All three variants (MoLFormer, EnhancedMoLFormer, AdvancedMoLFormer) load the
IBM MoLFormer-XL pre-trained transformer as their backbone and attach a custom
classification head for binary docking activity prediction.

The tokenizer is stored as ``model.tokenizer`` to keep it collocated with the
model and avoid passing it through the call stack separately.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_SMILES_MODEL = "ibm/MoLFormer-XL-both-10pct"


def _load_molformer_backbone() -> tuple:
    """Load the shared MoLFormer tokenizer and base model."""
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(_SMILES_MODEL, trust_remote_code=True)
    base_model = AutoModel.from_pretrained(
        _SMILES_MODEL, deterministic_eval=True, trust_remote_code=True
    )
    return tokenizer, base_model


class MoLFormer(nn.Module):
    """MoLFormer backbone with a two-layer MLP head.

    Architecture: MoLFormer → mean-pool → FC(768→64) → ReLU → Dropout → FC(64→2).

    Args:
        dropout_rate: Dropout probability on the classification head. Default 0.1.
    """

    def __init__(self, dropout_rate: float = 0.1) -> None:
        super().__init__()
        self.tokenizer, self.base_model = _load_molformer_backbone()
        hidden = self.base_model.config.hidden_size
        self.fc1 = nn.Linear(hidden, 64)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.fc2 = nn.Linear(64, 2)

    def freeze_base_model(self) -> None:
        """Freeze all base model parameters; keep the head trainable."""
        for param in self.base_model.parameters():
            param.requires_grad = False

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.base_model(input_ids, attention_mask=attention_mask).last_hidden_state
        pooled = hidden.mean(dim=1)
        x = F.relu(self.fc1(pooled))
        x = self.dropout(x)
        return self.fc2(x)


class EnhancedMoLFormer(nn.Module):
    """MoLFormer with attention pooling and a highway network head.

    Architecture:
        MoLFormer → attention-pool → FC(768→2304) → GELU → LayerNorm →
        Highway → FC(2304→768) → GELU → LayerNorm → Dropout → FC(768→2).

    Args:
        dropout_rate: Dropout probability. Default 0.1.
    """

    def __init__(self, dropout_rate: float = 0.1) -> None:
        super().__init__()
        self.tokenizer, self.base_model = _load_molformer_backbone()
        hidden = self.base_model.config.hidden_size
        inter = 3 * hidden

        self.attention_layer = nn.Linear(hidden, 1)
        self.fc1 = nn.Linear(hidden, inter)
        self.norm1 = nn.LayerNorm(inter)
        self.highway_gate = nn.Linear(inter, inter)
        self.highway_layer = nn.Linear(inter, inter)
        self.fc2 = nn.Linear(inter, hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.fc3 = nn.Linear(hidden, 2)

    def freeze_base_model(self) -> None:
        for param in self.base_model.parameters():
            param.requires_grad = False

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.base_model(input_ids, attention_mask=attention_mask).last_hidden_state
        attn_w = torch.softmax(self.attention_layer(hidden), dim=1)
        pooled = (attn_w * hidden).sum(dim=1)
        x = self.norm1(F.gelu(self.fc1(pooled)))
        gate = torch.sigmoid(self.highway_gate(x))
        x = gate * F.gelu(self.highway_layer(x)) + (1 - gate) * x
        x = self.norm2(F.gelu(self.fc2(x)))
        x = self.dropout(x)
        return self.fc3(x)


class AdvancedMoLFormer(nn.Module):
    """MoLFormer with DenseNet connections, multi-head self-attention, and residual blocks.

    Architecture:
        MoLFormer → attention-pool → DenseNet (3 layers) → linear projection →
        8-head self-attention → 2× residual blocks →
        FC(768→3072) → LayerNorm → FC(3072→768) → LayerNorm → Dropout → FC(768→2).

    Args:
        dropout_rate: Dropout probability. Default 0.5.
        num_dense_layers: Number of dense connection layers. Default 3.
    """

    def __init__(self, dropout_rate: float = 0.5, num_dense_layers: int = 3) -> None:
        super().__init__()
        self.tokenizer, self.base_model = _load_molformer_backbone()
        hidden = self.base_model.config.hidden_size
        inter = 4 * hidden

        self.attention_layer = nn.Linear(hidden, 1)
        self.dense_layers = nn.ModuleList([
            nn.Linear(hidden + i * hidden, hidden) for i in range(num_dense_layers)
        ])
        self.project_dense = nn.Linear(hidden * (1 + num_dense_layers), hidden)
        self.multihead_attention = nn.MultiheadAttention(
            embed_dim=hidden, num_heads=8, dropout=dropout_rate, batch_first=True
        )
        self.residual_blocks = nn.Sequential(
            self._residual_block(hidden, inter, dropout_rate),
            self._residual_block(hidden, inter, dropout_rate),
        )
        self.fc1 = nn.Linear(hidden, inter)
        self.norm1 = nn.LayerNorm(inter)
        self.fc2 = nn.Linear(inter, hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.output_layer = nn.Linear(hidden, 2)

    @staticmethod
    def _residual_block(in_dim: int, out_dim: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.PReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(out_dim, in_dim),
            nn.LayerNorm(in_dim),
            nn.PReLU(),
        )

    def freeze_base_model(self) -> None:
        for param in self.base_model.parameters():
            param.requires_grad = False

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        base_out = self.base_model(input_ids, attention_mask=attention_mask).last_hidden_state
        attn_w = torch.softmax(self.attention_layer(base_out), dim=1)
        pooled = (attn_w * base_out).sum(dim=1)

        # DenseNet connections
        dense = pooled
        for layer in self.dense_layers:
            dense = torch.cat([dense, layer(dense)], dim=1)
        dense = self.project_dense(dense)

        # Multi-head self-attention
        att_out, _ = self.multihead_attention(
            dense.unsqueeze(1), dense.unsqueeze(1), dense.unsqueeze(1)
        )
        x = att_out.squeeze(1)

        # Residual blocks
        x = self.residual_blocks(x)

        # Classification head
        x = self.norm1(torch.relu(self.fc1(x)))
        x = self.norm2(torch.relu(self.fc2(x)))
        x = self.dropout(x)
        return self.output_layer(x)
