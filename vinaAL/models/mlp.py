"""
MLP-based docking models that operate on Morgan fingerprint inputs.

All models expose ``mc_dropout_forward`` for MC-Dropout uncertainty estimation
and an optional ``last=True`` flag on ``forward`` to return intermediate
embeddings alongside logits.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DockingModel3K(nn.Module):
    """Shallow MLP (2048→2000→1000→512→32→2) for binary docking classification.

    Args:
        input_size: Dimension of input fingerprint. Default 2048.
        p: MC-Dropout probability. Default 0.1.
    """

    def __init__(self, input_size: int = 2048, p: float = 0.1) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_size, 2000)
        self.fc2 = nn.Linear(2000, 1000)
        self.fc3 = nn.Linear(1000, 512)
        self.fc4 = nn.Linear(512, 32)
        self.fc5 = nn.Linear(32, 2)
        self.dropout = nn.Dropout(p)

    def get_embedding_dim(self) -> int:
        return 32

    def forward(self, x: torch.Tensor, last: bool = False):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc4(F.relu(self.fc3(F.relu(self.fc2(x))))))
        emb = self.dropout(x)
        logits = self.fc5(emb)
        return (logits, emb) if last else logits

    def mc_dropout_forward(
        self, x: torch.Tensor, n_iter: int = 10
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run ``n_iter`` stochastic forward passes for uncertainty estimation.

        Returns:
            (mean_prediction, std_prediction) tensors of shape (batch, 2).
        """
        self.train()
        preds = torch.stack([self.forward(x) for _ in range(n_iter)], dim=0)
        self.eval()
        return preds.mean(dim=0), preds.std(dim=0)


class DockingModel6K(nn.Module):
    """Deeper MLP (2048→6000→…→128→2) with BN and a residual connection.

    Args:
        input_size: Dimension of input fingerprint. Default 2048.
        p: MC-Dropout probability. Default 0.5.
    """

    def __init__(self, input_size: int = 2048, p: float = 0.5) -> None:
        super().__init__()
        self.input_layer = nn.Linear(input_size, 6000)
        self.bn1 = nn.BatchNorm1d(6000)
        self.fc1 = nn.Linear(6000, 6000)
        self.bn2 = nn.BatchNorm1d(6000)
        self.fc2 = nn.Linear(6000, 4000)
        self.bn3 = nn.BatchNorm1d(4000)
        self.fc3 = nn.Linear(4000, 3000)
        self.bn4 = nn.BatchNorm1d(3000)
        self.fc4 = nn.Linear(3000, 1500)
        self.bn5 = nn.BatchNorm1d(1500)
        self.fc5 = nn.Linear(1500, 512)
        self.bn6 = nn.BatchNorm1d(512)
        self.fc6 = nn.Linear(512, 128)
        self.bn7 = nn.BatchNorm1d(128)
        self.output_layer = nn.Linear(128, 2)
        self.dropout = nn.Dropout(p)

    def get_embedding_dim(self) -> int:
        return 128

    def forward(self, x: torch.Tensor, last: bool = False):
        x = F.relu(self.bn1(self.input_layer(x)))
        x = self.dropout(x)
        x1 = F.relu(self.bn2(self.fc1(x)))
        x = x + self.dropout(x1)           # residual
        x = F.relu(self.bn3(self.fc2(x)))
        x = F.relu(self.bn4(self.fc3(x)))
        x = F.relu(self.bn5(self.fc4(x)))
        x = F.relu(self.bn6(self.fc5(x)))
        x = F.relu(self.bn7(self.fc6(x)))
        emb = self.dropout(x)
        logits = self.output_layer(emb)
        return (logits, emb) if last else logits

    def mc_dropout_forward(
        self, x: torch.Tensor, n_iter: int = 10
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.train()
        preds = torch.stack([self.forward(x) for _ in range(n_iter)], dim=0)
        self.eval()
        return preds.mean(dim=0), preds.std(dim=0)


class DockingModelTx(nn.Module):
    """Transformer-inspired MLP with self-attention encoder blocks and a highway network.

    Args:
        input_size: Dimension of input fingerprint. Default 2048.
        p: Dropout probability. Default 0.5.
    """

    def __init__(self, input_size: int = 2048, p: float = 0.5) -> None:
        super().__init__()
        self.input_layer = nn.Linear(input_size, 2048)
        self.bn1 = nn.BatchNorm1d(2048)
        self.encoder_block1 = self._make_encoder(2048, num_heads=8, dropout=0.1)
        self.encoder_block2 = self._make_encoder(2048, num_heads=8, dropout=0.1)
        self.highway_layer = nn.Linear(2048, 2048)
        self.highway_gate = nn.Linear(2048, 2048)
        self.fc1 = nn.Linear(2048, 1024)
        self.bn2 = nn.BatchNorm1d(1024)
        self.fc2 = nn.Linear(1024, 512)
        self.bn3 = nn.BatchNorm1d(512)
        self.fc3 = nn.Linear(512, 128)
        self.bn4 = nn.BatchNorm1d(128)
        self.output_layer = nn.Linear(128, 2)
        self.dropout = nn.Dropout(p)

    @staticmethod
    def _make_encoder(dim: int, num_heads: int, dropout: float) -> nn.ModuleList:
        return nn.ModuleList([
            nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True),
            nn.LayerNorm(dim),
            nn.Sequential(
                nn.Linear(dim, 4 * dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(4 * dim, dim),
                nn.Dropout(dropout),
            ),
            nn.LayerNorm(dim),
        ])

    def _encode(self, x: torch.Tensor, block: nn.ModuleList) -> torch.Tensor:
        attn, ln1, ffn, ln2 = block
        x_att, _ = attn(x.unsqueeze(1), x.unsqueeze(1), x.unsqueeze(1))
        x = x_att.squeeze(1)
        x = ln2(x + ffn(ln1(x)))
        return x

    def forward(self, x: torch.Tensor, last: bool = False):
        x = F.relu(self.bn1(self.input_layer(x)))
        x = self.dropout(x)
        x = self._encode(x, self.encoder_block1)
        x = self._encode(x, self.encoder_block2)
        gate = torch.sigmoid(self.highway_gate(x))
        x = gate * F.relu(self.highway_layer(x)) + (1 - gate) * x
        x = F.relu(self.bn2(self.fc1(x)))
        x = F.relu(self.bn3(self.fc2(x)))
        x = F.relu(self.bn4(self.fc3(x)))
        emb = self.dropout(x)
        logits = self.output_layer(emb)
        return (logits, emb) if last else logits

    def mc_dropout_forward(
        self, x: torch.Tensor, n_iter: int = 10
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.train()
        preds = torch.stack([self.forward(x) for _ in range(n_iter)], dim=0)
        self.eval()
        return preds.mean(dim=0), preds.std(dim=0)
