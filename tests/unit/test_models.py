"""Unit tests for neural network models (CPU only, no GPU required)."""
from __future__ import annotations

import torch
import pytest

from vinaAL.models.mlp import DockingModel3K, DockingModel6K, DockingModelTx


INPUT_DIM = 16   # small for fast CPU tests
BATCH = 4


@pytest.fixture
def batch():
    return torch.randn(BATCH, INPUT_DIM)


class TestDockingModel3K:
    def test_forward_shape(self, batch):
        model = DockingModel3K(input_size=INPUT_DIM, p=0.0)
        model.eval()
        out = model(batch)
        assert out.shape == (BATCH, 2)

    def test_forward_last_flag(self, batch):
        model = DockingModel3K(input_size=INPUT_DIM, p=0.0)
        model.eval()
        logits, emb = model(batch, last=True)
        assert logits.shape == (BATCH, 2)
        assert emb.shape == (BATCH, model.get_embedding_dim())

    def test_mc_dropout_returns_mean_std(self, batch):
        model = DockingModel3K(input_size=INPUT_DIM, p=0.5)
        mean, std = model.mc_dropout_forward(batch, n_iter=5)
        assert mean.shape == (BATCH, 2)
        assert std.shape == (BATCH, 2)

    def test_no_nan_in_output(self, batch):
        model = DockingModel3K(input_size=INPUT_DIM, p=0.0)
        model.eval()
        out = model(batch)
        assert not torch.isnan(out).any()


class TestDockingModel6K:
    def test_forward_shape(self):
        model = DockingModel6K(input_size=INPUT_DIM, p=0.0)
        model.eval()
        x = torch.randn(BATCH, INPUT_DIM)
        assert model(x).shape == (BATCH, 2)

    def test_embedding_dim(self):
        model = DockingModel6K(input_size=INPUT_DIM)
        assert model.get_embedding_dim() == 128


class TestDockingModelTx:
    def test_forward_shape(self):
        model = DockingModelTx(input_size=INPUT_DIM, p=0.0)
        model.eval()
        x = torch.randn(BATCH, INPUT_DIM)
        assert model(x).shape == (BATCH, 2)

    def test_mc_dropout(self):
        model = DockingModelTx(input_size=INPUT_DIM, p=0.5)
        x = torch.randn(BATCH, INPUT_DIM)
        mean, std = model.mc_dropout_forward(x, n_iter=3)
        assert mean.shape == (BATCH, 2)
