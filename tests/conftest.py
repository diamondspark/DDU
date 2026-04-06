"""Shared pytest fixtures for vinaAL tests."""
from __future__ import annotations

import numpy as np
import pytest
import torch

# ---------------------------------------------------------------------------
# Small synthetic SMILES for unit tests (no external data required)
# ---------------------------------------------------------------------------
SMILES_VALID = [
    "CC(=O)OC1=CC=CC=C1C(=O)O",    # aspirin
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", # caffeine
    "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",  # testosterone
    "c1ccccc1",                       # benzene
    "CCO",                            # ethanol
]
SMILES_INVALID = ["not_a_smiles", "###", ""]

# Docking scores (kcal/mol) — lower is better; below -7 = "active"
SCORES_MIXED = [-8.5, -9.1, -5.2, -6.8, -7.3, -4.1, -8.0, -3.9]
CUTOFF = -7.0


@pytest.fixture
def valid_smiles():
    return SMILES_VALID.copy()


@pytest.fixture
def mixed_smiles():
    return SMILES_VALID + SMILES_INVALID


@pytest.fixture
def docking_scores():
    return SCORES_MIXED.copy()


@pytest.fixture
def binary_labels():
    return [1 if s < CUTOFF else 0 for s in SCORES_MIXED]


@pytest.fixture
def prob_matrix():
    """Batch of 6 softmax probability vectors (class 0, class 1)."""
    rng = np.random.default_rng(42)
    raw = rng.dirichlet(alpha=[1, 1], size=6)
    return raw.astype(np.float32)


@pytest.fixture
def mc_predictions(prob_matrix):
    """Simulated 3 MC-Dropout passes: shape (3, 6, 2)."""
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.05, size=(3,) + prob_matrix.shape).astype(np.float32)
    raw = np.clip(prob_matrix[None] + noise, 1e-6, 1.0)
    raw /= raw.sum(axis=-1, keepdims=True)
    return raw


@pytest.fixture
def small_mlp():
    """Tiny DockingModel3K for CPU-only tests."""
    from vinaAL.models.mlp import DockingModel3K
    return DockingModel3K(input_size=8, p=0.1)


@pytest.fixture
def fingerprint_batch():
    """Small random fingerprint batch (4 × 8)."""
    rng = np.random.default_rng(7)
    return torch.tensor(rng.random((4, 8)).astype(np.float32))
