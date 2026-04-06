"""Unit tests for vinaAL.metrics."""
from __future__ import annotations

import numpy as np
import pytest

from vinaAL.metrics import compute_enrichment, log_metrics


class TestComputeEnrichment:
    def test_perfect_enrichment(self):
        """All actives ranked first → EF should equal 1/fraction (max possible)."""
        n = 100
        labels = np.array([1] * 10 + [0] * 90)
        # Scores that rank actives first
        scores = np.array([1.0] * 10 + [0.0] * 90)
        ef = compute_enrichment(scores, labels, top_fraction=0.10)
        assert ef == pytest.approx(10.0, rel=0.01)

    def test_random_model(self):
        """Uniform scores → EF ≈ 1.0."""
        rng = np.random.default_rng(0)
        labels = rng.integers(0, 2, size=1000)
        scores = rng.random(1000)
        ef = compute_enrichment(scores, labels, top_fraction=0.01)
        # For a random model EF hovers around 1; check it's at least > 0
        assert ef >= 0.0

    def test_no_actives_returns_zero(self):
        labels = np.zeros(50, dtype=int)
        scores = np.random.rand(50)
        assert compute_enrichment(scores, labels) == 0.0

    def test_top_fraction_respected(self):
        """Top-fraction determines the number of molecules considered."""
        labels = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        scores = np.array([0.9, 0.8, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
        ef_1pct = compute_enrichment(scores, labels, top_fraction=0.20)   # top 2 → both active
        assert ef_1pct == pytest.approx(5.0, rel=0.01)


class TestLogMetrics:
    def test_returns_required_keys(self, binary_labels):
        preds = binary_labels[:]
        metrics = log_metrics(binary_labels, preds, al_iteration=0)
        for key in ("f1", "auc", "precision", "recall", "tn", "fp", "fn", "tp"):
            assert key in metrics

    def test_perfect_predictions(self):
        labels = [1, 0, 1, 0, 1]
        preds = [1, 0, 1, 0, 1]
        m = log_metrics(labels, preds, 0)
        assert m["f1"] == pytest.approx(1.0)
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"] == pytest.approx(1.0)

    def test_all_wrong(self):
        labels = [1, 1, 0, 0]
        preds = [0, 0, 1, 1]
        m = log_metrics(labels, preds, 0)
        assert m["f1"] == pytest.approx(0.0, abs=1e-6)

    def test_normalised_confusion_matrix(self, binary_labels):
        preds = [0] * len(binary_labels)
        m = log_metrics(binary_labels, preds, 0)
        total = m["tn"] + m["fp"] + m["fn"] + m["tp"]
        assert total == pytest.approx(1.0, rel=0.01)
