"""Unit tests for vinaAL.active_learning.acquisition."""
from __future__ import annotations

import numpy as np
import pytest

from vinaAL.active_learning.acquisition import AcquisitionFunction


@pytest.fixture
def uniform_probs():
    """6 uniform probability vectors (p=0.5 each class)."""
    return np.full((6, 2), 0.5, dtype=np.float32)


@pytest.fixture
def confident_probs():
    """6 confident probability vectors (high p(class=1))."""
    p1 = np.array([0.95, 0.90, 0.85, 0.80, 0.75, 0.70], dtype=np.float32)
    return np.column_stack([1 - p1, p1])


class TestAcquisitionFunction:
    def test_invalid_name_raises(self):
        with pytest.raises(ValueError):
            AcquisitionFunction("foobar")

    def test_greedy_returns_p_active(self, confident_probs):
        fn = AcquisitionFunction("greedy")
        scores = fn(confident_probs)
        np.testing.assert_allclose(scores, confident_probs[:, 1])

    def test_random_returns_uniform_length(self, prob_matrix):
        fn = AcquisitionFunction("random")
        scores = fn(prob_matrix)
        assert scores.shape == (prob_matrix.shape[0],)
        assert np.all((scores >= 0) & (scores <= 1))

    def test_entropy_maximum_at_uniform(self, uniform_probs, confident_probs):
        fn = AcquisitionFunction("entropy")
        uniform_scores = fn(uniform_probs)
        confident_scores = fn(confident_probs)
        # Uniform is maximally uncertain
        assert np.all(uniform_scores >= confident_scores)

    def test_least_confidence_shape(self, prob_matrix):
        scores = AcquisitionFunction("least_confidence")(prob_matrix)
        assert scores.shape == (prob_matrix.shape[0],)
        assert np.all(scores >= 0) and np.all(scores <= 1)

    def test_margin_range(self, prob_matrix):
        scores = AcquisitionFunction("margin")(prob_matrix)
        # margin ∈ [0, 1]
        assert np.all(scores >= 0) and np.all(scores <= 1)

    def test_ucb_requires_std(self, prob_matrix):
        fn = AcquisitionFunction("ucb")
        with pytest.raises(ValueError):
            fn(prob_matrix)

    def test_ucb_with_std(self, prob_matrix, mc_predictions):
        std = mc_predictions.std(axis=0)
        scores = AcquisitionFunction("ucb")(prob_matrix, std_prob=std)
        assert scores.shape == (prob_matrix.shape[0],)

    def test_unc_requires_std(self, prob_matrix):
        with pytest.raises(ValueError):
            AcquisitionFunction("unc")(prob_matrix)

    def test_bald_requires_mc(self, prob_matrix):
        with pytest.raises(ValueError):
            AcquisitionFunction("bald")(prob_matrix)

    def test_bald_scores(self, prob_matrix, mc_predictions):
        scores = AcquisitionFunction("bald")(
            prob_matrix, mc_predictions=mc_predictions
        )
        assert scores.shape == (prob_matrix.shape[0],)
        assert np.all(scores >= 0)

    def test_greedy_ranking_consistent(self, confident_probs):
        scores = AcquisitionFunction("greedy")(confident_probs)
        # Scores should be in descending order since confident_probs is sorted
        assert np.all(np.diff(scores) <= 0)
