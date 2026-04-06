"""
Acquisition function scoring for active learning molecule selection.

``AcquisitionFunction`` is a stateless callable that maps a probability
matrix (batch × 2) and optional MC-Dropout statistics to a 1-D array of
acquisition scores.  Higher score → molecule is a better candidate to dock.

Supported functions
-------------------
greedy           — ``p(active)``; selects most confident positives
random           — uniform noise; baseline
entropy          — Shannon entropy
least_confidence — ``1 - max(p)``
margin           — ``p_1 - p_2`` (sorted descending)
ucb              — ``μ + 2σ`` of ``p(active)``
unc              — ``σ`` of ``p(active)`` (MC-Dropout std)
bald             — Bayesian Active Learning by Disagreement (mutual information)
"""
from __future__ import annotations

from typing import Literal, Optional

import numpy as np

AcqFnName = Literal[
    "greedy", "random", "entropy", "least_confidence",
    "margin", "ucb", "unc", "bald"
]


class AcquisitionFunction:
    """Computes per-molecule acquisition scores from model output.

    Args:
        name: Name of the acquisition function (see module docstring).
    """

    def __init__(self, name: AcqFnName) -> None:
        valid = {"greedy", "random", "entropy", "least_confidence",
                 "margin", "ucb", "unc", "bald"}
        if name not in valid:
            raise ValueError(f"Unknown acquisition function '{name}'. Choose from {valid}.")
        self.name = name

    def __call__(
        self,
        mean_prob: np.ndarray,
        std_prob: Optional[np.ndarray] = None,
        mc_predictions: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute acquisition scores.

        Args:
            mean_prob: Shape ``(batch, 2)`` — mean softmax probabilities.
            std_prob: Shape ``(batch, 2)`` — std across MC-Dropout passes.
                Required for ``ucb`` and ``unc``.
            mc_predictions: Shape ``(n_iter, batch, 2)`` — all MC-Dropout
                passes.  Required for ``bald``.

        Returns:
            1-D float array of acquisition scores of length ``batch``.
        """
        fn = self.name
        if fn == "greedy":
            return mean_prob[:, 1]
        if fn == "random":
            return np.random.rand(mean_prob.shape[0])
        if fn == "entropy":
            return -np.sum(mean_prob * np.log(mean_prob + 1e-10), axis=1)
        if fn == "least_confidence":
            return 1.0 - np.max(mean_prob, axis=1)
        if fn == "margin":
            sorted_p = np.sort(mean_prob, axis=1)
            return sorted_p[:, -1] - sorted_p[:, -2]
        if fn == "ucb":
            if std_prob is None:
                raise ValueError("'ucb' requires std_prob (MC-Dropout std).")
            return mean_prob[:, 1] + 2.0 * std_prob[:, 1]
        if fn == "unc":
            if std_prob is None:
                raise ValueError("'unc' requires std_prob (MC-Dropout std).")
            return std_prob[:, 1]
        if fn == "bald":
            if mc_predictions is None:
                raise ValueError("'bald' requires mc_predictions.")
            expected_h = -np.sum(mean_prob * np.log(mean_prob + 1e-10), axis=1)
            per_sample_h = -np.sum(
                mc_predictions * np.log(mc_predictions + 1e-10), axis=2
            )
            mean_h = per_sample_h.mean(axis=0)
            return expected_h - mean_h
        raise ValueError(f"Unhandled acquisition function: {fn}")  # unreachable
