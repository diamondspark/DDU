"""Unit tests for vinaAL.active_learning.cutoff."""
from __future__ import annotations

import numpy as np
import pytest

from vinaAL.active_learning.cutoff import VirtHitsCutoff


class TestVirtHitsCutoff:
    def test_fixed_mode_returns_preset_value(self):
        vc = VirtHitsCutoff(cutoff=float(-7.5))
        scores = [-8.0, -9.1, -5.0, -6.2]
        result = vc.get_cutoff(scores, fixed=True)
        assert result == pytest.approx(-7.5)

    def test_dynamic_mode_picks_percentile(self):
        scores = list(range(-100, 0))   # -100 to -1
        vc = VirtHitsCutoff(cutoff_percent=1)   # 1st percentile
        result = vc.get_cutoff(scores, fixed=False)
        expected = np.quantile(scores, 0.01)
        assert result == pytest.approx(expected, rel=1e-4)

    def test_dynamic_cutoff_only_tightens(self):
        vc = VirtHitsCutoff(cutoff_percent=10)
        scores_first = [-8.0, -7.5, -6.0, -5.0, -4.0]
        c1 = vc.get_cutoff(scores_first, fixed=False)
        # Subsequent scores are higher (worse) → cutoff must not increase
        scores_second = [-5.0, -4.5, -4.0, -3.5, -3.0]
        c2 = vc.get_cutoff(scores_second, fixed=False)
        assert c2 <= c1

    def test_camelcase_alias_works(self):
        vc = VirtHitsCutoff(cutoff=-8.0)
        assert vc.getCutoff([-9, -7, -6], fixed=True) == pytest.approx(-8.0)

    def test_zero_initialisation_with_dynamic(self):
        vc = VirtHitsCutoff(cutoff_percent=5)
        scores = [-10.0, -9.0, -8.0, -7.0, -6.0]
        result = vc.get_cutoff(scores, fixed=False)
        # Should be the 5th percentile of scores
        assert result < 0.0
