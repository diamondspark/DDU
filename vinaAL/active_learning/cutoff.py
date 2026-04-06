"""
Dynamic docking-score cutoff for classifying molecules as active/inactive.

The cutoff can be:
  - Fixed: permanently set from an initial value.
  - Dynamic: updated at each AL iteration to the 1st-percentile of newly seen
    docking scores, but only ever tightened (i.e. it can only decrease).
"""
from __future__ import annotations

import numpy as np


class VirtHitsCutoff:
    """Monotonically-tightening docking-score threshold.

    Args:
        cutoff_percent: Percentile of docking scores used for the dynamic
            threshold (e.g. ``1`` → bottom 1%). Default 1.
        cutoff: Pre-set initial cutoff value. If provided, the object starts
            with this cutoff and ``getCutoff(fixed=True)`` will return it
            unchanged. Default ``None`` (dynamic initialisation).
    """

    def __init__(
        self, cutoff_percent: float = 1.0, cutoff: float | None = None
    ) -> None:
        self._percent = cutoff_percent
        self.cur_cutoff: np.float64 = np.float64(cutoff) if cutoff is not None else np.float64(0.0)
        self.prev_cutoff: np.float64 = np.float64(0.0)

    def get_cutoff(
        self, docking_scores: list[float] | np.ndarray, fixed: bool = False
    ) -> np.float64:
        """Return the threshold for the current iteration.

        When ``fixed=True`` the stored cutoff is returned unchanged.
        When ``fixed=False`` the new cutoff is ``min(cur_cutoff, p-th percentile
        of docking_scores)``, so it can only stay the same or tighten.

        Args:
            docking_scores: Array of docking scores for the current data split.
            fixed: If ``True``, return ``cur_cutoff`` unchanged.

        Returns:
            The threshold value as ``np.float64``.
        """
        if fixed:
            return self.cur_cutoff
        tmp = np.quantile(docking_scores, self._percent / 100.0)
        if tmp < self.cur_cutoff or self.cur_cutoff == 0.0:
            self.cur_cutoff = np.float64(tmp)
        return self.cur_cutoff

    # Keep the original camelCase name as an alias for backward compatibility
    # with code that calls getCutoff(...)
    getCutoff = get_cutoff
