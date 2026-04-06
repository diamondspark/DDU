"""
Abstract docking backend interface.

All concrete docking implementations (Vina, Glide, mock for tests) must
subclass ``DockingBackend`` and implement ``dock``.  This decouples the AL
loop from any specific docking engine and makes unit-testing straightforward.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional


class DockingBackend(ABC):
    """Abstract base class for docking backends.

    Subclasses wrap a specific docking engine (e.g. QuickVina2-GPU, Glide)
    and expose a unified ``dock`` method that accepts SMILES strings and
    returns binding affinity scores in kcal/mol.
    """

    @abstractmethod
    def dock(
        self,
        smiles_list: List[str],
        output_dir: str,
        scores_gt: Optional[dict] = None,
    ) -> List[float]:
        """Dock a list of molecules and return binding affinities.

        Args:
            smiles_list: SMILES strings of the molecules to dock.
            output_dir: Directory for intermediate files and results.
            scores_gt: Optional pre-computed ground-truth docking score lookup
                ``{smiles: score}``.  When provided, the backend may skip
                actual docking and return the cached scores directly.  Useful
                for benchmarking with pre-docked libraries.

        Returns:
            List of docking scores (kcal/mol) in the same order as
            ``smiles_list``.  Molecules that fail to dock return ``0.0``.
        """
