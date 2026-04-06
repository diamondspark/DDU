"""
Integration tests for the Active Learning loop with a mock docking backend.

These tests verify end-to-end behaviour of run_first_iteration and one cycle
of run_subsequent_iterations without touching QuickVina2-GPU or a real molecule
library.  All docking scores are synthetic; W&B is disabled via environment
variable.
"""
from __future__ import annotations

import os
from collections import Counter
from typing import List, Optional
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

import vinaAL.active_learning.loop as loop_mod
from vinaAL.active_learning.loop import (
    IterationData,
    SplitData,
    _binarise,
    _prepare_loaders,
    run_first_iteration,
)
from vinaAL.config.schema import (
    ALParams,
    ExperimentConfig,
    GlobalParams,
    ModelHPs,
    ThresholdParams,
)
from vinaAL.docking.base import DockingBackend
from vinaAL.models.mlp import DockingModel3K


# ---------------------------------------------------------------------------
# Mock docking backend
# ---------------------------------------------------------------------------

class MockDockingBackend(DockingBackend):
    """Returns deterministic synthetic docking scores without running QuickVina2.

    If ``scores_gt`` is passed (the fast-path cache), values are returned from
    it; otherwise a seeded random score in the given range is produced.
    """

    def __init__(self, score_range: tuple = (-12.0, -3.0), seed: int = 42):
        self._rng = np.random.default_rng(seed)
        self._lo, self._hi = score_range

    def dock(
        self,
        smiles_list: List[str],
        output_dir: str,
        scores_gt: Optional[dict] = None,
    ) -> List[float]:
        if scores_gt is not None:
            return [
                float(scores_gt.get(smi, self._rng.uniform(self._lo, self._hi)))
                for smi in smiles_list
            ]
        return [float(self._rng.uniform(self._lo, self._hi)) for _ in smiles_list]


# ---------------------------------------------------------------------------
# Shared test data
# ---------------------------------------------------------------------------

_SMILES_SEED = [
    "CC(=O)OC1=CC=CC=C1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
    "c1ccccc1",
    "CCO",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "CC1=CC=C(C=C1)S(=O)(=O)N",
    "OC(=O)c1ccccc1O",
    "CC(=O)Nc1ccc(O)cc1",   # paracetamol
    "Cn1cnc2c1c(=O)[nH]c(=O)n2",  # xanthine
]
_N_MOLS = 200  # enough that all three splits can draw from a non-empty pool


@pytest.fixture(scope="module")
def molecule_df():
    """Synthetic molecule library with unique zinc_ids (200 entries)."""
    cycle = (_SMILES_SEED * (_N_MOLS // len(_SMILES_SEED) + 1))[:_N_MOLS]
    ids = [f"ZINC{i:08d}" for i in range(_N_MOLS)]
    return pd.DataFrame({"zinc_id": ids, "smiles": cycle})


@pytest.fixture(scope="module")
def scores_gt(molecule_df):
    """Precomputed GT scores for every SMILES in the pool."""
    rng = np.random.default_rng(7)
    s = rng.uniform(-12.0, -3.0, size=len(molecule_df))
    return dict(zip(molecule_df["smiles"], s.tolist()))


@pytest.fixture
def mock_backend():
    return MockDockingBackend()


@pytest.fixture
def small_config(tmp_path):
    """Minimal valid ExperimentConfig with tiny budgets for fast tests."""
    return ExperimentConfig(
        global_params=GlobalParams(
            model_architecture="mlp3K",
            target="6iiu",
            dock_pgm="vina",
            loss="focal",
            code_path=str(tmp_path),
            project_path=str(tmp_path),
            expt_name="test_al_loop",
        ),
        al_params=ALParams(
            acquisition_function="greedy",
            initial_budget=30,
            al_budget=5,
            n_iterations=3,
            drop_db=False,
        ),
        model_hps=ModelHPs(
            num_gpus=1,
            n_epochs=2,
            lr=1e-3,
            batch_size=16,
            patience=1,
        ),
        threshold_params=ThresholdParams(
            fixed_cutoff=True,
            given_cutoff=-7.0,
        ),
    )


@pytest.fixture
def small_model():
    """Tiny MLP matching the mlp3K architecture (full fingerprint input size)."""
    m = DockingModel3K(input_size=2048, p=0.1)
    m.tokenizer = None
    return m


# ---------------------------------------------------------------------------
# Helper: patch _sample_split so val/test use small sizes (avoids 50K/100K)
# ---------------------------------------------------------------------------

def _make_small_split_patcher(monkeypatch, val_size: int = 40, test_size: int = 40):
    """Cap val/test draw sizes by patching _sample_molecules."""
    real_fn = loop_mod._sample_molecules
    call_count = [0]

    def patched(molecule_df, n, used_zinc_ids, seed=None):
        call_count[0] += 1
        # first call = train (n = initial_budget, keep as-is)
        # second call = val (hardcoded 50_000 → cap to val_size)
        # third call  = test (hardcoded 100_000 → cap to test_size)
        if call_count[0] == 2:
            n = val_size
        elif call_count[0] == 3:
            n = test_size
        return real_fn(molecule_df, n, used_zinc_ids, seed)

    monkeypatch.setattr(loop_mod, "_sample_molecules", patched)


# ===========================================================================
# 1. MockDockingBackend
# ===========================================================================

class TestMockDockingBackend:
    def test_returns_correct_length(self, mock_backend, tmp_path):
        smiles = ["CCO", "c1ccccc1", "CC"]
        scores = mock_backend.dock(smiles, str(tmp_path))
        assert len(scores) == len(smiles)

    def test_scores_in_range(self, mock_backend, tmp_path):
        scores = mock_backend.dock(["CCO"] * 20, str(tmp_path))
        assert all(-12.0 <= s <= -3.0 for s in scores)

    def test_gt_lookup_used_when_provided(self, tmp_path):
        gt = {"CCO": -9.9, "c1ccccc1": -5.5}
        backend = MockDockingBackend()
        scores = backend.dock(list(gt.keys()), str(tmp_path), scores_gt=gt)
        assert scores[0] == pytest.approx(-9.9)
        assert scores[1] == pytest.approx(-5.5)

    def test_gt_fallback_for_unknown_smiles(self, tmp_path):
        gt = {"CCO": -9.9}
        backend = MockDockingBackend()
        scores = backend.dock(["CCO", "unknown_smi"], str(tmp_path), scores_gt=gt)
        assert scores[0] == pytest.approx(-9.9)
        assert -12.0 <= scores[1] <= -3.0


# ===========================================================================
# 2. Data containers (SplitData / IterationData)
# ===========================================================================

class TestDataContainers:
    def test_splitdata_defaults(self):
        sd = SplitData()
        assert sd.mol_ids == []
        assert sd.dock_labels == []
        assert sd.cutoff == 0.0

    def test_splitdata_with_values(self):
        sd = SplitData(
            mol_ids=["A", "B"],
            smiles=["CCO", "c1ccccc1"],
            dock_scores=[-8.0, -5.0],
            dock_labels=[1, 0],
            cutoff=-7.0,
        )
        assert len(sd.mol_ids) == 2
        assert sd.dock_labels == [1, 0]

    def test_iterationdata_has_all_splits(self):
        it = IterationData()
        assert hasattr(it, "train")
        assert hasattr(it, "validation")
        assert hasattr(it, "test")

    def test_binarise_helper(self):
        scores = [-8.0, -6.9, -7.0, -5.0]
        labels = _binarise(scores, cutoff=-7.0)
        # Only -8.0 is strictly below -7.0
        assert labels == [1, 0, 0, 0]


# ===========================================================================
# 3. _prepare_loaders (no wandb, no docking)
# ===========================================================================

class TestPrepareLoaders:
    def _make_it_data(self, n_train: int = 30, n_val: int = 20, n_test: int = 20):
        """Build a tiny IterationData with random fingerprints."""
        rng = np.random.default_rng(0)

        def make_split(n):
            feats = rng.integers(0, 2, size=(n, 2048)).astype(np.float32)
            labels = rng.integers(0, 2, size=n).tolist()
            return SplitData(
                mol_ids=[f"Z{i}" for i in range(n)],
                smiles=["CCO"] * n,
                features=feats,
                dock_scores=[-7.5] * n,
                dock_labels=labels,
            )

        return IterationData(
            train=make_split(n_train),
            validation=make_split(n_val),
            test=make_split(n_test),
        )

    def test_returns_three_dataloaders(self, small_config, small_model):
        it_data = self._make_it_data()
        loaders = _prepare_loaders(it_data, small_model, small_config)
        assert len(loaders) == 3
        for dl in loaders:
            assert isinstance(dl, DataLoader)

    def test_train_loader_nonempty(self, small_config, small_model):
        it_data = self._make_it_data()
        train_dl, _, _ = _prepare_loaders(it_data, small_model, small_config)
        batch = next(iter(train_dl))
        x, y = batch
        assert x.shape[1] == 2048
        assert y.dtype == torch.long

    def test_oversampling_balances_labels(self, small_config, small_model):
        """RandomOverSampler should produce both classes in train loader."""
        it_data = self._make_it_data(n_train=30)
        # Force severe imbalance: only 1 positive out of 30
        it_data.train.dock_labels = [0] * 29 + [1]
        train_dl, _, _ = _prepare_loaders(it_data, small_model, small_config)
        all_labels = []
        for _, y in train_dl:
            all_labels.extend(y.tolist())
        counts = Counter(all_labels)
        assert counts[0] > 0 and counts[1] > 0


# ===========================================================================
# 4. run_first_iteration (end-to-end, small molecule pool)
# ===========================================================================

class TestRunFirstIteration:
    def test_returns_iteration_data_and_cutoff(
        self, monkeypatch, molecule_df, scores_gt, small_config, mock_backend, small_model, tmp_path
    ):
        _make_small_split_patcher(monkeypatch)
        used = set()
        it0, used_out, cutoff = run_first_iteration(
            config=small_config,
            molecule_df=molecule_df,
            used_zinc_ids=used,
            docking_backend=mock_backend,
            scores_gt=scores_gt,
            model=small_model,
            base_path=str(tmp_path),
        )
        assert isinstance(it0, IterationData)
        assert isinstance(cutoff, float)

    def test_used_zinc_ids_grows(
        self, monkeypatch, molecule_df, scores_gt, small_config, mock_backend, small_model, tmp_path
    ):
        _make_small_split_patcher(monkeypatch)
        used = set()
        _, used_out, _ = run_first_iteration(
            config=small_config,
            molecule_df=molecule_df,
            used_zinc_ids=used,
            docking_backend=mock_backend,
            scores_gt=scores_gt,
            model=small_model,
            base_path=str(tmp_path),
        )
        # At least initial_budget molecules consumed
        assert len(used_out) >= small_config.al_params.initial_budget

    def test_train_split_size_matches_budget(
        self, monkeypatch, molecule_df, scores_gt, small_config, mock_backend, small_model, tmp_path
    ):
        _make_small_split_patcher(monkeypatch)
        used = set()
        it0, _, _ = run_first_iteration(
            config=small_config,
            molecule_df=molecule_df,
            used_zinc_ids=used,
            docking_backend=mock_backend,
            scores_gt=scores_gt,
            model=small_model,
            base_path=str(tmp_path),
        )
        assert len(it0.train.mol_ids) == small_config.al_params.initial_budget

    def test_dock_labels_are_binary(
        self, monkeypatch, molecule_df, scores_gt, small_config, mock_backend, small_model, tmp_path
    ):
        _make_small_split_patcher(monkeypatch)
        used = set()
        it0, _, _ = run_first_iteration(
            config=small_config,
            molecule_df=molecule_df,
            used_zinc_ids=used,
            docking_backend=mock_backend,
            scores_gt=scores_gt,
            model=small_model,
            base_path=str(tmp_path),
        )
        for split_name in ("train", "validation", "test"):
            labels = getattr(it0, split_name).dock_labels
            assert set(labels).issubset({0, 1}), f"{split_name} labels not binary"

    def test_fixed_cutoff_is_applied(
        self, monkeypatch, molecule_df, scores_gt, small_config, mock_backend, small_model, tmp_path
    ):
        _make_small_split_patcher(monkeypatch)
        used = set()
        it0, _, cutoff = run_first_iteration(
            config=small_config,
            molecule_df=molecule_df,
            used_zinc_ids=used,
            docking_backend=mock_backend,
            scores_gt=scores_gt,
            model=small_model,
            base_path=str(tmp_path),
        )
        # given_cutoff=-7.0 → fixed mode; returned cutoff must equal -7.0
        assert cutoff == pytest.approx(-7.0)

    def test_splits_are_disjoint(
        self, monkeypatch, molecule_df, scores_gt, small_config, mock_backend, small_model, tmp_path
    ):
        _make_small_split_patcher(monkeypatch)
        used = set()
        it0, _, _ = run_first_iteration(
            config=small_config,
            molecule_df=molecule_df,
            used_zinc_ids=used,
            docking_backend=mock_backend,
            scores_gt=scores_gt,
            model=small_model,
            base_path=str(tmp_path),
        )
        train_ids = set(it0.train.mol_ids)
        val_ids = set(it0.validation.mol_ids)
        test_ids = set(it0.test.mol_ids)
        assert train_ids.isdisjoint(val_ids), "Train and val overlap"
        assert train_ids.isdisjoint(test_ids), "Train and test overlap"
        assert val_ids.isdisjoint(test_ids), "Val and test overlap"

    def test_output_dir_created(
        self, monkeypatch, molecule_df, scores_gt, small_config, mock_backend, small_model, tmp_path
    ):
        _make_small_split_patcher(monkeypatch)
        used = set()
        run_first_iteration(
            config=small_config,
            molecule_df=molecule_df,
            used_zinc_ids=used,
            docking_backend=mock_backend,
            scores_gt=scores_gt,
            model=small_model,
            base_path=str(tmp_path),
        )
        assert (tmp_path / "iteration_0" / "vina_results").exists()

    def test_dynamic_cutoff_mode(
        self, monkeypatch, molecule_df, scores_gt, mock_backend, small_model, tmp_path
    ):
        """Without given_cutoff, cutoff is derived from the 1st-percentile of scores."""
        config_dyn = ExperimentConfig(
            global_params=GlobalParams(
                model_architecture="mlp3K",
                target="6iiu",
                dock_pgm="vina",
                loss="focal",
                code_path=str(tmp_path),
                project_path=str(tmp_path),
                expt_name="test_dyn",
            ),
            al_params=ALParams(
                acquisition_function="greedy",
                initial_budget=30,
                al_budget=5,
                n_iterations=3,
            ),
            model_hps=ModelHPs(num_gpus=1, n_epochs=2, lr=1e-3, batch_size=16, patience=1),
            threshold_params=ThresholdParams(fixed_cutoff=False, given_cutoff=None),
        )
        _make_small_split_patcher(monkeypatch)
        used = set()
        it0, _, cutoff = run_first_iteration(
            config=config_dyn,
            molecule_df=molecule_df,
            used_zinc_ids=used,
            docking_backend=mock_backend,
            scores_gt=scores_gt,
            model=small_model,
            base_path=str(tmp_path),
        )
        # Dynamic cutoff is a valid (negative) docking score
        assert cutoff < 0.0
        assert isinstance(cutoff, float)


# ===========================================================================
# 5. run_subsequent_iterations (1 cycle, wandb disabled)
# ===========================================================================

class TestRunSubsequentIterations:
    """Smoke-test one full AL iteration with all external dependencies mocked."""

    def _build_it0(self, n=30):
        """Build a tiny IterationData directly (no docking needed)."""
        rng = np.random.default_rng(1)

        def make_split(n_mols):
            feats = rng.integers(0, 2, size=(n_mols, 2048)).astype(np.float32)
            scores = rng.uniform(-12.0, -3.0, size=n_mols).tolist()
            labels = [1 if s < -7.0 else 0 for s in scores]
            return SplitData(
                mol_ids=[f"Z{i}" for i in range(n_mols)],
                smiles=["CCO"] * n_mols,
                features=feats,
                dock_scores=scores,
                dock_labels=labels,
                cutoff=-7.0,
            )

        return IterationData(
            train=make_split(n),
            validation=make_split(15),
            test=make_split(15),
        )

    @pytest.mark.usefixtures()
    def test_subsequent_iterations_one_cycle(
        self, monkeypatch, molecule_df, scores_gt, small_config, mock_backend, small_model, tmp_path
    ):
        """One AL iteration runs without error; train_data dict gains a new key."""
        # Disable W&B
        monkeypatch.setenv("WANDB_MODE", "disabled")
        monkeypatch.setenv("WANDB_API_KEY", "")

        it0_data = self._build_it0()
        train_data = {0: it0_data}

        # Dummy metrics dicts
        dummy_metrics = {
            "f1": 0.5, "auc": 0.6, "precision": 0.5, "recall": 0.5,
            "enrichment_1": 0.1,
        }

        # Initial val proba / labels (from "iteration 0 training")
        rng = np.random.default_rng(5)
        n_val = len(it0_data.validation.mol_ids)
        val_proba = rng.dirichlet([1, 1], size=n_val)[:, 1].tolist()
        val_labels = it0_data.validation.dock_labels

        used = set(it0_data.train.mol_ids)

        # config with n_iterations=2 so the loop body runs exactly once
        config_1iter = ExperimentConfig(
            global_params=small_config.global_params,
            al_params=ALParams(
                acquisition_function="greedy",
                initial_budget=30,
                al_budget=5,
                n_iterations=2,   # only 1 loop body execution
                drop_db=False,
            ),
            model_hps=small_config.model_hps,
            threshold_params=small_config.threshold_params,
        )

        from vinaAL.active_learning.loop import run_subsequent_iterations

        run_subsequent_iterations(
            model=small_model,
            molecule_df=molecule_df,
            dock_cutoff=-7.0,
            it0_val_metrics=dummy_metrics,
            it0_test_metrics=dummy_metrics,
            config=config_1iter,
            train_data=train_data,
            used_zinc_ids=used,
            docking_backend=mock_backend,
            scores_gt=scores_gt,
            val_proba=val_proba,
            val_labels=val_labels,
            base_path=str(tmp_path),
        )

        # After 1 AL iteration, train_data must have key 1
        assert 1 in train_data, "train_data was not updated with iteration 1"

    def test_subsequent_iterations_grows_train_set(
        self, monkeypatch, molecule_df, scores_gt, small_config, mock_backend, small_model, tmp_path
    ):
        """Train set should grow by al_budget molecules per iteration."""
        monkeypatch.setenv("WANDB_MODE", "disabled")
        monkeypatch.setenv("WANDB_API_KEY", "")

        it0_data = self._build_it0()
        train_data = {0: it0_data}
        init_train_size = len(it0_data.train.mol_ids)

        dummy_metrics = {"f1": 0.5, "auc": 0.6, "precision": 0.5, "recall": 0.5}

        rng = np.random.default_rng(5)
        n_val = len(it0_data.validation.mol_ids)
        val_proba = rng.dirichlet([1, 1], size=n_val)[:, 1].tolist()
        val_labels = it0_data.validation.dock_labels

        used = set(it0_data.train.mol_ids)
        config_1iter = ExperimentConfig(
            global_params=small_config.global_params,
            al_params=ALParams(
                acquisition_function="greedy",
                initial_budget=30,
                al_budget=5,
                n_iterations=2,
                drop_db=False,
            ),
            model_hps=small_config.model_hps,
            threshold_params=small_config.threshold_params,
        )

        from vinaAL.active_learning.loop import run_subsequent_iterations

        run_subsequent_iterations(
            model=small_model,
            molecule_df=molecule_df,
            dock_cutoff=-7.0,
            it0_val_metrics=dummy_metrics,
            it0_test_metrics=dummy_metrics,
            config=config_1iter,
            train_data=train_data,
            used_zinc_ids=used,
            docking_backend=mock_backend,
            scores_gt=scores_gt,
            val_proba=val_proba,
            val_labels=val_labels,
            base_path=str(tmp_path),
        )

        new_train_size = len(train_data[1].train.mol_ids)
        al_budget = config_1iter.al_params.al_budget
        assert new_train_size >= init_train_size + al_budget, (
            f"Train set did not grow: {init_train_size} → {new_train_size} "
            f"(expected at least {init_train_size + al_budget})"
        )

    def test_subsequent_iterations_used_ids_grows(
        self, monkeypatch, molecule_df, scores_gt, small_config, mock_backend, small_model, tmp_path
    ):
        """used_zinc_ids must increase after each iteration."""
        monkeypatch.setenv("WANDB_MODE", "disabled")
        monkeypatch.setenv("WANDB_API_KEY", "")

        it0_data = self._build_it0()
        train_data = {0: it0_data}
        dummy_metrics = {"f1": 0.5, "auc": 0.6, "precision": 0.5, "recall": 0.5}

        rng = np.random.default_rng(5)
        n_val = len(it0_data.validation.mol_ids)
        val_proba = rng.dirichlet([1, 1], size=n_val)[:, 1].tolist()
        val_labels = it0_data.validation.dock_labels

        used = set(it0_data.train.mol_ids)
        before_size = len(used)

        config_1iter = ExperimentConfig(
            global_params=small_config.global_params,
            al_params=ALParams(
                acquisition_function="greedy",
                initial_budget=30,
                al_budget=5,
                n_iterations=2,
                drop_db=False,
            ),
            model_hps=small_config.model_hps,
            threshold_params=small_config.threshold_params,
        )

        from vinaAL.active_learning.loop import run_subsequent_iterations

        run_subsequent_iterations(
            model=small_model,
            molecule_df=molecule_df,
            dock_cutoff=-7.0,
            it0_val_metrics=dummy_metrics,
            it0_test_metrics=dummy_metrics,
            config=config_1iter,
            train_data=train_data,
            used_zinc_ids=used,
            docking_backend=mock_backend,
            scores_gt=scores_gt,
            val_proba=val_proba,
            val_labels=val_labels,
            base_path=str(tmp_path),
        )

        assert len(used) > before_size, "used_zinc_ids did not grow after AL iteration"
