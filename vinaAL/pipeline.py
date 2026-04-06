"""
Core DDU pipeline: one complete active learning experiment.

The single public function ``run_experiment`` encapsulates everything needed
to go from a validated config to a finished screening run:

  1. Load molecule library & build GT score cache
  2. Initialise model and docking backend
  3. Iteration 0 — label initial seed set, train, evaluate
  4. AL loop — acquire, dock, retrain for N iterations

This module has no CLI or SLURM-grid logic.  Import it from the CLI
(``vinaAL.cli``) or from experiment scripts (``experiments/``).
"""
from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

from vinaAL.active_learning.loop import (
    _initialize_model,
    _prepare_loaders,
    run_final_docking,
    run_first_iteration,
    run_subsequent_iterations,
)
from vinaAL.config.schema import ExperimentConfig
from vinaAL.docking.base import DockingBackend
from vinaAL.docking.parallel import ParallelVinaDockingBackend
from vinaAL.docking.vina import VinaDockingBackend
from vinaAL.metrics import compute_enrichment, log_metrics
from vinaAL.training.predictor import predict_with_mlp, predict_with_molformer
from vinaAL.training.trainer import train_mlp_model, train_molformer_model


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _make_docking_backend(config: ExperimentConfig) -> DockingBackend:
    """Return the appropriate docking backend based on compute_params."""
    from vinaAL.docking.target_prep import TargetPreparator  # deferred: keeps BioPython out of import graph
    cp = config.compute_params
    mhps = config.model_hps

    target_prep = TargetPreparator(
        cache_dir=config.resolve_target_cache_dir(),
        autobox_padding=mhps.autobox_padding,
        keep_waters=mhps.keep_waters,
        ligand_resname=mhps.ligand_resname,
        prepare_receptor_cmd=mhps.prepare_receptor_cmd,
    )
    kwargs = dict(
        target=config.global_params.target,
        target_prep=target_prep,
        vina_path=mhps.vina_path,
        opencl_binary_path=mhps.opencl_binary_path,
    )
    if cp.mode == "local" and cp.num_gpus == 1:
        return VinaDockingBackend(**kwargs)
    return ParallelVinaDockingBackend(
        **kwargs,
        compute_params=cp,
        conda_env=config.global_params.env_name,
    )


def _banner(title: str) -> None:
    print(f"\n{'─'*60}", flush=True)
    print(f"  {title}", flush=True)
    print(f"{'─'*60}", flush=True)


_ZINC15_TARGETS = {
    "1err", "6iiu", "5mzj", "4yay", "4ag8", "2zv2",
    "1t7r", "5ek0", "5l2s", "6d6t", "4f8h", "1nyx",
}
_ENAMINE_TARGETS = {"jak2", "braf", "parp1", "fa7", "5ht1b"}


def load_molecule_df(
    target: str,
    data_dir: Optional[str] = None,
    molecule_library: Optional[str] = None,
) -> pd.DataFrame:
    """Load the molecule library DataFrame for *target*.

    Resolution order:
    1. *molecule_library* if provided (absolute or relative to *data_dir*).
    2. Bundled library for the known ZINC15 / Enamine / mt1r / mpro targets.
    3. ``{data_dir}/ZINC15_1M_smiles_12tgt_vina.csv`` as default fallback for
       any custom PDB ID (live docking — no pre-computed scores expected).

    Args:
        target: PDB target ID (e.g. ``'6iiu'``).
        data_dir: Override path to the data directory.
        molecule_library: Explicit path to a CSV or PKL molecule library.

    Returns:
        DataFrame with at minimum a ``smiles`` column.
        ``{target}_dockscores`` is present only for bundled targets.

    Raises:
        FileNotFoundError: If no suitable file is found.
    """
    base = data_dir or os.environ.get("VINAL_DATA_DIR", "")
    if not base:
        raise ValueError(
            "Data directory not set. Either pass data_dir= or set the "
            "VINAL_DATA_DIR environment variable to the folder containing input datasets."
        )

    # --- Explicit override via molecule_library ---
    if molecule_library:
        path = molecule_library if os.path.isabs(molecule_library) else os.path.join(base, molecule_library)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Specified molecule_library not found: {path}")
        if path.endswith(".pkl"):
            with open(path, "rb") as fh:
                return pickle.load(fh)
        return pd.read_csv(path)

    if target in _ZINC15_TARGETS:
        path = os.path.join(base, "ZINC15_1M_smiles_12tgt_vina.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"ZINC15 data not found: {path}")
        return pd.read_csv(path)

    if target in _ENAMINE_TARGETS:
        candidates = [
            os.path.join(base, "Enamine2M_moldf_w_dockscore_5tgt_morgan.pkl"),
            os.path.join(base, "..", "Enamine2M_moldf_w_dockscore_5tgt_morgan.pkl"),
        ]
        path = next((p for p in candidates if os.path.exists(p)), "")
        if not path:
            raise FileNotFoundError(
                "Enamine data not found. Checked: " + ", ".join(candidates)
            )
        with open(path, "rb") as fh:
            df = pickle.load(fh)
        return df[df[f"{target}_dockscores"] != 0].reset_index(drop=True)

    if target == "mt1r":
        path = os.path.join(base, "lsd_dock_mt1r/40M_mols_w_dockscores.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"mt1r data not found: {path}")
        return pd.read_csv(path)

    if target == "mpro":
        path = os.path.join(base, "lsd_dock_mpro/778M_mols_w_dockscores.pkl")
        if not os.path.exists(path):
            raise FileNotFoundError(f"mpro data not found: {path}")
        with open(path, "rb") as fh:
            return pickle.load(fh)

    # --- Default fallback for custom PDB IDs: use ZINC15 library ---
    # The ZINC15 CSV provides 1M SMILES; no pre-computed scores for the custom
    # target, so live docking will be used automatically.
    zinc15_default = os.path.join(base, "ZINC15_1M_smiles_12tgt_vina.csv")
    if os.path.exists(zinc15_default):
        print(f"  Using ZINC15 library as molecule pool for custom target '{target}'.", flush=True)
        return pd.read_csv(zinc15_default)

    raise FileNotFoundError(
        f"No molecule library found for target '{target}'. "
        f"Set global_params.molecule_library in params.yml to the path of a CSV/PKL "
        f"file (relative to data_dir or absolute) with at minimum a 'smiles' column.\n"
        f"Known bundled targets: {sorted(_ZINC15_TARGETS | _ENAMINE_TARGETS | {'mt1r', 'mpro'})}"
    )


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def run_experiment(config: ExperimentConfig, base_path: str) -> None:
    """Run one complete DDU active learning experiment.

    The function is intentionally side-effect-heavy: it writes checkpoints,
    metrics, and pickled data to *base_path* and logs to W&B.

    Args:
        config: Fully validated experiment configuration.
        base_path: Root output directory for this run.  Created if absent.
    """
    Path(base_path).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(base_path, "config.pkl"), "wb") as fh:
        pickle.dump(config, fh)

    target = config.global_params.target
    arch = config.global_params.model_architecture

    print(f"\n{'='*60}", flush=True)
    print(f"  DDU Active Learning Run", flush=True)
    print(f"  Target       : {target}", flush=True)
    print(f"  Architecture : {arch}", flush=True)
    print(f"  Acq function : {config.al_params.acquisition_function}", flush=True)
    print(f"  Seed budget  : {config.al_params.initial_budget:,} molecules", flush=True)
    print(f"  AL budget    : {config.al_params.al_budget:,} per iteration × {config.al_params.n_iterations - 1} iterations", flush=True)
    print(f"  Output       : {base_path}", flush=True)
    print(f"{'='*60}\n", flush=True)

    # -----------------------------------------------------------------------
    # Step 1: Load molecule library
    # -----------------------------------------------------------------------
    _banner("Step 1 / 4 — Loading molecule library")
    molecule_df = load_molecule_df(
        target,
        data_dir=config.global_params.data_dir or None,
        molecule_library=config.global_params.molecule_library or None,
    )
    dockscore_col = f"{target}_dockscores"
    if dockscore_col in molecule_df.columns:
        molecule_df = molecule_df[molecule_df[dockscore_col] != 0].reset_index(drop=True)
        scores_gt = dict(zip(molecule_df["smiles"], molecule_df[dockscore_col]))
        print(f"  {len(molecule_df):,} molecules with non-zero docking scores.", flush=True)
    else:
        scores_gt = {}
        print(f"  {len(molecule_df):,} molecules loaded (no pre-computed scores — live docking).", flush=True)

    # -----------------------------------------------------------------------
    # Step 2: Initialise model
    # -----------------------------------------------------------------------
    _banner("Step 2 / 4 — Initialising model")
    print(f"  Architecture : {arch}", flush=True)
    model = _initialize_model(arch)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"  Device       : {device}", flush=True)

    docking_backend = _make_docking_backend(config)
    print(
        f"  Compute mode : {config.compute_params.mode}  "
        f"({config.compute_params.num_gpus} GPU(s))",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Step 3: Iteration 0 — dock seed set, determine labels
    # -----------------------------------------------------------------------
    _banner("Step 3 / 4 — Docking seed set (Iteration 0)")
    print(f"  Target       : {target}", flush=True)

    # Decide whether to use pre-computed scores or live docking
    use_precomputed = config.model_hps.use_precomputed_scores and scores_gt
    if use_precomputed:
        print(f"  Mode         : GT lookup from CSV (pre-computed)", flush=True)
        docking_scores_gt = scores_gt
    else:
        print(f"  Mode         : QuickVina2-GPU (live docking)", flush=True)
        docking_scores_gt = None

    used_zinc_ids: set = set()
    it0_data, used_zinc_ids, dock_cutoff = run_first_iteration(
        config=config,
        molecule_df=molecule_df,
        used_zinc_ids=used_zinc_ids,
        docking_backend=docking_backend,
        scores_gt=docking_scores_gt,
        model=model,
        base_path=base_path,
    )

    iter0_dir = os.path.join(base_path, "iteration_0")
    Path(iter0_dir).mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Step 4: Train iteration-0 model
    # -----------------------------------------------------------------------
    _banner("Step 4 / 4 — Training model (Iteration 0)")
    train_loader, val_loader, test_loader = _prepare_loaders(it0_data, model, config)

    is_molformer = arch in ("molformer", "molformer_ah", "molformer_dr")

    if is_molformer:
        model, _, _, val_proba, val_labels = train_molformer_model(
            model, train_loader, val_loader, config, model_save_path=iter0_dir
        )
        pred_val_labels, pred_val_proba, _ = predict_with_molformer(
            model, val_loader, acquisition_function="greedy"
        )
        pred_test_labels, pred_test_proba, _ = predict_with_molformer(
            model, test_loader, acquisition_function="greedy"
        )
    else:
        model, _, _, val_proba, val_labels = train_mlp_model(
            model, train_loader, val_loader,
            al_iteration=0, config=config, model_save_path=iter0_dir
        )
        pred_val_labels, pred_val_proba, _ = predict_with_mlp(
            model, val_loader, acquisition_function="greedy"
        )
        pred_test_labels, pred_test_proba, _ = predict_with_mlp(
            model, test_loader, acquisition_function="greedy"
        )

    torch.save(
        model.state_dict(),
        os.path.join(iter0_dir, f"docking_model_{arch}.pt"),
    )
    with open(os.path.join(iter0_dir, "train_data_class.pkl"), "wb") as fh:
        pickle.dump({0: it0_data}, fh)

    val_metrics = log_metrics(
        it0_data.validation.dock_labels, pred_val_labels.tolist(), 0
    )
    test_metrics = log_metrics(
        it0_data.test.dock_labels, pred_test_labels.tolist(), 0
    )
    test_metrics["enrichment_1"] = compute_enrichment(
        np.array(pred_test_proba), np.array(it0_data.test.dock_labels)
    )

    print(f"\nIteration-0 val  : F1={val_metrics['f1']:.3f}  AUC={val_metrics['auc']:.3f}")
    print(f"Iteration-0 test : F1={test_metrics['f1']:.3f}  "
          f"EF@1%={test_metrics['enrichment_1']:.2f}")

    # -----------------------------------------------------------------------
    # AL loop — dock → retrain for iterations 1 … N
    # -----------------------------------------------------------------------
    _banner(f"AL Loop — {config.al_params.n_iterations - 1} iterations")
    train_data = {0: it0_data}
    run_subsequent_iterations(
        model=model,
        molecule_df=molecule_df,
        dock_cutoff=dock_cutoff,
        it0_val_metrics=val_metrics,
        it0_test_metrics=test_metrics,
        config=config,
        train_data=train_data,
        used_zinc_ids=used_zinc_ids,
        docking_backend=docking_backend,
        scores_gt=docking_scores_gt,  # use same flag as iteration 0
        val_proba=list(val_proba),
        val_labels=list(val_labels),
        base_path=base_path,
    )

    _banner("Post-AL Final Docking")
    run_final_docking(
        train_data=train_data,
        config=config,
        docking_backend=docking_backend,
        scores_gt=docking_scores_gt,
        base_path=base_path,
    )

    print(f"\nRun complete. Results in: {base_path}")
