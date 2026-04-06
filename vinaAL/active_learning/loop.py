"""
Active learning iteration logic.

Two public entry points:

``run_first_iteration``
    Samples the initial train / validation / test splits from the molecule
    library, fetches (or looks up) docking scores, binarises them with the
    cutoff strategy, and returns the populated data containers.

``run_subsequent_iterations``
    The main AL loop. At each iteration it:
      1. Runs inference over the unlabeled pool to score every molecule.
      2. Selects top-k molecules via the configured acquisition function.
      3. Obtains their docking scores (lookup or real docking).
      4. Augments the training set and retrains the model.
      5. Logs metrics to W&B.
"""
from __future__ import annotations

import glob
import heapq
import os
import pickle
import random
import re
import shlex
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
from imblearn.over_sampling import RandomOverSampler
from pydantic import BaseModel
from torch.utils.data import DataLoader, TensorDataset

from vinaAL.active_learning.acquisition import AcquisitionFunction
from vinaAL.active_learning.cutoff import VirtHitsCutoff
from vinaAL.config.schema import ExperimentConfig
from vinaAL.data.dataset import MolFormerDataset
from vinaAL.data.featurizer import dense_morganfp
from vinaAL.docking.base import DockingBackend
from vinaAL.metrics import compute_enrichment, log_metrics
from vinaAL.models.mlp import DockingModel3K, DockingModelTx
from vinaAL.models.molformer import AdvancedMoLFormer, EnhancedMoLFormer, MoLFormer
from vinaAL.training.predictor import predict_with_mlp, predict_with_molformer
from vinaAL.training.trainer import train_mlp_model, train_molformer_model


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

class SplitData(BaseModel):
    """Holds one data split (train / val / test)."""

    mol_ids: List[str] = []
    smiles: List[str] = []
    features: object = None          # np.ndarray or tokenizer dict
    dock_scores: List[float] = []
    dock_labels: List[int] = []
    cutoff: float = 0.0

    class Config:
        arbitrary_types_allowed = True


class IterationData(BaseModel):
    """All three splits for one AL iteration."""

    train: SplitData = SplitData()
    validation: SplitData = SplitData()
    test: SplitData = SplitData()

    class Config:
        arbitrary_types_allowed = True


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _is_molformer(config: ExperimentConfig) -> bool:
    return config.global_params.model_architecture in (
        "molformer", "molformer_ah", "molformer_dr"
    )


def _sample_molecules(
    molecule_df: pd.DataFrame,
    n: int,
    used_zinc_ids: Set[str],
    seed: Optional[int] = None,
) -> Tuple[List[str], List[str]]:
    """Sample ``n`` unused molecules and mark them as used.

    Returns only IDs and SMILES — no featurization.  Featurization is deferred
    to ``_featurize`` so docking can happen between sampling and featurization.
    """
    available = molecule_df[~molecule_df["zinc_id"].isin(used_zinc_ids)]
    sampled = available.sample(n=min(n, len(available)), random_state=seed)
    mol_ids = sampled["zinc_id"].tolist()
    smiles = sampled["smiles"].tolist()
    used_zinc_ids.update(mol_ids)
    return mol_ids, smiles


def _featurize(smiles: List[str], tokenizer, fingerprint: bool) -> object:
    """Compute model input features for a list of SMILES."""
    if fingerprint:
        return dense_morganfp(smiles)
    return tokenizer(smiles, padding=True, truncation=True, return_tensors="pt")


def _sample_split(
    molecule_df: pd.DataFrame,
    n: int,
    used_zinc_ids: Set[str],
    tokenizer,
    fingerprint: bool,
    seed: Optional[int] = None,
) -> Tuple[List[str], List[str], object]:
    """Sample ``n`` unused molecules, mark them as used, return (mol_ids, smiles, features).

    Kept for backward compatibility with tests.  Internally delegates to
    ``_sample_molecules`` + ``_featurize``.
    """
    mol_ids, smiles = _sample_molecules(molecule_df, n, used_zinc_ids, seed)
    features = _featurize(smiles, tokenizer, fingerprint)
    return mol_ids, smiles, features


def _binarise(scores: List[float], cutoff: float) -> List[int]:
    return [1 if s < cutoff else 0 for s in scores]


def _initialize_model(model_architecture: str) -> torch.nn.Module:
    if model_architecture == "mlp3K":
        m = DockingModel3K(input_size=2048, p=0.1)
        m.tokenizer = None
        return m
    if model_architecture == "mlpTx":
        return DockingModelTx(input_size=2048, p=0.1)
    if model_architecture == "molformer":
        return MoLFormer(dropout_rate=0.1)
    if model_architecture == "molformer_ah":
        return EnhancedMoLFormer(dropout_rate=0.1)
    if model_architecture == "molformer_dr":
        return AdvancedMoLFormer(dropout_rate=0.5)
    raise ValueError(f"Unknown model architecture: '{model_architecture}'")


def _prepare_loaders(
    it_data: IterationData,
    model: torch.nn.Module,
    config: ExperimentConfig,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build DataLoaders from iteration data, oversampling the training set."""
    ros = RandomOverSampler(random_state=42)
    bs = config.model_hps.batch_size

    if _is_molformer(config):
        smiles_arr = np.array(it_data.train.smiles).reshape(-1, 1)
        resampled_smiles, resampled_labels = ros.fit_resample(
            smiles_arr, it_data.train.dock_labels
        )
        resampled_smiles = resampled_smiles.flatten().tolist()
        print("Resampled train labels:", Counter(resampled_labels))
        tok = model.tokenizer
        train_enc = tok(resampled_smiles, padding=True, truncation=True, return_tensors="pt")
        val_enc = tok(it_data.validation.smiles, padding=True, truncation=True, return_tensors="pt")
        test_enc = tok(it_data.test.smiles, padding=True, truncation=True, return_tensors="pt")
        train_ds = MolFormerDataset(train_enc, torch.tensor(resampled_labels, dtype=torch.long))
        val_ds = MolFormerDataset(val_enc, torch.tensor(it_data.validation.dock_labels, dtype=torch.long))
        test_ds = MolFormerDataset(test_enc, torch.tensor(it_data.test.dock_labels, dtype=torch.long))
    else:
        X_r, y_r = ros.fit_resample(it_data.train.features, it_data.train.dock_labels)
        print("Resampled train labels:", Counter(y_r))
        train_ds = TensorDataset(torch.tensor(X_r, dtype=torch.float32), torch.tensor(y_r, dtype=torch.long))
        val_ds = TensorDataset(
            torch.tensor(it_data.validation.features, dtype=torch.float32),
            torch.tensor(it_data.validation.dock_labels, dtype=torch.long),
        )
        test_ds = TensorDataset(
            torch.tensor(it_data.test.features, dtype=torch.float32),
            torch.tensor(it_data.test.dock_labels, dtype=torch.long),
        )

    return (
        DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0),
        DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0),
        DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=0),
    )


def _get_scores(
    smiles: List[str],
    docking_backend: DockingBackend,
    output_dir: str,
    scores_gt: Optional[dict],
) -> List[float]:
    """Return docking scores via GT lookup or actual docking."""
    return docking_backend.dock(smiles, output_dir, scores_gt=scores_gt)


def clear_iter(
    iteration_path: str,
    model_clean: bool = False,
    remove_vina_results: bool = False,
) -> int:
    """Delete intermediate artifacts from one iteration to save disk space.

    Returns:
        Number of filesystem entries removed.
    """
    patterns = [
        "used_zinc_ids_*.pkl",
        "split_mol_df_*.pkl",
        "split_mol_df_*.csv",
        "allmols_*.pkl",
        "*.out",
        "train_data_class.pkl",
        "parallel_inf.sh",
        "slurm_job_*.sh",
    ]

    delete_paths: List[str] = []
    for pattern in patterns:
        delete_paths.extend(glob.glob(os.path.join(iteration_path, pattern)))

    if model_clean:
        delete_paths.extend(glob.glob(os.path.join(iteration_path, "*.pt")))

    removed = 0
    for file_path in delete_paths:
        if os.path.exists(file_path):
            os.remove(file_path)
            removed += 1

    if remove_vina_results:
        vina_results_dir = os.path.join(iteration_path, "vina_results")
        if os.path.isdir(vina_results_dir):
            shutil.rmtree(vina_results_dir)
            removed += 1

    return removed


# ---------------------------------------------------------------------------
# Inference over unlabeled pool
# ---------------------------------------------------------------------------

def _run_pool_inference(
    model: torch.nn.Module,
    available_df: pd.DataFrame,
    used_zinc_ids: Set[str],
    config: ExperimentConfig,
    top_k: int,
    val_labels: np.ndarray,
    val_proba: np.ndarray,
    iteration_dir: str = "",
    base_path: str = "",
) -> Tuple[List[Tuple], List[Tuple], Set[str]]:
    """Score the entire available pool and return top-k and virtual hits.

    Dispatches to one of three strategies based on ``config.compute_params``:

    * ``local`` + ``num_gpus == 1`` — single-GPU in-memory batched inference (default).
    * ``local`` + ``num_gpus > 1``  — wraps model in ``nn.DataParallel`` for multi-GPU.
    * ``slurm``                      — scatter/gather via SLURM array job.

    Returns:
        ``(top_heap, virtual_hits, updated_used_zinc_ids)``
    """
    cp = config.compute_params
    mode = cp.mode
    num_gpus = cp.num_gpus

    if mode == "slurm":
        return _run_pool_inference_slurm(
            available_df, used_zinc_ids, config, top_k, iteration_dir, base_path
        )

    # ---- local mode ----
    if num_gpus > 1 and torch.cuda.device_count() >= num_gpus:
        model = torch.nn.DataParallel(model, device_ids=list(range(num_gpus)))
        print(f"  Using DataParallel across {num_gpus} GPUs.", flush=True)

    fingerprint = not _is_molformer(config)
    # Access tokenizer before potential DataParallel wrapping hides it
    tokenizer = getattr(model, "tokenizer", None) or getattr(
        getattr(model, "module", None), "tokenizer", None
    )
    acq_name = config.al_params.acquisition_function
    bs = config.model_hps.batch_size * 2

    top_heap: List[Tuple] = []
    virtual_hits: List[Tuple] = []
    all_uncertainty: List[float] = []

    BATCH = 100_000
    available = available_df[~available_df["zinc_id"].isin(used_zinc_ids)].reset_index(drop=True)

    for start in range(0, len(available), BATCH):
        chunk = available.iloc[start: start + BATCH]
        mol_ids = chunk["zinc_id"].tolist()
        smiles = chunk["smiles"].tolist()

        if fingerprint:
            feats = dense_morganfp(smiles)
            ds = TensorDataset(
                torch.tensor(feats, dtype=torch.float32),
                torch.zeros(len(feats), dtype=torch.long),
            )
            dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
            pred_labels, pred_proba, scores = predict_with_mlp(model, dl, acq_name)
        else:
            enc = tokenizer(smiles, padding=True, truncation=True, return_tensors="pt")
            ds = MolFormerDataset(enc, torch.zeros(len(smiles), dtype=torch.long))
            dl = DataLoader(ds, batch_size=bs // 4, shuffle=False, num_workers=0)
            pred_labels, pred_proba, scores = predict_with_molformer(model, dl, acq_name)

        all_uncertainty.extend(scores.tolist())

        for mol_id, smi, label, proba, score in zip(mol_ids, smiles, pred_labels, pred_proba, scores):
            if label == 1:
                virtual_hits.append((mol_id, smi, float(proba)))
            elif config.al_params.drop_db and acq_name in ("greedy", "random"):
                used_zinc_ids.add(mol_id)

            if len(top_heap) < top_k:
                heapq.heappush(top_heap, (float(score), mol_id, smi))
            else:
                heapq.heappushpop(top_heap, (float(score), mol_id, smi))

        print(f"  Processed {min(start + BATCH, len(available))}/{len(available)} molecules")

    if config.al_params.drop_db and acq_name in (
        "unc", "ucb", "bald", "margin", "entropy", "least_confidence"
    ):
        low_thresh = np.quantile(all_uncertainty, 0.10)
        print(f"  Low-uncertainty drop threshold: {low_thresh:.4f}")

    if len(virtual_hits) > top_k * 10:
        virtual_hits = random.sample(virtual_hits, top_k * 10)

    top_ids = {(mid, smi) for _, mid, smi in top_heap}
    virtual_hits = [(mid, smi, p) for mid, smi, p in virtual_hits if (mid, smi) not in top_ids]
    selected_virt = random.sample(virtual_hits, min(top_k, len(virtual_hits)))

    return top_heap, selected_virt, used_zinc_ids


# ---------------------------------------------------------------------------
# SLURM scatter / gather helpers
# ---------------------------------------------------------------------------

_INF_JOB_NAME = "inf"
_SLURM_WORKER = str(Path(__file__).resolve().parent.parent / "inference" / "slurm_worker.py")


def _parse_sbatch_job_id(sbatch_output: str) -> str:
    """Extract numeric SLURM job ID from ``sbatch`` stdout."""
    m = re.search(r"(\d+)", sbatch_output)
    if not m:
        raise RuntimeError(f"Could not parse SLURM job ID from sbatch output: {sbatch_output!r}")
    return m.group(1)


def _split_pool_for_tasks(pool_df: pd.DataFrame, num_tasks: int) -> List[pd.DataFrame]:
    """Split pool into ``num_tasks`` near-equal chunks (without dropping rows)."""
    if num_tasks <= 0:
        raise ValueError("num_tasks must be >= 1")
    indices = np.array_split(np.arange(len(pool_df)), num_tasks)
    return [pool_df.iloc[idx].copy().reset_index(drop=True) for idx in indices]


def _run_pool_inference_slurm(
    available_df: pd.DataFrame,
    used_zinc_ids: Set[str],
    config: ExperimentConfig,
    top_k: int,
    iteration_dir: str,
    base_path: str,
) -> Tuple[List[Tuple], List[Tuple], Set[str]]:
    """Scatter inference across SLURM array tasks, then gather results."""
    cp = config.compute_params
    num_gpus = cp.num_gpus
    available = available_df[~available_df["zinc_id"].isin(used_zinc_ids)].reset_index(drop=True)

    # ----- Scatter: split pool, write inputs -----
    chunks = _split_pool_for_tasks(available, num_gpus)
    for i, chunk in enumerate(chunks):
        with open(os.path.join(iteration_dir, f"split_mol_df_{i}.pkl"), "wb") as fh:
            pickle.dump(chunk, fh)
    with open(os.path.join(iteration_dir, "used_zinc_ids.pkl"), "wb") as fh:
        pickle.dump(used_zinc_ids, fh)

    # ----- Generate and submit SLURM array job -----
    config_pkl = os.path.join(base_path, "config.pkl")
    python_exec = os.environ.get("VINAL_PYTHON_EXECUTABLE", "").strip() or sys.executable
    code_path = str(config.global_params.code_path)

    exclude_line = (
        f"#SBATCH --exclude={cp.slurm_exclude_nodes}" if cp.slurm_exclude_nodes else ""
    )
    script_lines = [
        "#!/bin/bash",
        f"#SBATCH --array=0-{num_gpus - 1}",
        f"#SBATCH --job-name={_INF_JOB_NAME}",
        f"#SBATCH --partition={cp.slurm_partition}",
        f"#SBATCH --ntasks=1",
        f"#SBATCH --cpus-per-task=1",
        f"#SBATCH --gres=gpu:1",
        f"#SBATCH --time={cp.slurm_time_inference}",
        f"#SBATCH --mem={cp.slurm_mem_inference}",
        f"#SBATCH -o {iteration_dir}/inference_%A_%a.out",
    ]
    if exclude_line:
        script_lines.append(exclude_line)
    script_lines += [
        f"export PYTHONPATH={shlex.quote(code_path)}:$PYTHONPATH",
        f"cd {shlex.quote(code_path)}",
        (
            f"{shlex.quote(python_exec)} {shlex.quote(_SLURM_WORKER)} "
            f"$SLURM_ARRAY_TASK_ID {shlex.quote(iteration_dir)} {shlex.quote(config_pkl)}"
        ),
    ]

    script_path = os.path.join(iteration_dir, "parallel_inf.sh")
    with open(script_path, "w") as fh:
        fh.write("\n".join(script_lines) + "\n")

    sbatch_out = subprocess.check_output(["sbatch", script_path], text=True).strip()
    job_id = _parse_sbatch_job_id(sbatch_out)
    print(
        f"  Submitted SLURM inference array job {job_id} (0-{num_gpus - 1}) ...",
        flush=True,
    )

    # ----- Poll squeue and wait for expected task outputs -----
    expected = num_gpus
    first_seen = False
    first_seen_wait = 0
    while True:
        res_files = glob.glob(os.path.join(iteration_dir, "allmols_virthits_*.pkl"))
        ids_files = glob.glob(os.path.join(iteration_dir, "used_zinc_ids_*.pkl"))
        if len(res_files) >= expected and len(ids_files) >= expected:
            break

        try:
            out = subprocess.check_output(
                ["squeue", "-h", "-j", job_id, "-o", "%T"],
                text=True,
            )
            states = [ln.strip() for ln in out.splitlines() if ln.strip()]
            if states:
                first_seen = True
                print(
                    f"  Inference array job {job_id} states={','.join(states)} | "
                    f"outputs {len(res_files)}/{expected}",
                    flush=True,
                )
                time.sleep(30)
                continue

            if not first_seen and first_seen_wait < 90:
                first_seen_wait += 5
                print(f"  Waiting for SLURM job {job_id} to appear in queue ...", flush=True)
                time.sleep(5)
                continue
            break
        except subprocess.CalledProcessError:
            break

    res_files = glob.glob(os.path.join(iteration_dir, "allmols_virthits_*.pkl"))
    ids_files = glob.glob(os.path.join(iteration_dir, "used_zinc_ids_*.pkl"))
    if len(res_files) < expected or len(ids_files) < expected:
        raise RuntimeError(
            "SLURM inference did not produce expected outputs "
            f"(job_id={job_id}, got allmols={len(res_files)}/{expected}, "
            f"used_ids={len(ids_files)}/{expected}). "
            f"Inspect {iteration_dir}/inference_<jobid>_<task>.out files."
        )

    print("  SLURM inference complete. Gathering results ...", flush=True)

    return _inference_gather(iteration_dir, top_k, config)


def _inference_gather(
    iteration_dir: str,
    top_k: int,
    config: ExperimentConfig,
) -> Tuple[List[Tuple], List[Tuple], Set[str]]:
    """Consolidate per-task scatter results into a single (top_heap, virt_hits, used_ids)."""
    result_files = glob.glob(os.path.join(iteration_dir, "allmols_virthits_*.pkl"))
    if not result_files:
        raise RuntimeError(
            f"No SLURM inference outputs found in {iteration_dir} (expected allmols_virthits_*.pkl)."
        )
    global_heap: List[Tuple] = []
    all_virtual_hits: List[Tuple] = []
    used_zinc_ids: Set[str] = set()

    for fpath in result_files:
        with open(fpath, "rb") as fh:
            task_heap, virtual_hits = pickle.load(fh)
        all_virtual_hits.extend(virtual_hits)
        for entry in task_heap:
            score, mol_id, smi = entry[0], entry[1], entry[2]
            if len(global_heap) < top_k:
                heapq.heappush(global_heap, (score, mol_id, smi))
            else:
                heapq.heappushpop(global_heap, (score, mol_id, smi))

    for fpath in glob.glob(os.path.join(iteration_dir, "used_zinc_ids_*.pkl")):
        with open(fpath, "rb") as fh:
            used_zinc_ids.update(pickle.load(fh))

    if len(all_virtual_hits) > top_k * 10:
        all_virtual_hits = random.sample(all_virtual_hits, top_k * 10)
    top_ids = {(mid, smi) for _, mid, smi in global_heap}
    all_virtual_hits = [
        (mid, smi, p) for mid, smi, p in all_virtual_hits if (mid, smi) not in top_ids
    ]
    selected_virt = random.sample(all_virtual_hits, min(top_k, len(all_virtual_hits)))

    return global_heap, selected_virt, used_zinc_ids


def run_inference_scatter(
    model: torch.nn.Module,
    mol_chunk: pd.DataFrame,
    used_zinc_ids: Set[str],
    config: ExperimentConfig,
    iteration_dir: str,
    task_id: int,
) -> None:
    """Run inference on one molecule pool chunk and write results to disk.

    Called by ``vinaAL/inference/slurm_worker.py`` for each SLURM array task.

    Outputs:
        ``{iteration_dir}/allmols_virthits_{task_id}.pkl`` — ``(top_heap, virtual_hits)``
        ``{iteration_dir}/used_zinc_ids_{task_id}.pkl``    — updated used zinc IDs
    """
    fingerprint = not _is_molformer(config)
    tokenizer = getattr(model, "tokenizer", None)
    acq_name = config.al_params.acquisition_function
    bs = config.model_hps.batch_size * 2
    top_k = config.al_params.al_budget

    available = mol_chunk[~mol_chunk["zinc_id"].isin(used_zinc_ids)].reset_index(drop=True)

    top_heap: List[Tuple] = []
    virtual_hits: List[Tuple] = []

    BATCH = 100_000
    for start in range(0, len(available), BATCH):
        chunk = available.iloc[start: start + BATCH]
        mol_ids = chunk["zinc_id"].tolist()
        smiles = chunk["smiles"].tolist()

        if fingerprint:
            feats = dense_morganfp(smiles)
            ds = TensorDataset(
                torch.tensor(feats, dtype=torch.float32),
                torch.zeros(len(feats), dtype=torch.long),
            )
            dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
            pred_labels, pred_proba, scores = predict_with_mlp(model, dl, acq_name)
        else:
            enc = tokenizer(smiles, padding=True, truncation=True, return_tensors="pt")
            ds = MolFormerDataset(enc, torch.zeros(len(smiles), dtype=torch.long))
            dl = DataLoader(ds, batch_size=bs // 4, shuffle=False, num_workers=0)
            pred_labels, pred_proba, scores = predict_with_molformer(model, dl, acq_name)

        for mol_id, smi, label, proba, score in zip(
            mol_ids, smiles, pred_labels, pred_proba, scores
        ):
            if label == 1:
                virtual_hits.append((mol_id, smi, float(proba)))
            entry = (float(score), mol_id, smi, int(label))
            if len(top_heap) < top_k:
                heapq.heappush(top_heap, entry)
            else:
                heapq.heappushpop(top_heap, entry)

    with open(os.path.join(iteration_dir, f"allmols_virthits_{task_id}.pkl"), "wb") as fh:
        pickle.dump((list(top_heap), virtual_hits), fh)
    with open(os.path.join(iteration_dir, f"used_zinc_ids_{task_id}.pkl"), "wb") as fh:
        pickle.dump(used_zinc_ids, fh)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_first_iteration(
    config: ExperimentConfig,
    molecule_df: pd.DataFrame,
    used_zinc_ids: Set[str],
    docking_backend: DockingBackend,
    scores_gt: Optional[dict],
    model: torch.nn.Module,
    base_path: str,
) -> Tuple[IterationData, Set[str], float]:
    """Sample and label the initial train/val/test splits.

    Args:
        config: Experiment configuration.
        molecule_df: Full molecule library DataFrame with columns
            ``['zinc_id', 'smiles']``.
        used_zinc_ids: Set of molecule IDs already used. Modified in place.
        docking_backend: Docking backend for scoring molecules.
        scores_gt: Optional pre-computed GT lookup ``{smiles: score}``.
        model: Initialised model (provides tokenizer for MoLFormer variants).
        base_path: Experiment output directory.

    Returns:
        ``(it0_data, used_zinc_ids, dock_cutoff)``
    """
    fingerprint = not _is_molformer(config)
    tokenizer = getattr(model, "tokenizer", None)
    total = config.al_params.initial_budget

    # ------------------------------------------------------------------
    # Phase 1: Sample molecule IDs and SMILES (no featurization yet)
    # ------------------------------------------------------------------
    print(f"  Sampling molecules — train: {total:,}  val: 50,000  test: 100,000",
          flush=True)
    train_ids, train_smiles = _sample_molecules(molecule_df, total, used_zinc_ids, seed=420)
    val_ids, val_smiles = _sample_molecules(molecule_df, 50, used_zinc_ids, seed=420)
    test_ids, test_smiles = _sample_molecules(molecule_df, 100, used_zinc_ids, seed=420)
    n_total = len(train_smiles) + len(val_smiles) + len(test_smiles)
    print(f"  Sampled {n_total:,} molecules in total.", flush=True)

    # ------------------------------------------------------------------
    # Phase 2: Docking
    # ------------------------------------------------------------------
    out_dir = os.path.join(base_path, "iteration_0", "vina_results")
    os.makedirs(out_dir, exist_ok=True)

    print(f"  Docking {len(train_smiles):,} training molecules ...", flush=True)
    train_scores = _get_scores(train_smiles, docking_backend, out_dir, scores_gt)
    print(f"  Docking {len(val_smiles):,} validation molecules ...", flush=True)
    val_scores = _get_scores(val_smiles, docking_backend, out_dir, scores_gt)
    print(f"  Docking {len(test_smiles):,} test molecules ...", flush=True)
    test_scores = _get_scores(test_smiles, docking_backend, out_dir, scores_gt)

    # Determine cutoff and binary labels
    if config.threshold_params.given_cutoff is not None:
        cutoff_fn = VirtHitsCutoff(cutoff_percent=1, cutoff=config.threshold_params.given_cutoff)
        dock_cutoff = cutoff_fn.get_cutoff(train_scores, fixed=True)
    else:
        cutoff_fn = VirtHitsCutoff(cutoff_percent=1)
        dock_cutoff = cutoff_fn.get_cutoff(train_scores, fixed=False)

    train_labels = _binarise(train_scores, dock_cutoff)
    val_labels   = _binarise(val_scores,   dock_cutoff)
    test_labels  = _binarise(test_scores,  dock_cutoff)

    print(f"  Docking cutoff : {dock_cutoff:.4f} kcal/mol", flush=True)
    print(f"  Actives — train: {sum(train_labels):,}  "
          f"val: {sum(val_labels):,}  test: {sum(test_labels):,}", flush=True)

    # ------------------------------------------------------------------
    # Phase 3: Featurize (fingerprint or tokenize)
    # ------------------------------------------------------------------
    print(f"  Featurizing molecules for model input ...", flush=True)
    train_feats = _featurize(train_smiles, tokenizer, fingerprint)
    val_feats   = _featurize(val_smiles,   tokenizer, fingerprint)
    test_feats  = _featurize(test_smiles,  tokenizer, fingerprint)
    print(f"  Featurization complete.", flush=True)

    it0 = IterationData(
        train=SplitData(
            mol_ids=train_ids, smiles=train_smiles, features=train_feats,
            dock_scores=train_scores, dock_labels=train_labels,
            cutoff=float(dock_cutoff),
        ),
        validation=SplitData(
            mol_ids=val_ids, smiles=val_smiles, features=val_feats,
            dock_scores=val_scores, dock_labels=val_labels,
        ),
        test=SplitData(
            mol_ids=test_ids, smiles=test_smiles, features=test_feats,
            dock_scores=test_scores, dock_labels=test_labels,
        ),
    )

    return it0, used_zinc_ids, float(dock_cutoff)


def run_subsequent_iterations(
    model: torch.nn.Module,
    molecule_df: pd.DataFrame,
    dock_cutoff: float,
    it0_val_metrics: dict,
    it0_test_metrics: dict,
    config: ExperimentConfig,
    train_data: Dict[int, IterationData],
    used_zinc_ids: Set[str],
    docking_backend: DockingBackend,
    scores_gt: Optional[dict],
    val_proba: list,
    val_labels: list,
    base_path: str,
) -> None:
    """Main active learning loop (iterations 1 … N).

    Args:
        model: Trained model from iteration 0.
        molecule_df: Full molecule library DataFrame.
        dock_cutoff: Docking score cutoff from iteration 0.
        it0_val_metrics: Validation metrics dict from iteration 0.
        it0_test_metrics: Test metrics dict from iteration 0.
        config: Experiment configuration.
        train_data: Dict mapping iteration index → IterationData.
            Will be updated in place with each new iteration's data.
        used_zinc_ids: Set of used molecule IDs. Updated in place.
        docking_backend: Docking backend.
        scores_gt: Optional pre-computed GT lookup.
        val_proba: Predicted validation probabilities from iteration 0.
        val_labels: True validation labels from iteration 0.
        base_path: Experiment base output directory.
    """
    import wandb

    wandb_key = os.environ.get("WANDB_API_KEY", "")
    if wandb_key:
        wandb.login(key=wandb_key)

    it0_data = train_data[0]
    fingerprint = not _is_molformer(config)
    tokenizer = getattr(model, "tokenizer", None)

    if config.threshold_params.given_cutoff is not None:
        cutoff_fn = VirtHitsCutoff(cutoff_percent=1, cutoff=config.threshold_params.given_cutoff)
    else:
        cutoff_fn = VirtHitsCutoff(cutoff_percent=1)
        dock_cutoff = cutoff_fn.get_cutoff(it0_data.train.dock_scores, fixed=False)

    with wandb.init(
        project=config.global_params.wandb_project,
        name=config.wandb_run_name(),
        config=config.model_dump(),
        mode=os.environ.get("WANDB_MODE", "online"),
    ):
        t0 = time.time()

        # Log iteration-0 metrics
        wandb.log({
            "iteration": 0,
            "time": 0.0,
            "Val_F1": it0_val_metrics["f1"],
            "Val_AUC": it0_val_metrics["auc"],
            "Val_Precision": it0_val_metrics["precision"],
            "Val_Recall": it0_val_metrics["recall"],
            "AprioriTest_F1": it0_test_metrics["f1"],
            "AprioriTest_AUC": it0_test_metrics["auc"],
            "Apriori_enrichment1": it0_test_metrics.get("enrichment_1", 0.0),
        })

        for iteration in range(1, config.al_params.n_iterations):
            print(f"\n{'='*60}")
            print(f"AL Iteration {iteration}/{config.al_params.n_iterations - 1}")
            print(f"{'='*60}")

            iter_dir = os.path.join(base_path, f"iteration_{iteration}")
            os.makedirs(iter_dir, exist_ok=True)

            # ---- Inference on unlabeled pool ----
            available_df = (
                molecule_df[~molecule_df["zinc_id"].isin(used_zinc_ids)]
                if config.al_params.drop_db
                else molecule_df
            )
            top_heap, virtual_hits, used_zinc_ids = _run_pool_inference(
                model, available_df, used_zinc_ids, config,
                config.al_params.al_budget,
                np.array(val_labels), np.array(val_proba),
                iteration_dir=iter_dir,
                base_path=base_path,
            )

            # Sort top-k descending
            top_k_mols = sorted(top_heap, reverse=True, key=lambda x: x[0])
            acq_smiles = [smi for _, _, smi in top_k_mols]
            acq_ids = [mid for _, mid, _ in top_k_mols]
            used_zinc_ids.update(acq_ids)

            print(f"Acquired {len(acq_smiles)} molecules | virtual hits: {len(virtual_hits)}")

            # ---- Dock acquired molecules ----
            dock_out = os.path.join(iter_dir, "vina_results")
            os.makedirs(dock_out, exist_ok=True)
            new_scores = _get_scores(acq_smiles, docking_backend, dock_out, scores_gt)

            # ---- New training features ----
            if fingerprint:
                new_feats = dense_morganfp(acq_smiles)
            else:
                new_feats = tokenizer(acq_smiles, padding=True, truncation=True, return_tensors="pt")

            # ---- Update cutoff ----
            prev_data = train_data[iteration - 1]
            all_scores = list(prev_data.train.dock_scores) + new_scores
            dock_cutoff = cutoff_fn.get_cutoff(
                all_scores, fixed=config.threshold_params.fixed_cutoff
            )
            print(f"Updated docking cutoff: {dock_cutoff:.4f}")

            # ---- Aggregate training data ----
            if fingerprint:
                agg_feats = np.concatenate([prev_data.train.features, new_feats])
            else:
                # For MoLFormer: keep smiles lists, re-tokenise in _prepare_loaders
                agg_feats = None

            agg_mol_ids = prev_data.train.mol_ids + acq_ids
            agg_smiles = prev_data.train.smiles + acq_smiles
            agg_scores = list(prev_data.train.dock_scores) + new_scores
            agg_labels = _binarise(agg_scores, dock_cutoff)

            # ---- Dock virtual hits (next iteration's validation) ----
            virt_smiles = [smi for _, smi, _ in virtual_hits]
            virt_ids = [mid for mid, _, _ in virtual_hits]
            virt_scores = _get_scores(virt_smiles, docking_backend, dock_out, scores_gt)
            virt_labels = _binarise(virt_scores, dock_cutoff)

            if fingerprint:
                virt_feats = dense_morganfp(virt_smiles)
            else:
                virt_feats = virt_smiles  # stored as smiles; tokenised in loader

            new_it_data = IterationData(
                train=SplitData(
                    mol_ids=agg_mol_ids,
                    smiles=agg_smiles,
                    features=agg_feats if fingerprint else agg_smiles,
                    dock_scores=agg_scores,
                    dock_labels=agg_labels,
                    cutoff=float(dock_cutoff),
                ),
                validation=SplitData(
                    mol_ids=virt_ids,
                    smiles=virt_smiles,
                    features=virt_feats,
                    dock_scores=virt_scores,
                    dock_labels=virt_labels,
                ),
                test=it0_data.test,          # apriori test set is fixed
            )
            train_data[iteration] = new_it_data

            print(f"Train labels: {Counter(agg_labels)}")
            print(f"Val labels  : {Counter(virt_labels)}")

            # ---- Retrain ----
            train_loader, val_loader, test_loader = _prepare_loaders(new_it_data, model, config)

            if _is_molformer(config):
                model, val_loss, val_metrics, val_proba, val_labels = train_molformer_model(
                    model, train_loader, val_loader, config,
                    model_save_path=iter_dir,
                )
            else:
                model, val_loss, val_metrics, val_proba, val_labels = train_mlp_model(
                    model, train_loader, val_loader,
                    al_iteration=iteration,
                    config=config,
                    model_save_path=iter_dir,
                )

            torch.save(
                model.state_dict(),
                os.path.join(iter_dir, f"docking_model_{config.global_params.model_architecture}.pt"),
            )

            # ---- Evaluate on apriori test set ----
            test_true = np.array(it0_data.test.dock_labels)
            if _is_molformer(config):
                test_pred_labels, test_pred_proba, _ = predict_with_molformer(
                    model, test_loader, acquisition_function="greedy"
                )
            else:
                test_pred_labels, test_pred_proba, _ = predict_with_mlp(
                    model, test_loader, acquisition_function="greedy"
                )
            test_metrics = log_metrics(test_true, test_pred_labels, iteration)
            test_metrics["enrichment_1"] = compute_enrichment(test_pred_proba, test_true)

            # ---- Log to W&B ----
            wandb.log({
                "iteration": iteration,
                "time": time.time() - t0,
                "val_loss": val_loss,
                "Val_F1": val_metrics["f1"],
                "Val_AUC": val_metrics["auc"],
                "Val_Precision": val_metrics["precision"],
                "Val_Recall": val_metrics["recall"],
                "AprioriTest_F1": test_metrics["f1"],
                "AprioriTest_AUC": test_metrics["auc"],
                "Apriori_enrichment1": test_metrics["enrichment_1"],
                "DDcutoff": dock_cutoff,
                "available_mols": len(available_df),
            })

            # ---- Persist iteration state ----
            with open(os.path.join(iter_dir, "train_data_class.pkl"), "wb") as fh:
                pickle.dump(train_data, fh)

            if config.al_params.clear_prev_iterations and iteration > 1:
                prev_iter_dir = os.path.join(base_path, f"iteration_{iteration - 1}")
                removed = clear_iter(
                    prev_iter_dir,
                    model_clean=config.al_params.clear_iter_model_files,
                    remove_vina_results=config.al_params.clear_iter_remove_vina_results,
                )
                print(
                    f"Cleared {removed} artifact(s) from {prev_iter_dir}",
                    flush=True,
                )

    print("Active learning complete.")


def run_final_docking(
    train_data: Dict[int, IterationData],
    config: ExperimentConfig,
    docking_backend: DockingBackend,
    scores_gt: Optional[dict],
    base_path: str,
) -> Optional[str]:
    """Perform a post-AL final docking pass and write ranked final candidates.

    The final ranking combines:
      1) molecules already docked during AL that pass the final docking cutoff, and
      2) top virtual hits from the last iteration after real docking.

    Returns:
        Path to the final CSV file, or None when no final docking is performed.
    """
    if not config.al_params.final_docking:
        print("Final docking skipped (al_params.final_docking=false).", flush=True)
        return None

    if not train_data:
        print("Final docking skipped (no train_data available).", flush=True)
        return None

    last_iteration = max(train_data.keys())
    iteration_dir = os.path.join(base_path, f"iteration_{last_iteration}")
    all_mols_virthits_files = glob.glob(os.path.join(iteration_dir, "allmols_virthits_*.pkl"))
    if not all_mols_virthits_files:
        print(
            f"Final docking skipped (no virtual-hit files found in {iteration_dir}).",
            flush=True,
        )
        return None

    all_virtual_hits: List[Tuple[str, str, float]] = []
    for fpath in all_mols_virthits_files:
        with open(fpath, "rb") as fh:
            _, virtual_hits = pickle.load(fh)
        all_virtual_hits.extend(virtual_hits)

    final_data = train_data[last_iteration]
    final_cutoff = float(final_data.train.cutoff)
    top_k = int(config.al_params.final_docking_top_k)
    dock_tolerance = float(config.al_params.final_docking_tolerance)

    already_active = [
        (mid, smi, score)
        for mid, smi, score in zip(
            final_data.train.mol_ids,
            final_data.train.smiles,
            final_data.train.dock_scores,
        )
        if score < final_cutoff
    ]

    needed = max(top_k - len(already_active), 0)
    n_to_dock = int((1.0 + dock_tolerance) * needed)

    top_virtual_hits = sorted(all_virtual_hits, key=lambda x: x[2], reverse=True)[:n_to_dock]
    dock_mol_ids = [mid for mid, _, _ in top_virtual_hits]
    dock_smiles = [smi for _, smi, _ in top_virtual_hits]

    final_dock_dir = os.path.join(base_path, "final_docking")
    os.makedirs(final_dock_dir, exist_ok=True)

    dock_scores: List[float] = []
    if dock_smiles:
        dock_scores = _get_scores(dock_smiles, docking_backend, final_dock_dir, scores_gt)

    docked_virtual = [(mid, smi, ds) for mid, smi, ds in zip(dock_mol_ids, dock_smiles, dock_scores)]

    combined = already_active + docked_virtual
    combined_sorted = sorted(combined, key=lambda x: x[2])
    top_final = combined_sorted[:top_k]

    out_df = pd.DataFrame(top_final, columns=["mol_id", "smiles", "dock_score"])
    out_csv = os.path.join(final_dock_dir, "final_dock_res.csv")
    out_df.to_csv(out_csv, index=False)
    print(
        f"Final docking complete. Saved {len(out_df)} molecules to {out_csv}",
        flush=True,
    )
    return out_csv
