#!/usr/bin/env python
"""
End-to-end smoke test for the vinaAL active learning pipeline.

Tests (in order):
  1. ZINC15 data loading for the 6iiu target (real CSV, small 500-mol sample)
  2. VinaDockingBackend — GT lookup path (returns pre-computed scores from CSV)
  3. VinaDockingBackend — real docking path (1 molecule; skipped if QuickVina
     binary is absent or unreachable)
  4. Full AL loop with mlp3K:
       * run_first_iteration (initial_budget=200, val/test capped via monkeypatching)
       * 1 AL iteration via run_subsequent_iterations
  5. Checkpoint (.pt) written to disk
  6. Metrics returned are valid (keys present, values finite)

Usage::

    python scripts/test_e2e.py [--arch {mlp3K,advanced_molformer}]
                                [--target 6iiu]
                                [--data-dir /path/to/data]

Runtime: ~2-5 min on GPU (mlp3K), longer for advanced_molformer.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# ---- make sure the package is importable even without pip install -e . ----
_repo = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_repo))

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"
SKIP = "\033[93mSKIP\033[0m"
_results: list[tuple[str, str, str]] = []   # (test_name, status, detail)


def report(name: str, ok: bool, detail: str = "") -> None:
    status = PASS if ok else FAIL
    _results.append((name, "PASS" if ok else "FAIL", detail))
    tag = f"[{status}]"
    suffix = f"  — {detail}" if detail else ""
    print(f"  {tag}  {name}{suffix}")


def skip(name: str, reason: str) -> None:
    _results.append((name, "SKIP", reason))
    print(f"  [{SKIP}]  {name}  — {reason}")


# ===========================================================================
# 1. Data loading
# ===========================================================================

def test_data_loading(data_dir: str, target: str):
    print("\n[1] Data loading")
    csv_path = os.path.join(data_dir, "ZINC15_1M_smiles_12tgt_vina.csv")
    try:
        df = pd.read_csv(csv_path)
        required = {"zinc_id", "smiles", f"{target}_dockscores"}
        missing = required - set(df.columns)
        report(
            "CSV loads and has required columns",
            not missing,
            f"missing: {missing}" if missing else f"{len(df):,} rows",
        )
        score_col = f"{target}_dockscores"
        n_nonzero = (df[score_col] != 0).sum()
        report(
            "Non-zero docking scores present",
            n_nonzero > 0,
            f"{n_nonzero:,} / {len(df):,} molecules have scores",
        )
        return df
    except FileNotFoundError:
        report("CSV loads", False, f"file not found: {csv_path}")
        return None
    except Exception as exc:
        report("CSV loads", False, str(exc))
        return None


# ===========================================================================
# 2. VinaDockingBackend — GT lookup
# ===========================================================================

def test_gt_lookup(df: pd.DataFrame, target: str):
    print("\n[2] VinaDockingBackend — GT lookup path")
    from vinaAL.docking.vina import VinaDockingBackend

    try:
        backend = VinaDockingBackend(target=target, vina_path="")
        report("Backend initialised", True)
    except Exception as exc:
        report("Backend initialised", False, str(exc))
        return None, None

    sample = df.head(20)
    smiles = sample["smiles"].tolist()
    scores_gt = dict(zip(df["smiles"], df[f"{target}_dockscores"]))

    try:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            scores = backend.dock(smiles, tmp, scores_gt=scores_gt)

        report("dock() returns correct length", len(scores) == len(smiles),
               f"got {len(scores)}, expected {len(smiles)}")

        expected = [float(scores_gt[s]) for s in smiles]
        match = all(abs(a - b) < 1e-6 for a, b in zip(scores, expected))
        report("GT scores returned exactly", match,
               "first 3: " + str([f"{s:.2f}" for s in scores[:3]]))

        negative = sum(1 for s in scores if s < 0)
        report("Majority of scores are negative (kcal/mol)",
               negative > len(scores) * 0.5,
               f"{negative}/{len(scores)} negative")

        return backend, scores_gt
    except Exception as exc:
        report("dock() with GT lookup", False, traceback.format_exc(limit=3))
        return None, None


# ===========================================================================
# 3. VinaDockingBackend — real docking (optional)
# ===========================================================================

def test_real_docking(backend, target: str):
    print("\n[3] VinaDockingBackend — real docking path (1 molecule)")
    import shutil
    import tempfile

    vina_bin = os.environ.get("QUICKVINA_PATH", "QuickVina2-GPU-2-1")
    if not shutil.which(vina_bin) and not os.path.isfile(vina_bin):
        skip("Real docking (1 molecule)", f"QuickVina binary not found: '{vina_bin}'")
        return

    aspirin = "CC(=O)OC1=CC=CC=C1C(=O)O"
    try:
        with tempfile.TemporaryDirectory() as tmp:
            t0 = time.time()
            scores = backend.dock([aspirin], tmp, scores_gt=None)
            elapsed = time.time() - t0

        report("Real docking completes", True, f"score={scores[0]:.2f} in {elapsed:.1f}s")
        report("Real docking score is negative", scores[0] < 0,
               f"score={scores[0]:.2f}")
    except Exception as exc:
        report("Real docking (1 molecule)", False, traceback.format_exc(limit=3))


# ===========================================================================
# 4. Full AL loop
# ===========================================================================

def test_al_loop(df: pd.DataFrame, scores_gt: dict, target: str,
                 arch: str, output_dir: str):
    print(f"\n[4] Full AL loop  arch={arch}  target={target}")

    from vinaAL.active_learning import loop as loop_mod
    from vinaAL.active_learning.loop import (
        IterationData, _initialize_model, _prepare_loaders, run_first_iteration,
    )
    from vinaAL.config.schema import (
        ALParams, ExperimentConfig, GlobalParams, ModelHPs, ThresholdParams,
    )
    from vinaAL.docking.vina import VinaDockingBackend
    from vinaAL.metrics import compute_enrichment, log_metrics
    from vinaAL.training.predictor import predict_with_mlp, predict_with_molformer
    from vinaAL.training.trainer import train_mlp_model, train_molformer_model

    # ---- config ----
    config = ExperimentConfig(
        global_params=GlobalParams(
            model_architecture=arch,
            target=target,
            dock_pgm="vina",
            loss="crossentropy",
            code_path=str(_repo),
            project_path=output_dir,
            expt_name="smoke",
        ),
        al_params=ALParams(
            acquisition_function="greedy",
            initial_budget=200,
            al_budget=20,
            n_iterations=2,
            drop_db=False,
        ),
        model_hps=ModelHPs(
            num_gpus=1,
            n_epochs=2,
            lr=1e-3,
            batch_size=32,
            patience=1,
        ),
        threshold_params=ThresholdParams(fixed_cutoff=True, given_cutoff=-7.0),
    )

    # Use a small molecule sample so the test is fast
    mol_df = df.sample(n=min(2000, len(df)), random_state=42).reset_index(drop=True)
    mol_df = mol_df[mol_df[f"{target}_dockscores"] != 0].reset_index(drop=True)

    # ---- patch _sample_molecules to use small val/test sizes ----
    real_sample_molecules = loop_mod._sample_molecules
    call_count = [0]

    def small_sample_molecules(molecule_df, n, used_zinc_ids, seed=None):
        call_count[0] += 1
        if call_count[0] == 2:   # val (hardcoded 50_000)
            n = 100
        elif call_count[0] == 3: # test (hardcoded 100_000)
            n = 100
        return real_sample_molecules(molecule_df, n, used_zinc_ids, seed)

    loop_mod._sample_molecules = small_sample_molecules

    try:
        # ---- model ----
        try:
            model = _initialize_model(arch)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = model.to(device)
            report("Model initialised", True, f"device={device}")
        except Exception as exc:
            report("Model initialised", False, traceback.format_exc(limit=4))
            return

        backend = VinaDockingBackend(target=target, vina_path="")

        # ---- iteration 0 ----
        try:
            used_ids: set = set()
            it0, used_ids, cutoff = run_first_iteration(
                config=config,
                molecule_df=mol_df,
                used_zinc_ids=used_ids,
                docking_backend=backend,
                scores_gt=scores_gt,
                model=model,
                base_path=output_dir,
            )
            report("run_first_iteration completes", True,
                   f"cutoff={cutoff:.3f}, train={len(it0.train.mol_ids)}, "
                   f"val={len(it0.validation.mol_ids)}, test={len(it0.test.mol_ids)}")
            report("Train labels contain both classes",
                   len(set(it0.train.dock_labels)) == 2,
                   f"labels: {set(it0.train.dock_labels)}")
        except Exception as exc:
            report("run_first_iteration", False, traceback.format_exc(limit=4))
            return

        # ---- prepare loaders & train ----
        try:
            train_loader, val_loader, test_loader = _prepare_loaders(it0, model, config)
            report("DataLoaders created", True,
                   f"train_batches={len(train_loader)}, val_batches={len(val_loader)}")
        except Exception as exc:
            report("DataLoaders created", False, traceback.format_exc(limit=4))
            return

        is_molformer = arch in ("molformer", "enhanced_molformer", "advanced_molformer")
        try:
            if is_molformer:
                model, val_loss, val_metrics, val_proba, val_labels = train_molformer_model(
                    model, train_loader, val_loader, config, model_save_path=output_dir
                )
                pred_val_labels, pred_val_proba, _ = predict_with_molformer(
                    model, val_loader, acquisition_function="greedy"
                )
                pred_test_labels, pred_test_proba, _ = predict_with_molformer(
                    model, test_loader, acquisition_function="greedy"
                )
            else:
                model, val_loss, val_metrics, val_proba, val_labels = train_mlp_model(
                    model, train_loader, val_loader,
                    al_iteration=0, config=config, model_save_path=output_dir
                )
                pred_val_labels, pred_val_proba, _ = predict_with_mlp(
                    model, val_loader, acquisition_function="greedy"
                )
                pred_test_labels, pred_test_proba, _ = predict_with_mlp(
                    model, test_loader, acquisition_function="greedy"
                )

            report("Iteration-0 training completes", True,
                   f"val_loss={val_loss:.4f}")
            report("val_metrics keys present",
                   all(k in val_metrics for k in ("f1", "auc", "precision", "recall")),
                   str({k: round(v, 3) for k, v in val_metrics.items()
                        if k in ("f1", "auc", "precision", "recall")}))

            ef = compute_enrichment(np.array(pred_test_proba), np.array(it0.test.dock_labels))
            report("Enrichment factor is finite", math.isfinite(ef), f"EF@1%={ef:.2f}")
        except Exception as exc:
            report("Iteration-0 training", False, traceback.format_exc(limit=4))
            return

        # ---- checkpoint ----
        ckpt_path = os.path.join(output_dir, f"docking_model_{arch}.pt")
        torch.save(model.state_dict(), ckpt_path)
        report("Checkpoint saved", os.path.isfile(ckpt_path), ckpt_path)

        # ---- AL iteration 1 (with wandb disabled) ----
        os.environ.setdefault("WANDB_MODE", "disabled")
        from vinaAL.active_learning.loop import run_subsequent_iterations

        try:
            it0_test_metrics = log_metrics(
                it0.test.dock_labels, pred_test_labels.tolist(), 0
            )
            it0_test_metrics["enrichment_1"] = ef

            run_subsequent_iterations(
                model=model,
                molecule_df=mol_df,
                dock_cutoff=cutoff,
                it0_val_metrics=val_metrics,
                it0_test_metrics=it0_test_metrics,
                config=config,
                train_data={0: it0},
                used_zinc_ids=used_ids,
                docking_backend=backend,
                scores_gt=scores_gt,
                val_proba=list(val_proba),
                val_labels=list(val_labels),
                base_path=output_dir,
            )
            report("run_subsequent_iterations (1 cycle) completes", True)

            iter1_ckpt = os.path.join(
                output_dir, "iteration_1",
                f"docking_model_{arch}.pt",
            )
            report("Iteration-1 checkpoint saved", os.path.isfile(iter1_ckpt))
        except Exception as exc:
            report("run_subsequent_iterations", False, traceback.format_exc(limit=4))

    finally:
        loop_mod._sample_molecules = real_sample_molecules   # always restore


# ===========================================================================
# Summary
# ===========================================================================

def print_summary():
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    passed = sum(1 for _, s, _ in _results if s == "PASS")
    failed = sum(1 for _, s, _ in _results if s == "FAIL")
    skipped = sum(1 for _, s, _ in _results if s == "SKIP")
    for name, status, detail in _results:
        colour = PASS if status == "PASS" else (FAIL if status == "FAIL" else SKIP)
        suffix = f"  {detail}" if detail and status == "FAIL" else ""
        print(f"  [{colour}]  {name}{suffix}")
    print(f"\n  Passed: {passed}  Failed: {failed}  Skipped: {skipped}")
    print("=" * 60)
    return failed == 0


# ===========================================================================
# Entry point
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(description="vinaAL end-to-end smoke test")
    parser.add_argument("--arch", default="mlp3K",
                        choices=["mlp3K", "mlpTx", "molformer",
                                 "enhanced_molformer", "advanced_molformer"],
                        help="Model architecture to test (default: mlp3K for speed)")
    parser.add_argument("--target", default="6iiu",
                        help="Docking target (default: 6iiu)")
    parser.add_argument("--data-dir",
                        default=os.environ.get("VINAL_DATA_DIR", ""),
                        help="Directory containing ZINC15_1M_smiles_12tgt_vina.csv "
                             "(or set VINAL_DATA_DIR env var)")
    args = parser.parse_args()

    import tempfile
    output_dir = tempfile.mkdtemp(prefix="vinaAL_smoke_")
    print(f"Output dir: {output_dir}")
    print(f"Arch: {args.arch}  |  Target: {args.target}  |  Data: {args.data_dir}")

    # 1. Data loading
    df = test_data_loading(args.data_dir, args.target)
    if df is None:
        print_summary()
        sys.exit(1)

    # 2. GT lookup
    backend, scores_gt = test_gt_lookup(df, args.target)
    if backend is None:
        print_summary()
        sys.exit(1)

    # 3. Real docking (optional)
    test_real_docking(backend, args.target)

    # 4. Full AL loop
    test_al_loop(df, scores_gt, args.target, args.arch, output_dir)

    # Summary
    ok = print_summary()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
