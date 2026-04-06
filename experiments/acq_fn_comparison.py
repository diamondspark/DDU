"""
Acquisition function comparison — SLURM job-array experiment runner.

Each array task (indexed by ``seed_idx``) maps to one combination in the
factorial grid below.  All pipeline logic lives in ``vinaAL.pipeline``;
this script only resolves the grid index and patches the config.

Primary use case (single run):
    vinaAL-run config/params.yml

SLURM array use case (7 targets in parallel):
    sbatch scripts/run_acq_fn_comparison.sh

Usage::

    python experiments/acq_fn_comparison.py config/params.yml <seed_idx>
"""
from __future__ import annotations

import argparse
import os
from itertools import product
from pathlib import Path

from vinaAL.config.schema import load_config
from vinaAL.pipeline import run_experiment

# ---------------------------------------------------------------------------
# Experiment grid
# ---------------------------------------------------------------------------
TARGETS_LIST = ["6iiu", "4yay", "2zv2", "5ek0", "5l2s", "6d6t", "4f8h"]
ACQ_FN_LIST = ["bald"]
ARCH_LIST = ["advanced_molformer"]
DROP_DB_LIST = [False]
FIXED_CUTOFF_LIST = [True]


def _build_grid():
    return list(product(TARGETS_LIST, ACQ_FN_LIST, ARCH_LIST, DROP_DB_LIST, FIXED_CUTOFF_LIST))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Acq-fn comparison: SLURM grid runner."
    )
    parser.add_argument("config_path", type=str, help="Path to params.yml")
    parser.add_argument("seed_idx", type=int, help="SLURM array task index")
    args = parser.parse_args()

    grid = _build_grid()
    if args.seed_idx >= len(grid):
        raise IndexError(
            f"seed_idx {args.seed_idx} out of range "
            f"(grid has {len(grid)} entries)."
        )

    target, acq_fn, arch, drop_db, fixed_cutoff = grid[args.seed_idx]
    print(f"Grid entry {args.seed_idx}/{len(grid)-1}: "
          f"target={target}  acq_fn={acq_fn}  arch={arch}  "
          f"drop_db={drop_db}  fixed_cutoff={fixed_cutoff}")

    config = load_config(args.config_path)
    config.global_params.model_architecture = arch
    config.global_params.target = target
    config.al_params.acquisition_function = acq_fn
    config.al_params.drop_db = drop_db
    config.threshold_params.fixed_cutoff = (
        True if config.threshold_params.given_cutoff else fixed_cutoff
    )

    expt_desc = (
        f"{config.global_params.expt_name}_"
        f"{target}_{acq_fn}_{arch}_{drop_db}_{fixed_cutoff}"
    )
    config.global_params.project_name = expt_desc
    base_path = str(config.global_params.project_path / expt_desc)

    run_experiment(config, base_path)


if __name__ == "__main__":
    main()
