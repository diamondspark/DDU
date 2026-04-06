"""
DDU command-line interface.

Installed as the ``vinaAL-run`` console script via pyproject.toml.

Usage::

    vinaAL-run config/params.yml
    vinaAL-run config/params.yml --wandb-mode disabled
    vinaAL-run config/params.yml --output-dir ./runs/my_run

The config file (params.yml) is the single source of truth for all
experiment settings.  Edit it, then run this command.
"""
from __future__ import annotations

import argparse
import os
import sys


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vinaAL-run",
        description=(
            "DDU: Active Learning accelerated virtual screening.\n"
            "Edit config/params.yml, then run: vinaAL-run config/params.yml"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "config",
        help="Path to the params.yml configuration file.",
    )
    p.add_argument(
        "--output-dir",
        default=None,
        metavar="DIR",
        help=(
            "Override the output directory. "
            "Default: project_path/expt_name_target_acqfn_arch from config."
        ),
    )
    p.add_argument(
        "--wandb-mode",
        default=None,
        choices=["online", "offline", "disabled"],
        metavar="MODE",
        help="Override WANDB_MODE (online | offline | disabled).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Load config and data, print experiment summary, then exit.",
    )
    return p


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    # ---- Apply env overrides before any imports that touch W&B -------------
    if args.wandb_mode:
        os.environ["WANDB_MODE"] = args.wandb_mode

    # ---- Load config -------------------------------------------------------
    from vinaAL.config.schema import load_config

    try:
        config = load_config(args.config)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"ERROR: config validation failed — {exc}", file=sys.stderr)
        sys.exit(1)

    # ---- Resolve output directory ------------------------------------------
    if args.output_dir:
        base_path = args.output_dir
    else:
        base_path = str(config.global_params.project_path / config.wandb_run_name())

    portability_warnings = config.portability_warnings()
    for warning in portability_warnings:
        print(f"WARNING: {warning}", file=sys.stderr)

    try:
        config.validate_runtime()
    except Exception as exc:
        print(f"ERROR: runtime preflight failed — {exc}", file=sys.stderr)
        sys.exit(1)

    # ---- Dry-run: just print summary and exit ------------------------------
    if args.dry_run:
        _print_summary(config, base_path)
        print("\n[dry-run] Exiting without running.")
        return

    # ---- Run ---------------------------------------------------------------
    from vinaAL.pipeline import run_experiment

    run_experiment(config, base_path)


def _print_summary(config, base_path: str) -> None:
    gp = config.global_params
    al = config.al_params
    hp = config.model_hps
    tp = config.threshold_params

    print("\n" + "=" * 60)
    print("  DDU Experiment Summary")
    print("=" * 60)
    print(f"  Config            : validated OK")
    print(f"  Target            : {gp.target}")
    print(f"  Architecture      : {gp.model_architecture}")
    print(f"  Acquisition fn    : {al.acquisition_function}")
    print(f"  Initial budget    : {al.initial_budget:,} molecules")
    print(f"  AL budget/iter    : {al.al_budget:,} molecules")
    print(f"  AL iterations     : {al.n_iterations}")
    print(f"  Epochs/iter       : {hp.n_epochs}  (patience={hp.patience})")
    print(f"  Docking cutoff    : {'fixed @ ' + str(tp.given_cutoff) if tp.given_cutoff else 'dynamic (1st percentile)'}")
    print(f"  Drop-DB           : {al.drop_db}")
    print(f"  Compute mode      : {config.compute_params.mode}  ({config.compute_params.num_gpus} GPU(s))")
    print(f"  W&B mode          : {os.environ.get('WANDB_MODE', 'online')}")
    print(f"  Output directory  : {base_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
