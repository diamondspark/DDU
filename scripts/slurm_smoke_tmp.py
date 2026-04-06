import argparse
import os
import pickle
from pathlib import Path

import pandas as pd

from vinaAL.config.schema import load_config
from vinaAL.active_learning.loop import _run_pool_inference_slurm

def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Submit a tiny SLURM inference smoke run.")
    parser.add_argument(
        "--config",
        default=str(repo_root / "config" / "params.yml"),
        help="Path to config YAML.",
    )
    parser.add_argument(
        "--base-dir",
        default=str(repo_root / "experiments" / "slurm_smoke"),
        help="Output base directory for smoke artifacts.",
    )
    parser.add_argument("--num-mols", type=int, default=20, help="Number of dummy molecules.")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k for helper call.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    base = Path(args.base_dir)
    it = base / "iteration_1"
    it.mkdir(parents=True, exist_ok=True)
    with open(base / "config.pkl", "wb") as f:
        pickle.dump(cfg, f)

    available = pd.DataFrame(
        {
            "zinc_id": [f"TEST{i}" for i in range(args.num_mols)],
            "smiles": ["CCO"] * args.num_mols,
        }
    )

    print("calling helper")
    try:
        _run_pool_inference_slurm(available, set(), cfg, args.top_k, str(it), str(base))
        print("helper returned")
    except Exception as exc:
        print(type(exc).__name__, str(exc))


if __name__ == "__main__":
    main()
