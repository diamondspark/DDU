#!/usr/bin/env python
"""
SLURM array task worker for pool inference.

Called by the array job script generated during SLURM inference scatter:

    python slurm_worker.py <task_id> <iteration_dir> <config_path>

Args:
    task_id      : int — SLURM_ARRAY_TASK_ID, selects which mol-pool chunk to process.
    iteration_dir: str — directory containing split_mol_df_{task_id}.pkl and used_zinc_ids.pkl;
                         also where results are written.
    config_path  : str — path to config.pkl (pickled ExperimentConfig).

Outputs written to iteration_dir:
    allmols_virthits_{task_id}.pkl  — (top_heap, virtual_hits)
    used_zinc_ids_{task_id}.pkl     — updated used_zinc_ids set
"""
from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import torch


def main() -> None:
    if len(sys.argv) != 4:
        print("Usage: slurm_worker.py <task_id> <iteration_dir> <config_path>")
        sys.exit(1)

    task_id = int(sys.argv[1])
    iteration_dir = sys.argv[2]
    config_path = sys.argv[3]

    # Load config
    with open(config_path, "rb") as fh:
        config = pickle.load(fh)

    # Load molecule chunk for this task
    chunk_path = os.path.join(iteration_dir, f"split_mol_df_{task_id}.pkl")
    with open(chunk_path, "rb") as fh:
        mol_chunk = pickle.load(fh)

    # Load used_zinc_ids (shared starting set)
    with open(os.path.join(iteration_dir, "used_zinc_ids.pkl"), "rb") as fh:
        used_zinc_ids = pickle.load(fh)

    # Derive previous iteration model path
    iteration_dir = iteration_dir.rstrip("/")
    iteration_num = int(iteration_dir.split("_")[-1])
    prev_iter_dir = iteration_dir.replace(
        f"iteration_{iteration_num}", f"iteration_{iteration_num - 1}"
    )
    arch = config.global_params.model_architecture
    model_path = os.path.join(prev_iter_dir, f"docking_model_{arch}.pt")

    # Initialise and load model
    from vinaAL.active_learning.loop import _initialize_model

    model = _initialize_model(arch)
    state = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state)
    model.to(torch.device("cuda:0"))
    model.eval()

    # Run inference on this chunk
    from vinaAL.active_learning.loop import run_inference_scatter

    run_inference_scatter(model, mol_chunk, used_zinc_ids, config, iteration_dir, task_id)
    print(f"Task {task_id} complete.", flush=True)


if __name__ == "__main__":
    main()
