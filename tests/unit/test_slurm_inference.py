from __future__ import annotations

import os
import pickle
from pathlib import Path

import pandas as pd
import pytest

import vinaAL.active_learning.loop as loop_mod
from vinaAL.config.schema import (
    ALParams,
    ComputeParams,
    ExperimentConfig,
    GlobalParams,
    ModelHPs,
    ThresholdParams,
)


def _mk_config(tmp_path: Path, num_gpus: int = 2) -> ExperimentConfig:
    return ExperimentConfig(
        global_params=GlobalParams(
            target="6iiu",
            model_architecture="mlp3K",
            loss="crossentropy",
            dock_pgm="vina",
            code_path=str(tmp_path),
            project_path=str(tmp_path),
            expt_name="test_slurm",
            env_name="dds",
        ),
        al_params=ALParams(
            acquisition_function="greedy",
            initial_budget=10,
            al_budget=5,
            n_iterations=2,
        ),
        compute_params=ComputeParams(
            mode="slurm",
            num_gpus=num_gpus,
            slurm_partition="gpu",
            slurm_time_inference="00:10:00",
            slurm_mem_inference="1000M",
            slurm_mem_docking="1000M",
            slurm_time_docking="00:10:00",
            slurm_exclude_nodes="",
        ),
        model_hps=ModelHPs(
            num_gpus=num_gpus,
            n_epochs=1,
            batch_size=8,
            lr=1e-3,
            patience=1,
        ),
        threshold_params=ThresholdParams(fixed_cutoff=True, given_cutoff=-7.0),
    )


def test_parse_sbatch_job_id():
    assert loop_mod._parse_sbatch_job_id("Submitted batch job 12345") == "12345"
    with pytest.raises(RuntimeError):
        loop_mod._parse_sbatch_job_id("unexpected output")


def test_split_pool_for_tasks_keeps_all_rows():
    df = pd.DataFrame({"zinc_id": [f"Z{i}" for i in range(11)], "smiles": ["CCO"] * 11})
    chunks = loop_mod._split_pool_for_tasks(df, 4)
    assert len(chunks) == 4
    assert sum(len(c) for c in chunks) == len(df)
    seen = pd.concat(chunks, ignore_index=True)
    assert sorted(seen["zinc_id"].tolist()) == sorted(df["zinc_id"].tolist())


def test_slurm_inference_raises_if_outputs_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config = _mk_config(tmp_path, num_gpus=2)
    base_path = tmp_path / "run"
    iteration_dir = base_path / "iteration_1"
    iteration_dir.mkdir(parents=True, exist_ok=True)

    with open(base_path / "config.pkl", "wb") as fh:
        pickle.dump(config, fh)

    available_df = pd.DataFrame(
        {
            "zinc_id": [f"Z{i}" for i in range(10)],
            "smiles": ["CCO"] * 10,
        }
    )

    calls = {"sbatch": 0, "squeue": 0}

    def fake_check_output(cmd, text=False):
        if cmd[0] == "sbatch":
            calls["sbatch"] += 1
            return "Submitted batch job 99999\n" if text else b"Submitted batch job 99999\n"
        if cmd[0] == "squeue":
            calls["squeue"] += 1
            return "" if text else b""
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(loop_mod.subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(loop_mod.time, "sleep", lambda *_: None)

    with pytest.raises(RuntimeError, match="did not produce expected outputs"):
        loop_mod._run_pool_inference_slurm(
            available_df=available_df,
            used_zinc_ids=set(),
            config=config,
            top_k=3,
            iteration_dir=str(iteration_dir),
            base_path=str(base_path),
        )

    assert calls["sbatch"] == 1
    assert calls["squeue"] > 0
    script_path = iteration_dir / "parallel_inf.sh"
    assert os.path.exists(script_path)
    script_text = script_path.read_text()
    assert "export PYTHONPATH=" in script_text


def test_slurm_script_prefers_active_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config = _mk_config(tmp_path, num_gpus=1)
    config.global_params.env_name = "dds"

    base_path = tmp_path / "run"
    iteration_dir = base_path / "iteration_1"
    iteration_dir.mkdir(parents=True, exist_ok=True)
    with open(base_path / "config.pkl", "wb") as fh:
        pickle.dump(config, fh)

    available_df = pd.DataFrame({"zinc_id": ["Z0"], "smiles": ["CCO"]})
    monkeypatch.setenv("VINAL_PYTHON_EXECUTABLE", "/opt/venv/bin/python")

    def fake_check_output(cmd, text=False):
        if cmd[0] == "sbatch":
            return "Submitted batch job 12345\n" if text else b"Submitted batch job 12345\n"
        if cmd[0] == "squeue":
            return "" if text else b""
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(loop_mod.subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(loop_mod.time, "sleep", lambda *_: None)

    with pytest.raises(RuntimeError):
        loop_mod._run_pool_inference_slurm(
            available_df=available_df,
            used_zinc_ids=set(),
            config=config,
            top_k=1,
            iteration_dir=str(iteration_dir),
            base_path=str(base_path),
        )

    script_text = (iteration_dir / "parallel_inf.sh").read_text()
    assert "/opt/venv/bin/python" in script_text
    assert "conda activate" not in script_text
