from __future__ import annotations

from pathlib import Path

import pytest

from vinaAL.config.schema import (
    ALParams,
    ComputeParams,
    ExperimentConfig,
    GlobalParams,
    ModelHPs,
    ThresholdParams,
)


def _mk_cfg(tmp_path: Path) -> ExperimentConfig:
    return ExperimentConfig(
        global_params=GlobalParams(
            target="6iiu",
            model_architecture="mlp3K",
            loss="crossentropy",
            dock_pgm="vina",
            code_path=str(tmp_path),
            project_path=str(tmp_path / "runs"),
            data_dir="",
            expt_name="test",
        ),
        al_params=ALParams(
            acquisition_function="greedy",
            initial_budget=10,
            al_budget=5,
            n_iterations=2,
        ),
        compute_params=ComputeParams(mode="local", num_gpus=1),
        model_hps=ModelHPs(
            n_epochs=1,
            batch_size=8,
            lr=1e-3,
            patience=1,
            use_precomputed_scores=True,
        ),
        threshold_params=ThresholdParams(fixed_cutoff=True, given_cutoff=-7.0),
    )


def test_portability_warnings_detect_groups_paths(tmp_path: Path):
    cfg = _mk_cfg(tmp_path)
    cfg.global_params.project_path = Path("/groups/acme/projects")
    warnings = cfg.portability_warnings()
    assert any("/groups/" in w for w in warnings)


def test_validate_runtime_requires_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = _mk_cfg(tmp_path)
    monkeypatch.delenv("VINAL_DATA_DIR", raising=False)

    with pytest.raises(ValueError, match="Data directory is not configured"):
        cfg.validate_runtime()


def test_validate_runtime_slurm_requires_scheduler_binaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = _mk_cfg(tmp_path)
    cfg.compute_params.mode = "slurm"

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    cfg.global_params.data_dir = str(data_dir)

    monkeypatch.setattr("vinaAL.config.schema.shutil.which", lambda _: None)

    with pytest.raises(ValueError, match="requires 'sbatch'"):
        cfg.validate_runtime()
