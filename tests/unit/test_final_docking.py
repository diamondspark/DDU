from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd

import vinaAL.active_learning.loop as loop_mod
from vinaAL.active_learning.loop import IterationData, SplitData
from vinaAL.config.schema import (
    ALParams,
    ComputeParams,
    ExperimentConfig,
    GlobalParams,
    ModelHPs,
    ThresholdParams,
)


def _mk_config(tmp_path: Path) -> ExperimentConfig:
    return ExperimentConfig(
        global_params=GlobalParams(
            target="6iiu",
            model_architecture="mlp3K",
            loss="crossentropy",
            dock_pgm="vina",
            code_path=str(tmp_path),
            project_path=str(tmp_path),
            data_dir=str(tmp_path),
            expt_name="test_final",
            env_name="",
        ),
        al_params=ALParams(
            acquisition_function="greedy",
            initial_budget=10,
            al_budget=5,
            n_iterations=2,
            final_docking=True,
            final_docking_top_k=3,
            final_docking_tolerance=0.0,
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


def test_run_final_docking_writes_csv(tmp_path: Path, monkeypatch):
    config = _mk_config(tmp_path)
    base_path = tmp_path / "run"
    iteration_dir = base_path / "iteration_1"
    iteration_dir.mkdir(parents=True, exist_ok=True)

    virtual_hits = [
        ("V1", "CCN", 0.95),
        ("V2", "CCC", 0.90),
        ("V3", "COC", 0.85),
    ]
    with open(iteration_dir / "allmols_virthits_0.pkl", "wb") as fh:
        pickle.dump(([], virtual_hits), fh)

    train_data = {
        1: IterationData(
            train=SplitData(
                mol_ids=["A1", "A2"],
                smiles=["CCO", "CCCl"],
                dock_scores=[-8.0, -6.0],
                dock_labels=[1, 0],
                cutoff=-7.0,
            )
        )
    }

    monkeypatch.setattr(loop_mod, "_get_scores", lambda smiles, *_args, **_kwargs: [-9.1 for _ in smiles])

    out_csv = loop_mod.run_final_docking(
        train_data=train_data,
        config=config,
        docking_backend=object(),
        scores_gt=None,
        base_path=str(base_path),
    )

    assert out_csv is not None
    out_path = Path(out_csv)
    assert out_path.exists()
    assert out_path.parent.name == "final_docking"

    df = pd.read_csv(out_path)
    assert list(df.columns) == ["mol_id", "smiles", "dock_score"]
    assert len(df) <= config.al_params.final_docking_top_k
    assert "A1" in set(df["mol_id"].tolist())


def test_run_final_docking_respects_disable_flag(tmp_path: Path):
    config = _mk_config(tmp_path)
    config.al_params.final_docking = False

    out = loop_mod.run_final_docking(
        train_data={},
        config=config,
        docking_backend=object(),
        scores_gt=None,
        base_path=str(tmp_path / "run"),
    )

    assert out is None
