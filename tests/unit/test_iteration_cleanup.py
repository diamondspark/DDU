from __future__ import annotations

from pathlib import Path

from vinaAL.active_learning.loop import clear_iter


def test_clear_iter_removes_intermediate_files(tmp_path: Path):
    iter_dir = tmp_path / "iteration_2"
    iter_dir.mkdir(parents=True, exist_ok=True)

    files = [
        iter_dir / "used_zinc_ids_0.pkl",
        iter_dir / "split_mol_df_0.pkl",
        iter_dir / "allmols_virthits_0.pkl",
        iter_dir / "inference_1_0.out",
        iter_dir / "train_data_class.pkl",
        iter_dir / "parallel_inf.sh",
        iter_dir / "docking_model_mlp3K.pt",
    ]
    for fpath in files:
        fpath.write_text("x")

    vina_results = iter_dir / "vina_results"
    vina_results.mkdir(parents=True, exist_ok=True)
    (vina_results / "dummy.txt").write_text("x")

    removed = clear_iter(str(iter_dir), model_clean=False, remove_vina_results=False)

    assert removed >= 6
    assert not (iter_dir / "used_zinc_ids_0.pkl").exists()
    assert not (iter_dir / "split_mol_df_0.pkl").exists()
    assert not (iter_dir / "allmols_virthits_0.pkl").exists()
    assert not (iter_dir / "inference_1_0.out").exists()
    assert not (iter_dir / "train_data_class.pkl").exists()
    assert not (iter_dir / "parallel_inf.sh").exists()

    assert (iter_dir / "docking_model_mlp3K.pt").exists()
    assert vina_results.exists()


def test_clear_iter_optional_model_and_vina_cleanup(tmp_path: Path):
    iter_dir = tmp_path / "iteration_3"
    iter_dir.mkdir(parents=True, exist_ok=True)

    (iter_dir / "docking_model_mlp3K.pt").write_text("x")
    vina_results = iter_dir / "vina_results"
    vina_results.mkdir(parents=True, exist_ok=True)

    removed = clear_iter(str(iter_dir), model_clean=True, remove_vina_results=True)

    assert removed >= 2
    assert not (iter_dir / "docking_model_mlp3K.pt").exists()
    assert not vina_results.exists()
