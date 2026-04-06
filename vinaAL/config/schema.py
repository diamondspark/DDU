"""
Pydantic-based configuration schema for vinaAL experiments.

Replaces the original EasyDict + YAML approach with validated, typed configs.
Load from YAML via ``load_config(path)``.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Literal, Optional, Union

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Sub-schemas
# ---------------------------------------------------------------------------

class GlobalParams(BaseModel):
    model_architecture: Literal[
        "mlp3K", "mlp6K", "mlpTx", "molformer", "molformer_ah", "molformer_dr"
    ] = "molformer_dr"
    target: str = "6iiu"
    dock_pgm: Literal["vina", "glide"] = "vina"
    loss: Literal["crossentropy", "focal"] = "focal"
    code_path: Path
    project_path: Path
    data_dir: str = Field(
        "",
        description="Directory containing molecule library CSV/PKL files. "
                    "Empty = use VINAL_DATA_DIR environment variable.",
    )
    molecule_library: str = Field(
        "",
        description="Path to a molecule library CSV or PKL file. "
                    "Absolute, or relative to data_dir. "
                    "Empty = auto-select bundled library based on target. "
                    "Required for custom PDB IDs not in the bundled target list.",
    )
    expt_name: str = "vinaAL"
    project_name: str = ""          # filled in at runtime by the experiment runner
    wandb_project: str = Field(
        "vinaAL",
        description="W&B project name. Runs are grouped under this project.",
    )
    env_name: str = ""

    @field_validator("code_path", "project_path", mode="before")
    @classmethod
    def expand_path(cls, v: str) -> Path:
        return Path(os.path.expandvars(str(v))).expanduser()


class ALParams(BaseModel):
    acquisition_function: Literal[
        "greedy", "random", "entropy", "least_confidence",
        "margin", "ucb", "unc", "bald"
    ] = "bald"
    initial_budget: int = Field(20_000, gt=0)
    al_budget: int = Field(100, gt=0, description="Molecules acquired per iteration (top-k)")
    n_iterations: int = Field(30, gt=0)
    drop_db: bool = False
    drop_db_recall: bool = True
    model_retrain: bool = True
    test_rand_samples: bool = False
    final_docking: bool = True
    final_docking_top_k: int = Field(20_000, gt=0)
    final_docking_tolerance: float = Field(
        0.1,
        ge=0.0,
        description="Fractional over-selection from virtual hits before final docking.",
    )
    clear_prev_iterations: bool = False
    clear_iter_model_files: bool = False
    clear_iter_remove_vina_results: bool = False


class ComputeParams(BaseModel):
    """Compute environment settings — local workstation or SLURM cluster."""
    mode: Literal["local", "slurm"] = "local"
    num_gpus: int = Field(1, ge=1, description="GPUs for parallel docking and inference.")
    # SLURM-only (ignored in local mode)
    slurm_partition: str = "gpu"
    slurm_time_docking: str = "48:00:00"
    slurm_time_inference: str = "24:00:00"
    slurm_mem_docking: str = "50000M"
    slurm_mem_inference: str = "20000M"
    slurm_exclude_nodes: str = Field("", description="Comma-separated nodes to exclude, e.g. 'gn17,gn18'.")


class ModelHPs(BaseModel):
    n_epochs: int = Field(40, gt=0)
    lr: float = Field(1e-4, gt=0)
    batch_size: int = Field(512, gt=0)
    patience: int = Field(3, gt=0, description="Early stopping patience")
    optimizer: Literal["adam", "adamw"] = "adam"
    target_cache_dir: str = Field(
        "",
        description="Cache directory for auto-prepared receptors "
                    "(one sub-directory per PDB ID). Empty = use VINAL_DOCKING_DIR env var, "
                    "then ~/.vinaAL_cache/targets. Created automatically if absent.",
    )
    autobox_padding: float = Field(
        8.0,
        gt=0.0,
        description="Å padding added on each side of co-crystal ligand bounding box.",
    )
    keep_waters: bool = Field(
        False,
        description="Retain crystallographic water molecules in prepared receptor.",
    )
    ligand_resname: str = Field(
        "",
        description="HET residue name for binding box computation. "
                    "Empty = auto-select the largest organic HET residue.",
    )
    prepare_receptor_cmd: str = Field(
        "",
        description="Path to mk_prepare_receptor.py. Empty = auto-detect from PATH.",
    )
    vina_path: str = Field(
        "",
        description="Path to QuickVina2-GPU binary. Empty = use QUICKVINA_PATH env var.",
    )
    opencl_binary_path: str = Field(
        "",
        description="Path to the directory containing QuickVina2-GPU OpenCL kernel files "
                    "(Kernel1_Opt.bin, Kernel2_Opt.bin). Empty = use VINAL_OPENCL_PATH env var.",
    )
    use_precomputed_scores: bool = Field(
        True,
        description=(
            "If true, use pre-computed docking scores from the molecule library CSV "
            "(fast, no QuickVina needed). If false, dock molecules with QuickVina2-GPU "
            "live (requires the binary and receptor PDBQT files). Only applies if the "
            "molecule library has a '{target}_dockscores' column."
        )
    )

    @field_validator(
        "target_cache_dir", "vina_path", "opencl_binary_path",
        "ligand_resname", "prepare_receptor_cmd",
        mode="before",
    )
    @classmethod
    def expand_optional_paths(cls, v: str) -> str:
        if v is None:
            return ""
        return os.path.expandvars(str(v)).strip()


class ThresholdParams(BaseModel):
    fixed_cutoff: bool = True
    given_cutoff: Optional[float] = None

    @model_validator(mode="after")
    def validate_cutoff_consistency(self) -> "ThresholdParams":
        if self.given_cutoff is not None:
            self.fixed_cutoff = True
        return self


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------

class ExperimentConfig(BaseModel):
    global_params: GlobalParams
    al_params: ALParams
    model_hps: ModelHPs
    threshold_params: ThresholdParams
    compute_params: ComputeParams = Field(default_factory=ComputeParams)

    def wandb_run_name(self) -> str:
        gp = self.global_params
        al = self.al_params
        tp = self.threshold_params
        return (
            f"{gp.model_architecture}_{gp.target}_{al.acquisition_function}"
            f"_dropDB{al.drop_db}_fxcut{tp.fixed_cutoff}"
        )

    def resolve_data_dir(self) -> Path:
        data_dir = str(self.global_params.data_dir or "").strip()
        if data_dir:
            return Path(data_dir).expanduser()
        env_data_dir = os.environ.get("VINAL_DATA_DIR", "").strip()
        if env_data_dir:
            return Path(env_data_dir).expanduser()
        raise ValueError(
            "Data directory is not configured. Set global_params.data_dir or VINAL_DATA_DIR."
        )

    def resolve_vina_path(self) -> Path:
        vina_path = str(self.model_hps.vina_path or "").strip()
        if vina_path:
            return Path(vina_path).expanduser()
        env_vina = os.environ.get("QUICKVINA_PATH", "").strip()
        if env_vina:
            return Path(env_vina).expanduser()
        raise ValueError(
            "QuickVina path is not configured. Set model_hps.vina_path or QUICKVINA_PATH."
        )

    def resolve_opencl_dir(self) -> Path:
        opencl_dir = str(self.model_hps.opencl_binary_path or "").strip()
        if opencl_dir:
            return Path(opencl_dir).expanduser()
        env_opencl = os.environ.get("VINAL_OPENCL_PATH", "").strip()
        if env_opencl:
            return Path(env_opencl).expanduser()
        raise ValueError(
            "OpenCL kernel path is not configured. Set model_hps.opencl_binary_path or VINAL_OPENCL_PATH."
        )

    def resolve_target_cache_dir(self) -> str:
        """Return the target cache directory: target_cache_dir → VINAL_DOCKING_DIR → default."""
        c = str(self.model_hps.target_cache_dir or "").strip()
        if c:
            return c
        env = os.environ.get("VINAL_DOCKING_DIR", "").strip()
        if env:
            return env
        return str(Path.home() / ".vinaAL_cache" / "targets")

    def portability_warnings(self) -> list[str]:
        warnings: list[str] = []
        path_fields = {
            "global_params.code_path": str(self.global_params.code_path),
            "global_params.project_path": str(self.global_params.project_path),
            "global_params.data_dir": str(self.global_params.data_dir),
            "model_hps.target_cache_dir": str(self.model_hps.target_cache_dir),
            "model_hps.vina_path": str(self.model_hps.vina_path),
            "model_hps.opencl_binary_path": str(self.model_hps.opencl_binary_path),
        }
        for key, value in path_fields.items():
            if value.startswith("/groups/"):
                warnings.append(
                    f"{key} uses cluster-specific '/groups/' path: {value}. "
                    "Prefer env vars or site-local config overrides."
                )
        if self.compute_params.mode == "slurm" and self.compute_params.slurm_partition == "gpu-bigmem":
            warnings.append(
                "compute_params.slurm_partition='gpu-bigmem' is cluster-specific; "
                "consider a site profile or override per deployment."
            )
        return warnings

    def validate_runtime(self) -> None:
        gp = self.global_params
        cp = self.compute_params

        if not gp.code_path.exists():
            raise ValueError(f"Configured code_path does not exist: {gp.code_path}")

        project_path = Path(gp.project_path)
        if project_path.exists() and not project_path.is_dir():
            raise ValueError(f"project_path is not a directory: {project_path}")

        data_dir = self.resolve_data_dir()
        if not data_dir.exists():
            raise ValueError(f"Resolved data directory does not exist: {data_dir}")

        if cp.mode == "slurm":
            if shutil.which("sbatch") is None:
                raise ValueError("SLURM mode requires 'sbatch' to be available in PATH.")
            if shutil.which("squeue") is None:
                raise ValueError("SLURM mode requires 'squeue' to be available in PATH.")

        if not self.model_hps.use_precomputed_scores:
            vina_path = self.resolve_vina_path()
            if not vina_path.exists():
                raise ValueError(f"Resolved QuickVina binary does not exist: {vina_path}")
            if not os.access(vina_path, os.X_OK):
                raise ValueError(f"Resolved QuickVina binary is not executable: {vina_path}")

            opencl_dir = self.resolve_opencl_dir()
            if not opencl_dir.exists():
                raise ValueError(f"Resolved OpenCL path does not exist: {opencl_dir}")

            target_cache_dir = Path(self.resolve_target_cache_dir())
            if target_cache_dir.exists() and not target_cache_dir.is_dir():
                raise ValueError(f"target_cache_dir is not a directory: {target_cache_dir}")


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load_config(path: str | Path) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        Validated ExperimentConfig instance.

    Raises:
        FileNotFoundError: If the file does not exist.
        pydantic.ValidationError: If the YAML contents fail validation.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open() as fh:
        raw = yaml.safe_load(fh)
    return ExperimentConfig.model_validate(raw)
