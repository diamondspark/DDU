#!/bin/bash
#SBATCH --job-name=vinaAL_acq_cmp
#SBATCH --array=0-6                # one job per (target, acq_fn, arch) combination
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=40000M
#SBATCH -o logs/vinaAL_%A_%a.out
#SBATCH -e logs/vinaAL_%A_%a.err

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
if [[ -n "${CONDA_EXE:-}" ]]; then
    CONDA_SH="$(dirname "$(dirname "$CONDA_EXE")")/etc/profile.d/conda.sh"
    if [[ -f "$CONDA_SH" ]]; then
        source "$CONDA_SH"
    fi
fi
if [[ -n "${VINAL_CONDA_ENV:-}" ]]; then
    conda activate "$VINAL_CONDA_ENV"
fi

# Locate the repository root (parent of this scripts/ directory)
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Install the package in editable mode if not already installed
pip install -q -e "${REPO_ROOT}"

# Secrets & paths — set these in your ~/.bashrc or cluster config
# export WANDB_API_KEY="your_key_here"
# export WANDB_MODE="online"           # set to 'disabled' for dry runs
# export QUICKVINA_PATH="/path/to/QuickVina2-GPU-2-1"
# export VINAL_DOCKING_DIR="/path/to/docking"
# export VINAL_DATA_DIR="/path/to/data"
# export VINAL_CONDA_ENV="your_env_name"

CONFIG="${VINAL_CONFIG:-${REPO_ROOT}/config/params.yml}"

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
python "${REPO_ROOT}/experiments/acq_fn_comparison.py" \
    "${CONFIG}" \
    "${SLURM_ARRAY_TASK_ID}"
