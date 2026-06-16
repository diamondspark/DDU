# DDU — Deep Docking with Uncertainty

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Active learning pipeline for GPU-accelerated molecular docking and virtual screening.**

DDU screens millions of molecules against any protein target using active learning to minimize the number of expensive docking simulations. It trains a surrogate neural network on a small docked seed set, uses uncertainty-guided acquisition to select the most informative molecules to dock next, and iterates — achieving high screening accuracy while docking only a fraction of the library.

```
                    ┌───────────────────────────────────────────────────────┐
                    │                  DDU Pipeline                        │
                    │                                                       │
  Molecule Pool     │  ┌─────────┐    ┌─────────┐    ┌──────────────────┐  │   Ranked
  (1M–1B SMILES)───▶│  │ Dock    │───▶│ Train   │───▶│ Score full pool  │  │──▶ Hits
                    │  │ seed set│    │ model   │    │ Select top-k     │  │   (CSV)
  Any PDB ID  ─────▶│  └─────────┘    └────┬────┘    │ (BALD / greedy)  │  │
  (auto-prep)       │       ▲               │         └───────┬──────────┘  │
                    │       │               │                 │             │
                    │       └───────────────┴─── Dock top-k ──┘             │
                    │              Repeat N iterations                      │
                    └───────────────────────────────────────────────────────┘
```

### Key Features

- **Any PDB target** — provide a PDB ID and DDU automatically downloads from RCSB, prepares the receptor PDBQT, and computes the binding box from the co-crystal ligand
- **5 model architectures** — MLP-3K, MLP-6K, MLP-Tx (fingerprint-based) and MoLFormer-AH, MoLFormer-DR (transformer-based, pretrained on 1.1B molecules)
- **8 acquisition functions** — greedy, random, entropy, least-confidence, margin, UCB, uncertainty, and BALD (Bayesian Active Learning by Disagreement)
- **GPU-accelerated docking** via [QuickVina2-GPU](https://github.com/DeltaGroupNJUPT/Vina-GPU-2.1)
- **Multi-GPU & HPC** — local multi-GPU parallelism and SLURM cluster support out of the box
- **Experiment tracking** with [Weights & Biases](https://wandb.ai/)
- **Validated configuration** via Pydantic schemas with environment variable fallbacks

---

## Table of Contents

- [Installation](#installation)
  - [Prerequisites](#prerequisites)
  - [Install DDU](#install-ddu)
  - [External Dependencies](#external-dependencies)
- [Quick Start](#quick-start)
- [Configuration Reference](#configuration-reference)
  - [global_params](#global_params)
  - [al_params](#al_params)
  - [compute_params](#compute_params)
  - [model_hps](#model_hps)
  - [threshold_params](#threshold_params)
- [Environment Variables](#environment-variables)
- [CLI Reference](#cli-reference)
- [How It Works](#how-it-works)
  - [Pipeline Overview](#pipeline-overview)
  - [Cutoff Strategy](#cutoff-strategy)
- [Model Architectures](#model-architectures)
  - [MLP Models](#mlp-models)
  - [MoLFormer Models](#molformer-models)
- [Acquisition Functions](#acquisition-functions)
- [Automatic Target Preparation](#automatic-target-preparation)
- [Compute Modes](#compute-modes)
  - [Local Mode](#local-mode)
  - [SLURM Mode](#slurm-mode)
- [Molecule Libraries](#molecule-libraries)
- [W&B Experiment Tracking](#wb-experiment-tracking)
- [Output Structure](#output-structure)
- [Running Experiments at Scale](#running-experiments-at-scale)
- [Troubleshooting](#troubleshooting)
- [Project Structure](#project-structure)
- [Testing](#testing)
- [Citation](#citation)
- [License](#license)

---

## Installation

### Prerequisites

- **Python** 3.9 or later
- **CUDA-capable GPU** (required for docking and transformer inference)
- **Conda** or **Mamba** (recommended for environment management)

### Install DDU

```bash
git clone https://github.com/diamondspark/DDU.git
cd DDU

# Create and activate environment
conda create -n ddu python=3.12 -y
conda activate ddu

# Install DDU and all dependencies
pip install -e .

# Verify installation
vinaAL-run --help
```

`pip install -e .` installs all dependencies declared in `pyproject.toml`: PyTorch, HuggingFace Transformers, RDKit, Meeko, BioPython, ProDy, scikit-learn, W&B, and more.

### External Dependencies

#### QuickVina2-GPU

DDU uses [QuickVina2-GPU](https://github.com/DeltaGroupNJUPT/Vina-GPU-2.1) for GPU-accelerated molecular docking. You must build or obtain the binary separately.

```bash
# After building QuickVina2-GPU, tell DDU where to find it:
export QUICKVINA_PATH="/path/to/QuickVina2-GPU-2-1"

# Or set it in config/params.yml under model_hps.vina_path
```

#### OpenCL Kernels

QuickVina2-GPU requires OpenCL kernel files (`Kernel1_Opt.bin`, `Kernel2_Opt.bin`). Point DDU to the directory containing them:

```bash
export VINAL_OPENCL_PATH="/path/to/QuickVina2-GPU-2.1/"

# Or set model_hps.opencl_binary_path in params.yml
```

#### mk_prepare_receptor.py

Used for automatic receptor PDBQT preparation. This script ships with [Meeko](https://github.com/forlilab/Meeko) and is auto-detected from your `PATH`. It is installed automatically when you `pip install -e .`.

---

## Quick Start

**1. Copy the example config:**

```bash
cp config/params.example.yml config/params.yml
```

**2. Set your data directory** (contains molecule library CSVs):

```bash
export VINAL_DATA_DIR="/path/to/your/data"
```

Or edit `global_params.data_dir` in `config/params.yml`.

**3. Choose a target** — edit `global_params.target` in `config/params.yml`:

```yaml
global_params:
  target: "6iiu"          # any PDB ID works
```

**4. Validate your setup:**

```bash
vinaAL-run config/params.yml --dry-run
```

**5. Run the experiment:**

```bash
vinaAL-run config/params.yml
```

<details>
<summary><strong>Minimal example with pre-computed scores (no QuickVina needed)</strong></summary>

If your molecule library CSV has a `{target}_dockscores` column, you can skip live docking entirely:

```yaml
# In config/params.yml
global_params:
  target: "6iiu"
  model_architecture: "mlp3K"    # fast MLP for prototyping

model_hps:
  use_precomputed_scores: true   # look up scores from CSV

al_params:
  initial_budget: 50
  al_budget: 100
  n_iterations: 5
```

```bash
vinaAL-run config/params.yml
```

This runs the full active learning loop using cached docking scores — useful for benchmarking acquisition functions without GPU docking overhead.

</details>

---

## Configuration Reference

DDU is configured via a single YAML file (default: `config/params.yml`). All fields have sensible defaults; only `target` and a data source are strictly required.

### `global_params`

| Field | Type | Default | Description |
|:------|:-----|:--------|:------------|
| `target` | str | `"6iiu"` | PDB ID of the protein target. Any valid PDB ID works — DDU auto-prepares the receptor. |
| `model_architecture` | enum | `"molformer_dr"` | Neural network architecture. Options: `mlp3K`, `mlp6K`, `mlpTx`, `molformer`, `molformer_ah`, `molformer_dr`. |
| `loss` | enum | `"focal"` | Loss function: `crossentropy` or `focal`. Focal loss is recommended for imbalanced active/inactive ratios. |
| `dock_pgm` | enum | `"vina"` | Docking program. Only `vina` is currently supported. |
| `expt_name` | str | `"vinaAL"` | Experiment label used in the output directory name. |
| `wandb_project` | str | `"vinaAL"` | Weights & Biases project name. |
| `project_path` | path | `"./runs"` | Root directory for all experiment output. |
| `data_dir` | str | `""` | Directory containing molecule library CSV/PKL files. Falls back to `VINAL_DATA_DIR` env var. |
| `molecule_library` | str | `""` | Explicit path to a molecule library file (CSV or PKL). Absolute, or relative to `data_dir`. Empty = auto-select based on target. |
| `code_path` | path | `"."` | Repository root directory. |
| `env_name` | str | `""` | Conda environment name for SLURM job scripts. |

### `al_params`

| Field | Type | Default | Description |
|:------|:-----|:--------|:------------|
| `acquisition_function` | enum | `"bald"` | How to rank unlabelled molecules. Options: `greedy`, `random`, `entropy`, `least_confidence`, `margin`, `ucb`, `unc`, `bald`. |
| `initial_budget` | int | `20000` | Number of molecules docked in iteration 0 (seed set size). |
| `al_budget` | int | `100` | Number of molecules acquired (docked) per AL iteration. |
| `n_iterations` | int | `30` | Total AL iterations including iteration 0. Total molecules docked ≈ `initial_budget + (n_iterations - 1) * al_budget`. |
| `drop_db` | bool | `false` | Remove low-uncertainty molecules from the unlabelled pool between iterations. Reduces pool size over time; useful for very large libraries. |
| `drop_db_recall` | bool | `true` | Strategy for Drop-DB filtering. |
| `model_retrain` | bool | `true` | Retrain the model after each AL iteration. |
| `test_rand_samples` | bool | `false` | Use random samples for the test split. |
| `final_docking` | bool | `true` | Run a post-AL final docking pass on top virtual hits. |
| `final_docking_top_k` | int | `20000` | Number of top candidates to dock in the final pass. |
| `final_docking_tolerance` | float | `0.1` | Fractional over-selection from virtual hits before final docking (e.g., 0.1 = select 10% more than `top_k` to account for docking failures). |
| `clear_prev_iterations` | bool | `false` | Delete intermediate iteration artifacts to save disk space. |
| `clear_iter_model_files` | bool | `false` | Remove model checkpoint files from cleared iterations. |
| `clear_iter_remove_vina_results` | bool | `false` | Remove docking output files from cleared iterations. |

### `compute_params`

| Field | Type | Default | Description |
|:------|:-----|:--------|:------------|
| `mode` | enum | `"local"` | Compute mode: `local` (subprocesses on one machine) or `slurm` (HPC cluster). |
| `num_gpus` | int | `1` | Number of GPUs for parallel docking and inference. |
| `slurm_partition` | str | `"gpu"` | SLURM partition name (ignored in local mode). |
| `slurm_time_docking` | str | `"48:00:00"` | Wall-clock time limit for docking jobs. |
| `slurm_time_inference` | str | `"24:00:00"` | Wall-clock time limit for inference jobs. |
| `slurm_mem_docking` | str | `"50000M"` | Memory per docking job. |
| `slurm_mem_inference` | str | `"20000M"` | Memory per inference job. |
| `slurm_exclude_nodes` | str | `""` | Comma-separated list of nodes to exclude (e.g., `"gn17,gn18"`). |

### `model_hps`

| Field | Type | Default | Description |
|:------|:-----|:--------|:------------|
| `n_epochs` | int | `40` | Training epochs per AL iteration (early stopping may halt sooner). |
| `lr` | float | `0.0001` | Learning rate. |
| `batch_size` | int | `512` | Mini-batch size for training. |
| `patience` | int | `3` | Early stopping patience — epochs without val-loss improvement before stopping. |
| `optimizer` | enum | `"adam"` | Optimiser: `adam` or `adamw`. |
| `target_cache_dir` | str | `""` | Cache directory for auto-prepared receptors (one sub-directory per PDB ID). Falls back to `VINAL_DOCKING_DIR`, then `~/.vinaAL_cache/targets`. |
| `autobox_padding` | float | `8.0` | Angstrom padding added on each side of the co-crystal ligand for the binding box. |
| `keep_waters` | bool | `false` | Retain crystallographic water molecules in the prepared receptor. |
| `ligand_resname` | str | `""` | HET residue name for box computation. Empty = auto-select the largest organic HET residue in the PDB. |
| `prepare_receptor_cmd` | str | `""` | Path to `mk_prepare_receptor.py`. Empty = auto-detect from PATH. |
| `vina_path` | str | `""` | Path to QuickVina2-GPU binary. Falls back to `QUICKVINA_PATH` env var. |
| `opencl_binary_path` | str | `""` | Path to OpenCL kernel directory. Falls back to `VINAL_OPENCL_PATH` env var. |
| `use_precomputed_scores` | bool | `true` | Use pre-computed docking scores from the molecule library CSV (if available). Set `false` to force live docking with QuickVina2-GPU. |

### `threshold_params`

| Field | Type | Default | Description |
|:------|:-----|:--------|:------------|
| `fixed_cutoff` | bool | `true` | `true` = use `given_cutoff` as the active/inactive boundary. `false` = derive cutoff dynamically. |
| `given_cutoff` | float | `null` | Docking score threshold in kcal/mol (lower = stronger binder = active). Set to `null` for dynamic mode. Typical values: `-7.0` (loose) to `-9.0` (strict). |

---

## Environment Variables

All environment variables have in-config equivalents. Use env vars for machine-specific paths so your `params.yml` stays portable.

| Variable | Purpose | Config equivalent |
|:---------|:--------|:------------------|
| `VINAL_DATA_DIR` | Molecule library directory | `global_params.data_dir` |
| `QUICKVINA_PATH` | Path to QuickVina2-GPU binary | `model_hps.vina_path` |
| `VINAL_OPENCL_PATH` | OpenCL kernel directory | `model_hps.opencl_binary_path` |
| `VINAL_DOCKING_DIR` | Receptor cache / docking directory | `model_hps.target_cache_dir` |
| `WANDB_API_KEY` | Weights & Biases authentication key | *(none — secrets stay in env)* |
| `WANDB_MODE` | W&B logging mode: `online`, `offline`, or `disabled` | `--wandb-mode` CLI flag |
| `VINAL_PYTHON_EXECUTABLE` | Python interpreter for SLURM workers | *(defaults to `sys.executable`)* |

```bash
# Example: set all paths in your shell profile
export VINAL_DATA_DIR="/data/molecules"
export QUICKVINA_PATH="/opt/QuickVina2-GPU-2-1"
export VINAL_OPENCL_PATH="/opt/QuickVina2-GPU-2.1/"
export VINAL_DOCKING_DIR="/data/docking_cache"
export WANDB_API_KEY="your_key_here"
```

---

## CLI Reference

```
vinaAL-run <config.yml> [OPTIONS]
```

| Argument | Description |
|:---------|:------------|
| `config` | **(required)** Path to the YAML configuration file. |
| `--dry-run` | Load and validate config, print experiment summary, then exit without running. |
| `--output-dir DIR` | Override the output directory (default: `{project_path}/{run_name}`). |
| `--wandb-mode MODE` | Override W&B mode: `online`, `offline`, or `disabled`. |

**Examples:**

```bash
# Standard run
vinaAL-run config/params.yml

# Validate config without running
vinaAL-run config/params.yml --dry-run

# Run without W&B logging
vinaAL-run config/params.yml --wandb-mode disabled

# Custom output directory
vinaAL-run config/params.yml --output-dir ./my_experiment
```

---

## How It Works

### Pipeline Overview

DDU runs a complete active learning experiment in four phases:

**Phase 1 — Load molecule library.** Reads a CSV or PKL file containing SMILES strings (and optionally pre-computed docking scores). Bundled libraries cover ZINC15 (1M molecules, 12 targets), Enamine (2M molecules, 5 targets), and custom datasets.

**Phase 2 — Initialize model.** Instantiates the chosen neural network architecture and moves it to GPU. For MoLFormer variants, the pretrained IBM MoLFormer-XL backbone is downloaded from HuggingFace on first use.

**Phase 3 — Iteration 0 (seed set).** Randomly samples `initial_budget` molecules from the library, obtains their docking scores (via QuickVina2-GPU or pre-computed lookup), binarizes scores into active/inactive labels using the configured cutoff, and trains the model on this seed set.

**Phase 4 — Active learning loop (iterations 1 to N).**

Each iteration:
1. **Inference** — the trained model scores every unlabelled molecule in the pool (optionally with MC-Dropout for uncertainty estimation).
2. **Acquisition** — the configured acquisition function ranks molecules; the top `al_budget` are selected.
3. **Docking** — selected molecules are docked (or looked up) to obtain ground-truth scores.
4. **Binarization** — new scores are converted to active/inactive labels.
5. **Retraining** — the model is retrained on the augmented training set with early stopping.
6. **Logging** — metrics (F1, AUC, enrichment@1%) are logged to W&B.

After the loop, an optional **final docking** pass docks the top virtual hits and produces a ranked CSV of candidates.

### Cutoff Strategy

DDU uses a docking score cutoff to binarize continuous kcal/mol scores into active (1) or inactive (0) labels.

- **Fixed cutoff** (`fixed_cutoff: true`): Uses the value in `given_cutoff` (e.g., `-6.5 kcal/mol`) unchanged across all iterations.
- **Dynamic cutoff** (`fixed_cutoff: false`): Computes the 1st percentile of observed docking scores. The cutoff can only **tighten** (become more negative) across iterations — it never relaxes.
- **Binarization rule**: `label = 1 if dock_score < cutoff else 0` (lower score = stronger binder = active).

---

## Model Architectures

### MLP Models

Morgan fingerprint-based multi-layer perceptrons. Input: 2048-dimensional binary fingerprints (ECFP4, radius=2).

| Architecture | Layers | Dropout | Key features | Use case |
|:-------------|:-------|:--------|:-------------|:---------|
| `mlp3K` | 2048 → 2000 → 1000 → 512 → 32 → 2 | 0.1 | Shallow, fast | Prototyping, smoke tests |
| `mlp6K` | 2048 → 6000 → 6000 → 4000 → 3000 → 1500 → 512 → 128 → 2 | 0.5 | BatchNorm, residual connection | Higher capacity |
| `mlpTx` | 2048 + 2x self-attention (8 heads) + highway network + MLP | 0.5 | Attention-augmented MLP | Structured fingerprint modeling |

All MLP models support MC-Dropout inference for uncertainty estimation.

### MoLFormer Models

Transformer-based models operating directly on SMILES strings. All use the **IBM MoLFormer-XL-both-10pct** pretrained backbone (768-dimensional hidden states, trained on 1.1 billion molecules).

| Architecture | Config name | Head design | Dropout | Description |
|:-------------|:------------|:-----------|:--------|:------------|
| MoLFormer (baseline) | `molformer` | Mean-pool → 768→64→2 | 0.1 | Simple linear head |
| **MoLFormer-AH** | `molformer_ah` | Attention-pool → Highway → 768→2304→768→2 + LayerNorm | 0.1 | Attention-weighted pooling with highway network |
| **MoLFormer-DR** | `molformer_dr` | Attention-pool → DenseNet → Multi-head self-attention → 2x residual blocks → 2 | 0.5 | DenseNet connections + self-attention + residual blocks. Best accuracy. |

All MoLFormer variants:
- Freeze the base transformer by default (head-only fine-tuning)
- Support MC-Dropout for uncertainty estimation (`bald`, `unc`, `ucb`)
- Use cosine-annealing LR scheduling during training

---

## Acquisition Functions

The acquisition function determines which molecules to dock next. Higher scores indicate more informative candidates.

| Function | Config name | Formula | MC-Dropout required |
|:---------|:------------|:--------|:-------------------|
| Greedy | `greedy` | P(active) — probability of positive class | No |
| Random | `random` | Uniform noise in [0, 1) | No |
| Entropy | `entropy` | -sum(p * log(p)) — Shannon entropy | No |
| Least Confidence | `least_confidence` | 1 - max(p) | No |
| Margin | `margin` | p_2 - p_1 — gap between top-2 class probabilities | No |
| Upper Confidence Bound | `ucb` | mean + 2 * std — optimistic under uncertainty | Yes |
| Uncertainty | `unc` | std of P(active) across MC-Dropout passes | Yes |
| **BALD** | `bald` | Mutual information (Bayesian Active Learning by Disagreement) | Yes |

**BALD** is the recommended default. It maximizes the mutual information between the model's predictions and its parameters, selecting molecules where the model's epistemic uncertainty is highest.

---

## Automatic Target Preparation

DDU can dock molecules against **any protein target in the PDB** — not just a predefined list.

When you specify a PDB ID that hasn't been prepared yet, DDU automatically:

1. **Downloads** the PDB file from RCSB
2. **Cleans** the structure to protein-only (strips ligands, ions, alternate conformations)
3. **Extracts** the co-crystal ligand to compute the binding box
4. **Prepares** the receptor PDBQT via `mk_prepare_receptor.py`
5. **Caches** everything for instant reuse on subsequent runs

**Cache layout:**
```
{target_cache_dir}/{pdb_id}/
    complex.pdb          # Raw RCSB download
    receptor.pdb         # Protein-only (cleaned)
    receptor.pdbqt       # Prepared for docking
    ligand_crystal.pdb   # Co-crystal ligand (reference)
    box.json             # Binding box coordinates
    prep.done            # Sentinel — marks preparation as complete
```

**17 legacy targets** (from the bundled ZINC15/Enamine datasets) have built-in binding box coordinates. If a `*.pdbqt` file already exists in the cache directory, DDU uses it directly without re-downloading.

<details>
<summary><strong>Configuration options for target preparation</strong></summary>

| Field | Default | Description |
|:------|:--------|:------------|
| `target_cache_dir` | `""` | Cache directory. Falls back to `VINAL_DOCKING_DIR`, then `~/.vinaAL_cache/targets`. |
| `autobox_padding` | `8.0` | Angstroms of padding on each side of the co-crystal ligand bounding box. |
| `keep_waters` | `false` | Retain crystallographic water molecules in the receptor. |
| `ligand_resname` | `""` | HET residue name for box computation. Empty = auto-select the largest organic HET residue. |
| `prepare_receptor_cmd` | `""` | Path to `mk_prepare_receptor.py`. Empty = auto-detect from PATH. |

</details>

---

## Compute Modes

### Local Mode

For workstations with 1-8 GPUs.

```yaml
compute_params:
  mode: "local"
  num_gpus: 4    # uses GPUs 0-3
```

- **Docking**: launches N QuickVina2-GPU subprocesses simultaneously, each assigned a GPU via `CUDA_VISIBLE_DEVICES`
- **Inference**: wraps the model in `nn.DataParallel` for multi-GPU forward passes
- With `num_gpus: 1`, everything runs sequentially on a single GPU

### SLURM Mode

For HPC clusters with many GPU nodes.

```yaml
compute_params:
  mode: "slurm"
  num_gpus: 40
  slurm_partition: "gpu-bigmem"
  slurm_time_docking: "48:00:00"
  slurm_time_inference: "24:00:00"
  slurm_mem_docking: "50000M"
  slurm_mem_inference: "20000M"
  slurm_exclude_nodes: ""
```

- **Docking**: submits N `sbatch` jobs (one per GPU), each running QuickVina2-GPU on its chunk of molecules. The main process polls `squeue` until all jobs complete.
- **Inference**: submits a SLURM array job (`--array=0-N`), with each task processing a 1/N slice of the molecule pool. Results are gathered via heapq merge.

---

## Molecule Libraries

### Bundled Datasets

DDU auto-selects the appropriate library based on the target:

| Dataset | Molecules | Targets | File |
|:--------|:----------|:--------|:-----|
| **ZINC15** | 1M | 12 (1err, 6iiu, 5mzj, 4yay, 4ag8, 2zv2, 1t7r, 5ek0, 5l2s, 6d6t, 4f8h, 1nyx) | `ZINC15_1M_smiles_12tgt_vina.csv` |
| **Enamine** | 2M | 5 (jak2, braf, parp1, fa7, 5ht1b) | `Enamine2M_moldf_w_dockscore_5tgt_morgan.pkl` |
| **mt1r** | 40M | 1 (mt1r) | `lsd_dock_mt1r/40M_mols_w_dockscores.csv` |
| **mpro** | 778M | 1 (mpro) | `lsd_dock_mpro/778M_mols_w_dockscores.pkl` |

### Custom Libraries

For targets not in the bundled list, provide your own molecule library.

**Option A — set `molecule_library` explicitly:**
```yaml
global_params:
  target: "7FEZ"
  molecule_library: "my_molecules.csv"    # relative to data_dir, or absolute path
```

**Option B — use the ZINC15 default:**

If no `molecule_library` is set and the target isn't bundled, DDU falls back to the ZINC15 1M library as a general-purpose screening pool.

**CSV format requirements:**
```csv
smiles,zinc_id
CC(=O)Oc1ccccc1C(=O)O,ZINC000000001
CN1C=NC2=C1C(=O)N(C)C(=O)N2C,ZINC000000002
```

- **Required column**: `smiles`
- **Optional columns**: `zinc_id`, `{target}_dockscores` (for pre-computed score lookup)

---

## W&B Experiment Tracking

DDU logs per-iteration metrics to Weights & Biases:

| Metric | Description |
|:-------|:------------|
| `Val_F1` | F1 score on the validation set |
| `Val_AUC` | AUC-ROC on the validation set |
| `Val_Precision` | Precision on the validation set |
| `Val_Recall` | Recall on the validation set |
| `AprioriTest_F1` | F1 on the held-out a priori test set |
| `AprioriTest_AUC` | AUC on the a priori test set |
| `Apriori_enrichment1` | Enrichment factor at 1% (EF@1%) |
| `DDcutoff` | Current docking score cutoff |
| `available_mols` | Pool size after Drop-DB filtering |

**Setup:**

```bash
export WANDB_API_KEY="your_key"
vinaAL-run config/params.yml                          # logs to W&B
vinaAL-run config/params.yml --wandb-mode disabled    # no logging
vinaAL-run config/params.yml --wandb-mode offline     # logs locally, sync later
```

**Run naming convention**: `{architecture}_{target}_{acq_function}_dropDB{bool}_fxcut{bool}`

---

## Output Structure

Each experiment produces a self-contained output directory:

```
runs/{run_name}/
├── config.pkl                          # Serialized experiment configuration
├── iteration_0/
│   ├── docking_model_{arch}.pt         # Trained model state dict
│   ├── train_data_class.pkl            # IterationData (train/val/test splits)
│   └── vina_results/                   # QuickVina2-GPU output files
├── iteration_1/
│   ├── docking_model_{arch}.pt
│   ├── train_data_class.pkl
│   ├── vina_results/
│   ├── allmols_virthits_*.pkl           # Virtual hits per GPU chunk
│   ├── split_mol_df_*.pkl              # Pool splits for parallel inference
│   └── used_zinc_ids.pkl               # Molecules already docked
├── iteration_2/
│   └── ...
├── ...
└── final_docking/
    └── final_dock_res.csv              # Top-k ranked candidates (mol_id, smiles, dock_score)
```

The **final output** is `final_docking/final_dock_res.csv` — a ranked list of the best candidate molecules sorted by docking score (ascending; lower = stronger binder).

---

## Running Experiments at Scale

DDU includes a factorial experiment runner for comparing acquisition functions, architectures, and targets.

```bash
# Run one combination from the grid (index 0-based)
python experiments/acq_fn_comparison.py config/params.yml 0

# Submit as a SLURM array job
sbatch --array=0-6 experiments/run_comparison.sh
```

The default grid sweeps over 7 ZINC15 targets with `bald` acquisition and `molformer_dr`. Edit the `TARGETS_LIST`, `ACQ_FN_LIST`, and `ARCH_LIST` in `experiments/acq_fn_comparison.py` to customize.

---

## Troubleshooting

<details>
<summary><strong>ValueError: Data directory not set</strong></summary>

Either set `data_dir` in `config/params.yml` or export the environment variable:

```bash
export VINAL_DATA_DIR="/path/to/your/data"
```

</details>

<details>
<summary><strong>QuickVina2-GPU binary not found</strong></summary>

Set the path to the binary:

```bash
export QUICKVINA_PATH="/path/to/QuickVina2-GPU-2-1"
```

Or set `model_hps.vina_path` in your config. Make sure the binary is executable (`chmod +x`).

</details>

<details>
<summary><strong>mk_prepare_receptor.py fails with "No module named 'prody'"</strong></summary>

Install ProDy:

```bash
pip install prody
```

This is included in `pyproject.toml` dependencies, so `pip install -e .` should install it automatically.

</details>

<details>
<summary><strong>Receptor preparation fails with "Residues with alternate location"</strong></summary>

DDU automatically handles alternate conformations by keeping only the primary conformer (altloc A) and passing `--allow_bad_res --default_altloc A` to `mk_prepare_receptor.py`. If you still encounter issues with a specific PDB file, try:

1. Pre-prepare the receptor manually and place it in `{target_cache_dir}/{pdb_id}/receptor.pdbqt`
2. Create a `box.json` in the same directory with the binding box coordinates
3. Touch `prep.done` to mark it as cached

</details>

<details>
<summary><strong>"No organic ligand found in structure"</strong></summary>

The PDB structure doesn't contain a co-crystal ligand, so DDU can't auto-compute the binding box. Solutions:

1. Use a different PDB entry for the same target that has a bound ligand
2. Set `ligand_resname` in config to specify a specific HET residue
3. Manually create `box.json` in the target cache directory with your binding site coordinates

</details>

<details>
<summary><strong>Memory issues with large libraries (40M+ molecules)</strong></summary>

- Enable `clear_prev_iterations: true` to delete intermediate results
- Use `drop_db: true` to shrink the unlabelled pool over iterations
- Use SLURM mode with many GPUs to parallelize inference

</details>

---

## Project Structure

```
DDU/
├── vinaAL/                          # Core Python package
│   ├── cli.py                       # Command-line interface (vinaAL-run)
│   ├── pipeline.py                  # Experiment orchestrator (run_experiment)
│   ├── metrics.py                   # F1, AUC, enrichment@1%
│   ├── active_learning/
│   │   ├── loop.py                  # AL iteration logic
│   │   ├── acquisition.py           # 8 acquisition functions
│   │   └── cutoff.py                # Dynamic/fixed docking score cutoff
│   ├── models/
│   │   ├── mlp.py                   # MLP-3K, MLP-6K, MLP-Tx
│   │   └── molformer.py             # MoLFormer, MoLFormer-AH, MoLFormer-DR
│   ├── training/
│   │   ├── trainer.py               # Train loops (MLP + MoLFormer)
│   │   ├── predictor.py             # Inference with MC-Dropout
│   │   └── losses.py                # Focal loss
│   ├── docking/
│   │   ├── base.py                  # Abstract DockingBackend
│   │   ├── vina.py                  # Single-GPU QuickVina2-GPU backend
│   │   ├── parallel.py              # Multi-GPU / SLURM docking backend
│   │   └── target_prep.py           # Automatic PDB preparation + caching
│   ├── data/
│   │   ├── featurizer.py            # Morgan fingerprint generation
│   │   └── dataset.py               # MoLFormer PyTorch Dataset
│   ├── config/
│   │   └── schema.py                # Pydantic configuration schemas
│   └── inference/
│       └── slurm_worker.py          # SLURM array task worker
├── config/
│   ├── params.yml                   # Main configuration (edit this)
│   ├── params.example.yml           # Portable baseline config
│   └── params.smoke.yml             # Quick smoke-test config
├── experiments/
│   └── acq_fn_comparison.py         # Factorial grid experiment runner
├── tests/
│   ├── unit/                        # Unit tests
│   └── integration/                 # Integration tests
├── pyproject.toml                   # Package metadata + dependencies
├── LICENSE                          # MIT License
└── README.md                        # This file
```

---

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run unit tests only with coverage
pytest tests/unit/ -v --cov=vinaAL

# Run a specific test file
pytest tests/unit/test_acquisition.py -v
```

---

## Citation

If you use DDU in your research, please cite:

```bibtex
@article{pandey2026deep,
  title={Deep docking, part 2: an amplified DDU platform for ultra-large virtual screening},
  author={Pandey, Mohit and Sajed, Tanvir and Semenov, Ivan and Zhang, Renfei and Ban, Fuqiang and Manskaia, Ekaterina and Ester, Martin and Cherkasov, Artem},
  journal={Chemical Science},
  year={2026},
  publisher={Royal Society of Chemistry}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
