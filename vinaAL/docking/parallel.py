"""
Multi-GPU docking backend — local subprocess mode and SLURM batch mode.

``ParallelVinaDockingBackend`` wraps QuickVina2-GPU for parallel execution:

* **local** mode  — Splits molecules into N chunks and launches N
  ``QuickVina2-GPU`` subprocesses simultaneously, one per GPU, using
  ``CUDA_VISIBLE_DEVICES``.  All PDBQT preparation happens in the main
  process; only the binary invocation is parallelised.

* **slurm** mode  — Same split/prepare steps, but submits N ``sbatch`` jobs
  (one per GPU) and polls ``squeue`` until they finish.  The main process
  then parses all output directories.

In both cases the return value is a list of scores in the same order as the
input ``smiles_list``.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import time
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm

from vinaAL.docking.base import DockingBackend
from vinaAL.docking.target_prep import TargetPreparator
from vinaAL.docking.vina import _mol_to_pdbqt, _parse_affinity, _smiles_to_conf

_DOCKING_JOB_PREFIX = "VnaGpu"


def _parse_sbatch_job_id(sbatch_output: str) -> str:
    parts = sbatch_output.strip().split()
    for token in reversed(parts):
        if token.isdigit():
            return token
    raise RuntimeError(f"Could not parse SLURM job ID from sbatch output: {sbatch_output!r}")


class ParallelVinaDockingBackend(DockingBackend):
    """Multi-GPU docking backend (local subprocesses or SLURM).

    Args:
        target: PDB target ID.
        target_prep: ``TargetPreparator`` instance that resolves receptor
            path and binding box for *target*.
        vina_path: Path to QuickVina2-GPU binary.
        opencl_binary_path: Path to OpenCL kernel directory.
        compute_params: ``ComputeParams`` instance with mode/num_gpus/SLURM settings.
        conda_env: Conda environment name (used in SLURM job scripts).
        thread: GPU thread count passed to QuickVina2-GPU per job.
    """

    def __init__(
        self,
        target: str,
        target_prep: TargetPreparator,
        vina_path: str = "",
        opencl_binary_path: str = "",
        compute_params=None,
        conda_env: str = "",
        thread: int = 8000,
    ) -> None:
        self.target_cfg = target_prep.get_target_config(target)
        self.vina_path = vina_path or os.environ.get("QUICKVINA_PATH", "")
        self.opencl_binary_path = opencl_binary_path or os.environ.get("VINAL_OPENCL_PATH", "")
        self.compute_params = compute_params
        self.conda_env = conda_env
        self.thread = thread

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def dock(
        self,
        smiles_list: List[str],
        output_dir: str,
        scores_gt: Optional[dict] = None,
    ) -> List[float]:
        """Dock molecules and return binding affinities (kcal/mol)."""
        os.makedirs(output_dir, exist_ok=True)

        if scores_gt is not None:
            return [float(scores_gt.get(smi, 0.0)) for smi in smiles_list]

        cp = self.compute_params
        num_gpus = cp.num_gpus if cp else 1
        mode = cp.mode if cp else "local"

        # Step 1: Convert all SMILES → 3D conformers (in main process)
        print(f"    Generating conformers for {len(smiles_list)} molecules ...", flush=True)
        mols = [
            _smiles_to_conf(smi, n_tries=3)
            for smi in tqdm(smiles_list, desc="    Conformer generation")
        ]

        # Step 2: Split into N chunks (round-robin, preserving original indices)
        indexed = list(enumerate(zip(smiles_list, mols)))
        chunks = [indexed[i::num_gpus] for i in range(num_gpus)]

        # Step 3: Write PDBQTs and config files for each chunk
        chunk_info = self._prepare_chunk_dirs(chunks, output_dir)

        # Step 4: Run docking
        print(f"    Running QuickVina2-GPU on {len(smiles_list)} ligands "
              f"across {num_gpus} GPU(s) [{mode} mode] ...", flush=True)
        if mode == "slurm":
            self._dock_slurm(chunk_info, output_dir)
        else:
            self._dock_local(chunk_info)

        # Step 5: Collect scores in original order
        return self._collect_scores(chunk_info, len(smiles_list))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _prepare_chunk_dirs(
        self,
        chunks: List[List[Tuple]],
        output_dir: str,
    ) -> List[Tuple[int, str, str, List[int]]]:
        """Write PDBQT files and config for each GPU chunk.

        Returns list of ``(gpu_id, input_dir, config_path, [orig_indices])``.
        """
        cfg = self.target_cfg
        chunk_info = []
        for gpu_id, chunk in enumerate(chunks):
            input_dir = tempfile.mkdtemp(dir=output_dir, prefix=f"ligands_{gpu_id}_")
            indices = []
            for orig_idx, (smi, mol) in chunk:
                pdbqt_file = os.path.join(input_dir, f"input_{orig_idx}.pdbqt")
                try:
                    if mol is not None:
                        _mol_to_pdbqt(mol, pdbqt_file)
                except Exception as e:
                    print(f"    Failed PDBQT for molecule {orig_idx}: {e}")
                indices.append(orig_idx)

            config_path = os.path.join(output_dir, f"config_{gpu_id}.txt")
            config_lines = [
                f"receptor = {cfg['receptor']}",
                f"ligand_directory = {input_dir}",
                f"opencl_binary_path = {self.opencl_binary_path}",
                f"center_x = {cfg['center_x']}",
                f"center_y = {cfg['center_y']}",
                f"center_z = {cfg['center_z']}",
                f"size_x = {cfg['size_x']}",
                f"size_y = {cfg['size_y']}",
                f"size_z = {cfg['size_z']}",
                f"thread = {self.thread}",
            ]
            with open(config_path, "w") as f:
                f.write("\n".join(config_lines))

            chunk_info.append((gpu_id, input_dir, config_path, indices))
        return chunk_info

    def _dock_local(self, chunk_info: List[Tuple]) -> None:
        """Launch N QuickVina2-GPU subprocesses simultaneously with CUDA_VISIBLE_DEVICES."""
        procs = []
        for gpu_id, input_dir, config_path, _ in chunk_info:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            print(f"    Launching GPU {gpu_id} ...", flush=True)
            proc = subprocess.Popen(
                [self.vina_path, "--config", config_path],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            procs.append((gpu_id, proc))

        for gpu_id, proc in procs:
            _, stderr = proc.communicate()
            if proc.returncode != 0:
                print(f"    GPU {gpu_id} failed (code {proc.returncode}): "
                      f"{stderr[:300].decode(errors='replace')}")
            else:
                print(f"    GPU {gpu_id} complete.", flush=True)

    def _dock_slurm(self, chunk_info: List[Tuple], output_dir: str) -> None:
        """Submit N sbatch jobs and poll squeue until all complete."""
        cp = self.compute_params
        job_ids: List[str] = []
        for gpu_id, input_dir, config_path, _ in chunk_info:
            job_name = f"{_DOCKING_JOB_PREFIX}{gpu_id}"
            log_file = os.path.join(output_dir, f"vina_gpu_{gpu_id}.out")

            lines = [
                "#!/bin/bash",
                f"#SBATCH --job-name={job_name}",
                f"#SBATCH --output={log_file}",
                f"#SBATCH --partition={cp.slurm_partition}",
                f"#SBATCH --mem={cp.slurm_mem_docking}",
                f"#SBATCH --gres=gpu:1",
                f"#SBATCH --ntasks=1",
                f"#SBATCH --time={cp.slurm_time_docking}",
            ]
            if cp.slurm_exclude_nodes:
                lines.append(f"#SBATCH --exclude={cp.slurm_exclude_nodes}")
            lines.append(f"{self.vina_path} --config {config_path}")

            script_path = os.path.join(output_dir, f"slurm_job_{gpu_id}.sh")
            with open(script_path, "w") as f:
                f.write("\n".join(lines) + "\n")

            sbatch_out = subprocess.check_output(["sbatch", script_path], text=True).strip()
            job_id = _parse_sbatch_job_id(sbatch_out)
            job_ids.append(job_id)
            print(f"    Submitted SLURM docking job {job_name} (job_id={job_id})", flush=True)

        print(f"    Waiting for {len(chunk_info)} SLURM docking jobs ...", flush=True)
        while True:
            try:
                running = []
                for job_id in job_ids:
                    out = subprocess.check_output(
                        ["squeue", "-h", "-j", job_id, "-o", "%T"],
                        text=True,
                    )
                    states = [ln.strip() for ln in out.splitlines() if ln.strip()]
                    if states:
                        running.append((job_id, ",".join(states)))
                if not running:
                    break
                state_str = "; ".join(f"{jid}:{state}" for jid, state in running)
                print(f"    {len(running)} docking job(s) still running [{state_str}] ...", flush=True)
                time.sleep(30)
            except subprocess.CalledProcessError:
                break
        print("    All SLURM docking jobs complete.", flush=True)

    def _collect_scores(
        self,
        chunk_info: List[Tuple[int, str, str, List[int]]],
        total: int,
    ) -> List[float]:
        """Parse per-GPU output directories and return scores in original order."""
        scores = [0.0] * total
        failed = 0
        for gpu_id, input_dir, _, indices in chunk_info:
            out_dir = input_dir + "_out"
            for orig_idx in indices:
                out_pdbqt = os.path.join(out_dir, f"input_{orig_idx}_out.pdbqt")
                if os.path.exists(out_pdbqt):
                    affinity = _parse_affinity(out_pdbqt)
                    scores[orig_idx] = affinity if affinity is not None else 0.0
                else:
                    failed += 1

        if failed > 0:
            print(f"    WARNING: {failed}/{total} molecules did not produce output")
        print(
            f"    Docking complete. min={min(scores):.2f}  max={max(scores):.2f}  "
            f"mean={sum(scores)/total:.2f}  zeros={scores.count(0.0)}/{total}",
            flush=True,
        )
        return scores
