"""
GPU-accelerated AutoDock Vina docking backend.

Wraps QuickVina2-GPU (a GPU-accelerated variant of AutoDock Vina) with:
  - SMILES → 3-D conformer generation (RDKit ETKDG)
  - PDBQT conversion (Meeko)
  - Batch docking via config file + ligand_directory
  - Binding affinity extraction from PDBQT output

QuickVina2-GPU operates in **batch mode**: all ligands are written as PDBQT
files into a directory, a config file references that directory, and the
binary is invoked once with ``--config``.  Output goes to
``{ligand_directory}_out/``.

Receptor geometry (path, binding-box centre, and size) is resolved via
``TargetPreparator.get_target_config()``.

Usage example::

    from vinaAL.docking.target_prep import TargetPreparator
    prep = TargetPreparator(cache_dir="/path/to/docking_cache")
    backend = VinaDockingBackend(target="6iiu", target_prep=prep)
    scores = backend.dock(smiles_list, output_dir="/tmp/dock_results")
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from typing import Dict, List, Optional

from rdkit import Chem, RDLogger
from rdkit.Chem import rdDistGeom
from tqdm import tqdm

from vinaAL.docking.base import DockingBackend
from vinaAL.docking.target_prep import TargetPreparator

RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------------------
# Helpers: SMILES → 3-D conformer → PDBQT
# ---------------------------------------------------------------------------

def _smiles_to_conf(smiles: str, n_tries: int = 5) -> Optional[Chem.Mol]:
    """Convert SMILES to 3D conformer with explicit hydrogens."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.SanitizeMol(mol)
    mol = Chem.AddHs(mol)

    tries = 0
    while tries < n_tries:
        params = rdDistGeom.ETKDGv3()
        params.useSmallRingTorsions = True
        params.randomSeed = 0
        params.numThreads = 1

        rdDistGeom.EmbedMolecule(mol, params)

        if mol.GetNumConformers() > 0:
            return mol
        tries += 1

    print(f"Failed to generate conformer for {smiles}")
    return mol


def _mol_to_pdbqt(mol: Chem.Mol, out_path: str) -> None:
    """Convert an RDKit molecule to PDBQT using Meeko."""
    from meeko import MoleculePreparation, PDBQTWriterLegacy

    preparator = MoleculePreparation()
    mol_setups = preparator.prepare(mol)

    for setup in mol_setups:
        pdbqt_string, is_ok, error_msg = PDBQTWriterLegacy.write_string(setup)
        if is_ok:
            with open(out_path, "w") as f:
                f.write(pdbqt_string)
            break
        else:
            print(f"Failed to write pdbqt file: {error_msg}")


def _parse_affinity(pdbqt_path: str) -> Optional[float]:
    """Extract the top-pose binding affinity from a Vina PDBQT output file."""
    try:
        with open(pdbqt_path, "r") as f:
            for line in f:
                if "REMARK VINA RESULT" in line:
                    return float(line.split()[3])
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Public backend class
# ---------------------------------------------------------------------------

class VinaDockingBackend(DockingBackend):
    """QuickVina2-GPU docking backend.

    Uses batch mode (config file + ligand_directory).

    Args:
        target: PDB target ID.
        target_prep: ``TargetPreparator`` instance that resolves receptor
            path and binding box for *target*.
        vina_path: Path to the QuickVina2-GPU binary.  Defaults to the
            ``QUICKVINA_PATH`` environment variable.
        opencl_binary_path: Path to OpenCL kernel directory. Defaults to
            ``VINAL_OPENCL_PATH`` environment variable.
        thread: CUDA thread count passed to QuickVina2-GPU. Default 8000.
    """

    def __init__(
        self,
        target: str,
        target_prep: TargetPreparator,
        vina_path: str = "",
        opencl_binary_path: str = "",
        thread: int = 8000,
    ) -> None:
        self.target_cfg = target_prep.get_target_config(target)
        self.vina_path = vina_path or os.environ.get("QUICKVINA_PATH", "")
        self.opencl_binary_path = opencl_binary_path or os.environ.get("VINAL_OPENCL_PATH", "")
        self.thread = thread

    def dock(
        self,
        smiles_list: List[str],
        output_dir: str,
        scores_gt: Optional[dict] = None,
    ) -> List[float]:
        """Dock molecules and return binding affinities (kcal/mol).

        When ``scores_gt`` is provided, molecules present in the lookup are
        returned directly without running the docking subprocess.

        Args:
            smiles_list: Input SMILES.
            output_dir: Base directory for docking temp files.
            scores_gt: Optional ``{smiles: score}`` cache.

        Returns:
            List of scores in the same order as ``smiles_list``.
        """
        os.makedirs(output_dir, exist_ok=True)

        # Fast path: return cached GT scores directly
        if scores_gt is not None:
            return [float(scores_gt.get(smi, 0.0)) for smi in smiles_list]

        # ----- Batch docking via config file -----
        cfg = self.target_cfg
        batch_size = len(smiles_list)

        # Create ligand input directory
        input_dir = tempfile.mkdtemp(dir=output_dir, prefix="ligands_")
        out_dir = input_dir + "_out"

        # Step 1: Convert all SMILES → 3D conformers → PDBQT files
        print(f"    Generating 3D conformers for {batch_size} molecules ...", flush=True)
        mols = [
            _smiles_to_conf(smi, n_tries=3)
            for smi in tqdm(smiles_list, desc="    Conformer generation")
        ]

        for i, mol in enumerate(mols):
            pdbqt_file = os.path.join(input_dir, f"input_{i}.pdbqt")
            try:
                if mol is not None:
                    _mol_to_pdbqt(mol, pdbqt_file)
            except Exception as e:
                print(f"    Failed to write pdbqt file for molecule {i}: {e}")

        # Step 2: Write config file
        config_path = os.path.join(input_dir, "..", "config.txt")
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

        # Step 3: Run QuickVina2-GPU
        print(f"    Running QuickVina2-GPU on {batch_size} ligands ...", flush=True)
        result = subprocess.run(
            [self.vina_path, "--config", config_path],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            print(f"    QuickVina2-GPU failed (return code {result.returncode})")
            print(f"    stderr: {result.stderr[:500]}")

        # Step 4: Parse output PDBQT files
        scores: List[float] = []
        failed = 0
        for i in range(batch_size):
            out_pdbqt = os.path.join(out_dir, f"input_{i}_out.pdbqt")
            if os.path.exists(out_pdbqt):
                affinity = _parse_affinity(out_pdbqt)
                scores.append(affinity if affinity is not None else 0.0)
            else:
                scores.append(0.0)
                failed += 1

        if failed > 0:
            print(f"    WARNING: Failed to dock {failed}/{batch_size} molecules")

        print(f"    Docking complete. Score stats: "
              f"min={min(scores):.2f}  max={max(scores):.2f}  "
              f"mean={sum(scores)/len(scores):.2f}  "
              f"zeros={scores.count(0.0)}/{len(scores)}", flush=True)

        return scores
