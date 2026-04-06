"""
Automatic PDB target preparation with file-system caching.

Given a PDB ID, ``TargetPreparator.get_target_config()`` returns the dict
needed by VinaDockingBackend::

    {
        "receptor":  "/path/to/receptor.pdbqt",
        "center_x":  25.175, "center_y": 164.914, "center_z": 148.502,
        "size_x":    26.289, "size_y":   26.333,  "size_z":   24.027,
    }

On the first call for a given PDB ID the receptor is:
  1. Downloaded as a raw PDB from RCSB (complex.pdb)
  2. Cleaned to protein-only (receptor.pdb) via BioPython
  3. Prepared as PDBQT (receptor.pdbqt) via mk_prepare_receptor.py
  4. Binding box computed from the co-crystal ligand centroid + padding

On subsequent calls the cached files are reused; preparation is only
re-triggered if the ``prep.done`` sentinel is absent.

Legacy targets (17 hardcoded in the original TARGETS dict) are supported in
two ways:
  - If a ``*.pdbqt`` file already exists in the cache dir, it is used directly.
  - Binding box coords fall back to ``_LEGACY_BOXES`` when ``box.json`` is absent.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List

import urllib.request
import urllib.error

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

_RCSB_URL = "https://files.rcsb.org/download/{pdb_id}.pdb"

_ION_NAMES = {
    "NA", "K", "CL", "CA", "MG", "MN", "ZN", "FE", "CO",
    "CU", "NI", "CD", "SR", "IOD", "BR", "F", "HG", "PB", "AL",
}

# Box coordinates for the 17 pre-existing targets — used as fallback so legacy
# users with already-prepared receptors don't need to re-download the PDB.
_LEGACY_BOXES: Dict[str, Dict[str, float]] = {
    "1err": {"center_x": 67.276,  "center_y": 33.964,  "center_z": 76.012,
             "size_x":   21.081,  "size_y":   26.879,  "size_z":   28.435},
    "6iiu": {"center_x": 25.175,  "center_y": 164.914, "center_z": 148.502,
             "size_x":   26.289,  "size_y":   26.333,  "size_z":   24.027},
    "4yay": {"center_x": -16.726, "center_y": 9.992,   "center_z": 41.794,
             "size_x":   24.057,  "size_y":   27.611,  "size_z":   24.281},
    "2zv2": {"center_x": 1.076,   "center_y": -7.19,   "center_z": -25.943,
             "size_x":   20.517,  "size_y":   26.708,  "size_z":   18.8},
    "5ek0": {"center_x": -85.815, "center_y": -12.83,  "center_z": -14.228,
             "size_x":   27.526,  "size_y":   28.223,  "size_z":   25.905},
    "5l2s": {"center_x": 22.198,  "center_y": 38.486,  "center_z": -8.657,
             "size_x":   24.205,  "size_y":   29.091,  "size_z":   29.61},
    "6d6t": {"center_x": 119.613, "center_y": 169.091, "center_z": 154.264,
             "size_x":   24.698,  "size_y":   22.391,  "size_z":   21.573},
    "4f8h": {"center_x": 16.815,  "center_y": -15.092, "center_z": 25.306,
             "size_x":   20.866,  "size_y":   21.622,  "size_z":   22.089},
    "1t7r": {"center_x": -0.252,  "center_y": 30.301,  "center_z": 38.95,
             "size_x":   22.456,  "size_y":   25.328,  "size_z":   18.771},
    "1nyx": {"center_x": 16.562,  "center_y": 63.569,  "center_z": 15.1,
             "size_x":   25.14,   "size_y":   21.336,  "size_z":   28.261},
    "4ag8": {"center_x": 19.892,  "center_y": 25.629,  "center_z": 38.443,
             "size_x":   29.78,   "size_y":   23.803,  "size_z":   23.32},
    "5mzj": {"center_x": -38.176, "center_y": 5.319,   "center_z": 22.425,
             "size_x":   20.713,  "size_y":   33.058,  "size_z":   21.556},
    "fa7":  {"center_x": 10.131,  "center_y": 41.879,  "center_z": 32.097,
             "size_x":   20.673,  "size_y":   20.198,  "size_z":   21.362},
    "parp1": {"center_x": 26.413, "center_y": 11.282,  "center_z": 27.238,
              "size_x":   18.521, "size_y":   17.479,  "size_z":   19.995},
    "5ht1b": {"center_x": -26.602, "center_y": 5.277,  "center_z": 17.898,
              "size_x":   22.5,   "size_y":   22.5,    "size_z":   22.5},
    "jak2":  {"center_x": 114.758, "center_y": 65.496, "center_z": 11.345,
              "size_x":   19.033, "size_y":   17.929,  "size_z":   20.283},
    "braf":  {"center_x": 84.194, "center_y": 6.949,   "center_z": -7.081,
              "size_x":   22.032, "size_y":   19.211,  "size_z":   14.106},
}

# ---------------------------------------------------------------------------
# BioPython helpers
# ---------------------------------------------------------------------------

def _get_biopython():
    """Lazy import so BioPython stays optional unless auto-prep is needed."""
    try:
        from Bio.PDB import PDBParser, PDBIO, Select
        return PDBParser, PDBIO, Select
    except ImportError as e:
        raise ImportError(
            "BioPython is required for automatic receptor preparation. "
            "Install it with: pip install biopython>=1.83"
        ) from e


class ProteinOnlySelect:
    """BioPython Select subclass that keeps only standard protein residues."""

    def __init__(self, keep_waters: bool = False):
        self._keep_waters = keep_waters

    def accept_model(self, _model) -> int:
        return 1

    def accept_chain(self, _chain) -> int:
        return 1

    def accept_residue(self, residue) -> int:
        het = residue.get_id()[0]
        if het == " ":
            return 1  # standard residue
        if self._keep_waters and het == "W":
            return 1
        return 0

    def accept_atom(self, _atom) -> int:
        return 1


# ---------------------------------------------------------------------------
# Free helpers
# ---------------------------------------------------------------------------

def _is_likely_organic_ligand(residue) -> bool:
    """Return True if *residue* looks like an organic HET ligand (not water/ion)."""
    het = residue.get_id()[0]
    if het == " " or het == "W":
        return False
    resname = residue.get_resname().strip().upper()
    if resname in _ION_NAMES:
        return False
    # Must contain at least one carbon atom
    return any(atom.element == "C" for atom in residue.get_atoms()
               if atom.element is not None)


def _count_heavy_atoms(residue) -> int:
    return sum(
        1 for atom in residue.get_atoms()
        if atom.element is not None and atom.element != "H"
    )


def _extract_ligand(structure, ligand_resname: str = ""):
    """Return the co-crystal ligand residue from *structure*.

    If *ligand_resname* is given, find by HET residue name.
    Otherwise pick the organic HET with the most heavy atoms.

    Raises:
        RuntimeError: If no suitable ligand is found.
    """
    candidates = []
    for model in structure:
        for chain in model:
            for residue in chain:
                if ligand_resname:
                    if residue.get_resname().strip().upper() == ligand_resname.upper():
                        candidates.append(residue)
                else:
                    if _is_likely_organic_ligand(residue):
                        candidates.append(residue)

    if not candidates:
        msg = (
            f"No organic ligand found in structure"
            + (f" with resname '{ligand_resname}'" if ligand_resname else "")
            + ". Cannot auto-compute binding box. "
            "Use a co-crystal structure or set ligand_resname explicitly."
        )
        raise RuntimeError(msg)

    # Pick the largest (by heavy atom count) when multiple candidates
    return max(candidates, key=_count_heavy_atoms)


def _compute_box(
    xs: List[float],
    ys: List[float],
    zs: List[float],
    pad: float = 8.0,
) -> Dict[str, float]:
    """Compute binding box center and size from atom coordinates plus padding.

    The minimum box edge is ``2 * pad`` to avoid degenerate single-atom cases.
    All values are rounded to 3 decimal places.
    """
    cx = (min(xs) + max(xs)) / 2.0
    cy = (min(ys) + max(ys)) / 2.0
    cz = (min(zs) + max(zs)) / 2.0

    sx = max(max(xs) - min(xs) + 2 * pad, 2 * pad)
    sy = max(max(ys) - min(ys) + 2 * pad, 2 * pad)
    sz = max(max(zs) - min(zs) + 2 * pad, 2 * pad)

    return {
        "center_x": round(float(cx), 3),
        "center_y": round(float(cy), 3),
        "center_z": round(float(cz), 3),
        "size_x": round(float(sx), 3),
        "size_y": round(float(sy), 3),
        "size_z": round(float(sz), 3),
    }


def _strip_altloc_text(pdb_path: Path) -> None:
    """Remove alternate-location atoms from a PDB file (text-level).

    Keeps only atoms with altloc ' ' (none) or 'A' (primary conformer).
    For kept 'A' atoms, blanks the altloc column (column 17, 0-indexed 16)
    so downstream tools see clean records.
    """
    cleaned = []
    with pdb_path.open() as fh:
        for line in fh:
            if line.startswith(("ATOM", "HETATM")) and len(line) > 16:
                altloc = line[16]
                if altloc not in (" ", "A"):
                    continue  # skip non-primary conformers
                if altloc == "A":
                    line = line[:16] + " " + line[17:]  # blank out altloc
            cleaned.append(line)
    with pdb_path.open("w") as fh:
        fh.writelines(cleaned)


def _download_pdb(pdb_id: str, dest: Path, retries: int = 3, backoff: float = 5.0) -> None:
    """Download raw PDB file from RCSB to *dest*. Retries on transient errors."""
    url = _RCSB_URL.format(pdb_id=pdb_id.upper())
    for attempt in range(retries):
        try:
            urllib.request.urlretrieve(url, str(dest))
            return
        except urllib.error.URLError as e:
            if attempt < retries - 1:
                print(f"    Download attempt {attempt + 1} failed ({e}); retrying in {backoff}s ...")
                time.sleep(backoff)
            else:
                raise RuntimeError(
                    f"Failed to download PDB '{pdb_id}' from {url} after {retries} attempts: {e}"
                ) from e


# ---------------------------------------------------------------------------
# TargetPreparator
# ---------------------------------------------------------------------------

class TargetPreparator:
    """On-demand PDB receptor preparation with file-system caching.

    On the first ``get_target_config(pdb_id)`` call:
    - If a ``*.pdbqt`` already exists in the cache directory (legacy mode), use
      it and load / compute the box without re-running mk_prepare_receptor.py.
    - Otherwise: download from RCSB, clean protein, run mk_prepare_receptor.py,
      compute box from co-crystal ligand.

    On subsequent calls the ``prep.done`` sentinel is detected and the cached
    config is returned immediately.

    Args:
        cache_dir: Root directory under which per-target subdirs are created.
            Required — raises ``ValueError`` if empty.
        autobox_padding: Ångström padding added on each side of the co-crystal
            ligand bounding box. Default 8.0.
        keep_waters: Retain crystallographic water molecules in receptor.pdb.
        ligand_resname: HET residue name for box computation. Empty = auto
            (pick the largest organic HET residue).
        prepare_receptor_cmd: Path to mk_prepare_receptor.py. Empty = auto-
            detect from PATH then a known conda location.
    """

    def __init__(
        self,
        cache_dir: str,
        autobox_padding: float = 8.0,
        keep_waters: bool = False,
        ligand_resname: str = "",
        prepare_receptor_cmd: str = "",
    ) -> None:
        if not cache_dir:
            raise ValueError(
                "TargetPreparator requires cache_dir to be set. "
                "Set model_hps.target_cache_dir in params.yml or VINAL_DOCKING_DIR env var."
            )
        self.cache_dir = Path(cache_dir)
        self.autobox_padding = autobox_padding
        self.keep_waters = keep_waters
        self.ligand_resname = ligand_resname
        self.prepare_receptor_cmd = prepare_receptor_cmd or self._find_prep_cmd()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_target_config(self, pdb_id: str) -> Dict:
        """Return docking configuration dict for *pdb_id*.

        Downloads and prepares the receptor on the first call; returns cached
        result on all subsequent calls.

        Returns:
            dict with keys: receptor, center_x, center_y, center_z,
            size_x, size_y, size_z.
        """
        pdb_id = pdb_id.lower()
        pdb_dir = self.cache_dir / pdb_id
        pdb_dir.mkdir(parents=True, exist_ok=True)

        done_file = pdb_dir / "prep.done"
        if done_file.exists():
            print(f"  [TargetPreparator] Using cached config for '{pdb_id}'", flush=True)
            return self._load_cached(pdb_dir)

        print(f"  [TargetPreparator] Preparing target '{pdb_id}' ...", flush=True)
        self._prepare(pdb_id, pdb_dir)
        done_file.touch()
        return self._load_cached(pdb_dir)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _find_prep_cmd(self) -> str:
        """Locate mk_prepare_receptor.py from PATH or known conda location."""
        # 1. On PATH
        found = shutil.which("mk_prepare_receptor.py")
        if found:
            return found

        # 2. Known conda environment location
        known = Path.home() / "anaconda3" / "envs" / "dds" / "bin" / "mk_prepare_receptor.py"
        if known.exists():
            return str(known)

        # 3. Try mamba / miniconda variants
        for conda_root in ["miniconda3", "miniforge3", "mambaforge"]:
            alt = Path.home() / conda_root / "envs" / "dds" / "bin" / "mk_prepare_receptor.py"
            if alt.exists():
                return str(alt)

        # Return empty — will raise a clear error only when auto-prep is attempted
        return ""

    def _load_cached(self, pdb_dir: Path) -> Dict:
        """Load the target config from an already-prepared cache directory."""
        # Find receptor PDBQT (handles legacy non-standard names like fa7.pdbqt)
        pdbqt_files = list(pdb_dir.glob("*.pdbqt"))
        if not pdbqt_files:
            raise RuntimeError(
                f"No *.pdbqt file found in cache dir {pdb_dir}. "
                "Remove the prep.done sentinel and re-run to re-prepare."
            )
        receptor_path = str(pdbqt_files[0])

        box_file = pdb_dir / "box.json"
        if not box_file.exists():
            raise RuntimeError(
                f"box.json missing in {pdb_dir}. "
                "Remove prep.done and re-run to re-prepare."
            )
        with box_file.open() as fh:
            box = json.load(fh)

        cfg = {"receptor": receptor_path, **box}
        print(
            f"  [TargetPreparator] Receptor : {receptor_path}\n"
            f"  [TargetPreparator] Grid box : "
            f"center=({box['center_x']:.3f}, {box['center_y']:.3f}, {box['center_z']:.3f})  "
            f"size=({box['size_x']:.3f}, {box['size_y']:.3f}, {box['size_z']:.3f})",
            flush=True,
        )
        return cfg

    def _prepare(self, pdb_id: str, pdb_dir: Path) -> None:
        """Prepare receptor and compute binding box for *pdb_id*.

        Implements the two-path logic described in the plan:
        - **Legacy path**: *.pdbqt already present → skip mk_prepare_receptor.py
        - **Auto path**: download, clean, run mk_prepare_receptor.py
        """
        # --- Legacy path: *.pdbqt already present ---
        existing_pdbqt = list(pdb_dir.glob("*.pdbqt"))
        if existing_pdbqt:
            print(f"    Found existing receptor PDBQT: {existing_pdbqt[0].name}", flush=True)
            self._ensure_box_json(pdb_id, pdb_dir)
            return

        # --- Auto path: full download + preparation ---
        complex_pdb = pdb_dir / "complex.pdb"
        receptor_pdb = pdb_dir / "receptor.pdb"
        receptor_pdbqt = pdb_dir / "receptor.pdbqt"
        ligand_pdb = pdb_dir / "ligand_crystal.pdb"
        box_file = pdb_dir / "box.json"

        # 1. Download raw PDB
        print(f"    Downloading {pdb_id.upper()} from RCSB ...", flush=True)
        _download_pdb(pdb_id, complex_pdb)

        # 2. Parse with BioPython
        PDBParser, PDBIO, _ = _get_biopython()
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure(pdb_id, str(complex_pdb))

        # 3. Strip alternate locations — keep only primary conformer ('A' or ' ')
        #    then reset altloc to ' ' so mk_prepare_receptor.py can process it.
        atoms_removed = 0
        for model in structure:
            for chain in model:
                for residue in chain:
                    atoms_to_remove = []
                    for atom in residue:
                        altloc = atom.get_altloc()
                        if altloc and altloc != " " and altloc != "A":
                            atoms_to_remove.append(atom.get_id())
                        elif altloc == "A":
                            atom.set_altloc(" ")
                    for aid in atoms_to_remove:
                        residue.detach_child(aid)
                        atoms_removed += 1
        if atoms_removed > 0:
            print(f"    Stripped {atoms_removed} alternate-location atoms (kept conformer A)", flush=True)

        # 4. Save protein-only receptor.pdb
        io = PDBIO()
        io.set_structure(structure)

        class _BioSelect:
            def __init__(self, inner):
                self._inner = inner
            def accept_model(self, m):
                return self._inner.accept_model(m)
            def accept_chain(self, c):
                return self._inner.accept_chain(c)
            def accept_residue(self, r):
                return self._inner.accept_residue(r)
            def accept_atom(self, a):
                return self._inner.accept_atom(a)

        sel = _BioSelect(ProteinOnlySelect(keep_waters=self.keep_waters))
        io.save(str(receptor_pdb), sel)

        # Text-level altloc cleanup: keep only altloc ' ' or 'A', then blank
        # out the altloc column so mk_prepare_receptor.py sees clean records.
        _strip_altloc_text(receptor_pdb)
        print(f"    Wrote receptor.pdb", flush=True)

        # 4. Extract co-crystal ligand and compute box
        try:
            ligand_residue = _extract_ligand(structure, self.ligand_resname)
            atoms = list(ligand_residue.get_atoms())
            xs = [a.coord[0] for a in atoms]
            ys = [a.coord[1] for a in atoms]
            zs = [a.coord[2] for a in atoms]
            box = _compute_box(xs, ys, zs, pad=self.autobox_padding)
        except RuntimeError as e:
            raise RuntimeError(
                f"Cannot auto-compute binding box for '{pdb_id}': {e}"
            ) from e

        # 5. Save ligand_crystal.pdb (for reference)
        from Bio.PDB import Structure as BioStructure, Model as BioModel, Chain as BioChain
        lig_struct = BioStructure.Structure("lig")
        lig_model = BioModel.Model(0)
        lig_chain = BioChain.Chain("L")
        lig_chain.add(ligand_residue.copy())
        lig_model.add(lig_chain)
        lig_struct.add(lig_model)
        io2 = PDBIO()
        io2.set_structure(lig_struct)
        io2.save(str(ligand_pdb))
        print(f"    Wrote ligand_crystal.pdb ({len(atoms)} atoms, "
              f"resname={ligand_residue.get_resname().strip()})", flush=True)

        # 6. Save box.json
        with box_file.open("w") as fh:
            json.dump(box, fh, indent=2)
        print(f"    Box: center=({box['center_x']:.2f}, {box['center_y']:.2f}, "
              f"{box['center_z']:.2f})  "
              f"size=({box['size_x']:.2f}, {box['size_y']:.2f}, {box['size_z']:.2f})", flush=True)

        # 7. Run mk_prepare_receptor.py
        if not self.prepare_receptor_cmd:
            raise RuntimeError(
                "mk_prepare_receptor.py not found. "
                "Install Meeko (pip install meeko) or set prepare_receptor_cmd in params.yml."
            )
        print(f"    Running mk_prepare_receptor.py ...", flush=True)
        import subprocess
        result = subprocess.run(
            [sys.executable, self.prepare_receptor_cmd,
             "-i", str(receptor_pdb), "-p", str(receptor_pdbqt),
             "--allow_bad_res", "--default_altloc", "A"],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"mk_prepare_receptor.py failed for '{pdb_id}':\n"
                f"stdout: {result.stdout[:500]}\n"
                f"stderr: {result.stderr[:500]}"
            )
        print(f"    Wrote receptor.pdbqt", flush=True)

    def _ensure_box_json(self, pdb_id: str, pdb_dir: Path) -> None:
        """Ensure box.json exists, creating it from _LEGACY_BOXES or by downloading PDB."""
        box_file = pdb_dir / "box.json"
        if box_file.exists():
            return

        # Use hardcoded legacy values if available
        if pdb_id in _LEGACY_BOXES:
            with box_file.open("w") as fh:
                json.dump(_LEGACY_BOXES[pdb_id], fh, indent=2)
            print(f"    Wrote box.json from built-in legacy values for '{pdb_id}'", flush=True)
            return

        # No legacy box — download PDB to compute box from ligand
        print(f"    No built-in box for '{pdb_id}'; downloading PDB to compute box ...", flush=True)
        complex_pdb = pdb_dir / "complex.pdb"
        if not complex_pdb.exists():
            _download_pdb(pdb_id, complex_pdb)

        PDBParser, _, _ = _get_biopython()
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure(pdb_id, str(complex_pdb))

        ligand_residue = _extract_ligand(structure, self.ligand_resname)
        atoms = list(ligand_residue.get_atoms())
        xs = [a.coord[0] for a in atoms]
        ys = [a.coord[1] for a in atoms]
        zs = [a.coord[2] for a in atoms]
        box = _compute_box(xs, ys, zs, pad=self.autobox_padding)

        with box_file.open("w") as fh:
            json.dump(box, fh, indent=2)
        print(f"    Wrote box.json (computed from co-crystal ligand) for '{pdb_id}'", flush=True)
