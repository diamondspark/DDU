"""
Molecular feature extraction utilities.
"""
from __future__ import annotations

from typing import List

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from tqdm import tqdm


def dense_morganfp(
    smiles_list: List[str],
    radius: int = 2,
    n_bits: int = 2048,
    verbose: bool = False,
) -> np.ndarray:
    """Compute dense Morgan (ECFP) fingerprints for a list of SMILES.

    Invalid SMILES strings produce an all-zero fingerprint row.

    Args:
        smiles_list: Input SMILES strings.
        radius: Morgan fingerprint radius. Default 2 (ECFP4).
        n_bits: Bit-vector length. Default 2048.
        verbose: Show a tqdm progress bar.

    Returns:
        uint8 array of shape (len(smiles_list), n_bits).
    """
    fingerprints = np.zeros((len(smiles_list), n_bits), dtype=np.uint8)
    iterator = enumerate(smiles_list)
    if verbose:
        iterator = tqdm(iterator, total=len(smiles_list), desc="Morgan FP")

    for idx, smi in iterator:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
            fingerprints[idx] = np.array(fp, dtype=np.uint8)

    return fingerprints
