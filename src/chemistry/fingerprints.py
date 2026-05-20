"""
ECFP4 fingerprint generation and Tanimoto similarity.

Reference: FINAL_TECHNICAL_DOCUMENTATION_v3.md §1.1
  Morgan, radius=2, nBits=2048; Jaccard-style Tanimoto.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List, Optional

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem


ECFP4_RADIUS = 2
ECFP4_NBITS = 2048


def smiles_to_mol(smiles: str) -> Optional[Chem.Mol]:
    """Parse SMILES to Mol, return None on failure."""
    if not smiles:
        return None
    return Chem.MolFromSmiles(smiles)


def ecfp4(mol: Chem.Mol, radius: int = ECFP4_RADIUS, n_bits: int = ECFP4_NBITS):
    """Compute the ECFP4 (Morgan, r=2, 2048 bits) bit-vector fingerprint."""
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)


def ecfp4_from_smiles(smiles: str):
    """ECFP4 directly from SMILES; returns None if parse fails."""
    mol = smiles_to_mol(smiles)
    if mol is None:
        return None
    return ecfp4(mol)


def tanimoto(fp_a, fp_b) -> float:
    """Jaccard-style Tanimoto similarity in [0, 1]."""
    if fp_a is None or fp_b is None:
        return 0.0
    return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))


def tanimoto_smiles(smi_a: str, smi_b: str) -> Optional[float]:
    """
    Tanimoto similarity between two SMILES strings.
    Returns None if either fails to parse.
    """
    fp_a = ecfp4_from_smiles(smi_a)
    fp_b = ecfp4_from_smiles(smi_b)
    if fp_a is None or fp_b is None:
        return None
    return tanimoto(fp_a, fp_b)


def pairwise_tanimoto_distance(smiles_list: List[str]) -> float:
    """
    Mean pairwise Tanimoto DISTANCE (= 1 - similarity) over valid SMILES in the list.

    Used as the chemical diversity signal D_chem in ABLS-Mol (§11.4).
    Returns 0.0 if fewer than 2 valid molecules.
    """
    fps = []
    for s in smiles_list:
        fp = ecfp4_from_smiles(s)
        if fp is not None:
            fps.append(fp)
    if len(fps) < 2:
        return 0.0
    n = len(fps)
    dists = []
    for i in range(n):
        # RDKit returns similarity scores against all other fps efficiently
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:])
        for s in sims:
            dists.append(1.0 - float(s))
    return float(np.mean(dists)) if dists else 0.0


@lru_cache(maxsize=4096)
def _cached_ecfp4(smiles: str):
    """Cache fingerprints by canonical SMILES — useful inside training loops."""
    return ecfp4_from_smiles(smiles)


def tanimoto_cached(smi_a: str, smi_b: str) -> Optional[float]:
    """Cached version of tanimoto_smiles for hot paths."""
    fp_a = _cached_ecfp4(smi_a)
    fp_b = _cached_ecfp4(smi_b)
    if fp_a is None or fp_b is None:
        return None
    return tanimoto(fp_a, fp_b)


if __name__ == "__main__":
    tests = [
        ("CCO", "CCO"),                                 # identical -> 1.0
        ("c1ccccc1", "c1ccncc1"),                       # benzene vs pyridine
        ("CC(=O)Oc1ccccc1C(=O)O", "CC(=O)O"),           # aspirin vs acetic acid
    ]
    for a, b in tests:
        print(f"Tanimoto({a}, {b}) = {tanimoto_smiles(a, b):.4f}")
    print(f"D_chem on toy list: {pairwise_tanimoto_distance(['CCO', 'CCN', 'c1ccccc1']):.4f}")
