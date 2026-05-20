
from __future__ import annotations

from typing import Optional

from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski


# Default tolerances from §9.2 / configs/grpo_config.yaml
DEFAULT_TOLERANCES = {
    "mw": 80.0,
    "ring": 1,
    "heavy_atoms": 6,
    "hbd": 2,
}


def _props(mol: Chem.Mol) -> dict:
    """Compute the 4-vector of properties used by RTRL."""
    return {
        "mw": float(Descriptors.MolWt(mol)),
        "ring": int(Chem.GetSSSR(mol)),
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
        "hbd": int(Lipinski.NumHDonors(mol)),
    }


def round_trip_consistency(
    seed_smiles: str,
    variant_smiles: str,
    tolerances: Optional[dict] = None,
) -> float:
    """
    Return C_rt in [0, 1]: fraction of properties within tolerance.

    Returns 0.0 if either SMILES fails to parse (invalid variant is heavily
    penalized elsewhere; we don't want to also award RTRL reward for invalids).
    """
    if tolerances is None:
        tolerances = DEFAULT_TOLERANCES

    m_seed = Chem.MolFromSmiles(seed_smiles)
    m_var = Chem.MolFromSmiles(variant_smiles)
    if m_seed is None or m_var is None:
        return 0.0

    try:
        p0 = _props(m_seed)
        p1 = _props(m_var)
    except Exception:
        return 0.0

    hits = 0
    total = 0
    for k, tol in tolerances.items():
        if k not in p0 or k not in p1:
            continue
        total += 1
        if abs(p1[k] - p0[k]) <= tol:
            hits += 1
    if total == 0:
        return 0.0
    return hits / total


if __name__ == "__main__":
    pairs = [
        ("CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Oc1ccccc1C(=O)OC"),     # methyl ester
        ("CC(=O)Oc1ccccc1C(=O)O", "CCO"),                          # very different
        ("c1ccncc1", "c1ccccc1"),                                  # pyridine vs benzene
    ]
    for a, b in pairs:
        print(f"C_rt({a}, {b}) = {round_trip_consistency(a, b):.3f}")
