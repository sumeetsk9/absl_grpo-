

from __future__ import annotations

from typing import List, Optional, Set

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def murcko_scaffold_smiles(smiles: str) -> Optional[str]:
    """Compute the Bemis-Murcko scaffold of a SMILES, return canonical SMILES."""
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is None:
            return None
        return Chem.MolToSmiles(scaf, canonical=True, isomericSmiles=False)
    except Exception:
        return None


# Alias used by evaluate.py and metrics.py
get_murcko_scaffold_from_smiles = murcko_scaffold_smiles


def murcko_scaffold_generic(smiles: str) -> Optional[str]:
    """Generic (all atoms -> C, all bonds -> single) Murcko scaffold."""
    base = murcko_scaffold_smiles(smiles)
    if not base:
        return None
    mol = Chem.MolFromSmiles(base)
    if mol is None:
        return None
    try:
        generic = MurckoScaffold.MakeScaffoldGeneric(mol)
        return Chem.MolToSmiles(generic, canonical=True, isomericSmiles=False)
    except Exception:
        return base


def compute_scaffold_set(smiles_list: List[str]) -> Set[str]:
    """
    Return the set of all unique Bemis-Murcko scaffold SMILES for a list of
    molecules.  Used to build the training scaffold set for the novel scaffold
    rate metric (§18.2) and the metadynamics memory (§13).

    None scaffolds (e.g. acyclic molecules with no ring system) are excluded.
    """
    scaffolds: Set[str] = set()
    for smi in smiles_list:
        sc = murcko_scaffold_smiles(smi)
        if sc:
            scaffolds.add(sc)
    return scaffolds


def get_murcko_scaffold(mol: Chem.Mol) -> Optional[str]:
    """
    Compute Bemis-Murcko scaffold from an already-parsed RDKit Mol object.
    Returns canonical scaffold SMILES, or None on failure.
    """
    if mol is None:
        return None
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is None:
            return None
        return Chem.MolToSmiles(scaf, canonical=True, isomericSmiles=False)
    except Exception:
        return None


if __name__ == "__main__":
    test = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "Cc1ccc(NC(=O)c2ccccc2)cc1",
        "CCO",
    ]
    for s in test:
        print(s, "->", murcko_scaffold_smiles(s), "/", murcko_scaffold_generic(s))

    sc_set = compute_scaffold_set(test)
    print("Scaffold set:", sc_set)