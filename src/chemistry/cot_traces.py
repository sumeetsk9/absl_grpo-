

from __future__ import annotations

import random
from typing import Optional

from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski

from src.chemistry.filters import qed_score, sa_score


# QED is computed from eight descriptors. We give the model a vocabulary
# for talking about which descriptor is suboptimal.
QED_COMPONENTS = [
    "molecular weight", "lipophilicity (logP)", "hydrogen bond donors",
    "hydrogen bond acceptors", "polar surface area", "rotatable bonds",
    "aromatic ring count", "structural alerts",
]


def _identify_qed_bottleneck(mol: Chem.Mol) -> str:
    """Return a textual hint for which QED descriptor is most likely limiting."""
    mw = Descriptors.MolWt(mol)
    logp = Crippen.MolLogP(mol)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    psa = Descriptors.TPSA(mol)
    rb = Lipinski.NumRotatableBonds(mol)

    hits = []
    if mw > 450 or mw < 200:
        hits.append(f"molecular weight is {mw:.0f} Da (preferred 250–400)")
    if logp > 4 or logp < 0:
        hits.append(f"logP is {logp:.2f} (preferred 1–3)")
    if hbd > 4:
        hits.append(f"{hbd} H-bond donors (preferred ≤3)")
    if hba > 8:
        hits.append(f"{hba} H-bond acceptors (preferred ≤7)")
    if psa > 120:
        hits.append(f"TPSA is {psa:.0f} Å² (preferred ≤90)")
    if rb > 7:
        hits.append(f"{rb} rotatable bonds (preferred ≤5)")
    if not hits:
        hits.append("descriptors are within range but balance could improve")
    return "; ".join(hits[:2])


def _golden_triangle_zone(mol: Chem.Mol) -> str:
    """Return short descriptor of the Pfizer Golden Triangle position."""
    mw = Descriptors.MolWt(mol)
    logp = Crippen.MolLogP(mol)
    in_triangle = (200 <= mw <= 450) and (-2 <= logp <= 5)
    return ("inside the Golden Triangle"
            if in_triangle
            else f"outside the Golden Triangle (MW {mw:.0f}, logP {logp:.2f})")


def _describe_edit(seed_mol: Chem.Mol, var_mol: Chem.Mol) -> str:
    """Produce a short description of the structural edit."""
    ha_seed = seed_mol.GetNumHeavyAtoms()
    ha_var = var_mol.GetNumHeavyAtoms()
    dha = ha_var - ha_seed

    # Aromatic N count change
    arN = Chem.MolFromSmarts("[n]")
    n_seed = len(seed_mol.GetSubstructMatches(arN))
    n_var = len(var_mol.GetSubstructMatches(arN))
    if n_var > n_seed:
        return ("introduce an aromatic nitrogen (C→N ring substitution) — "
                "this typically lowers logP and shifts pharmacophore balance")
    if n_var < n_seed:
        return "remove an aromatic nitrogen (N→C ring substitution)"

    # Fluorine
    n_f_seed = sum(1 for a in seed_mol.GetAtoms() if a.GetSymbol() == "F")
    n_f_var = sum(1 for a in var_mol.GetAtoms() if a.GetSymbol() == "F")
    if n_f_var > n_f_seed:
        return ("add an aromatic fluorine (H→F substitution) — "
                "improves metabolic stability with minor logP change")

    # Halogen swap
    seed_cl = sum(1 for a in seed_mol.GetAtoms() if a.GetSymbol() == "Cl")
    var_cl = sum(1 for a in var_mol.GetAtoms() if a.GetSymbol() == "Cl")
    if seed_cl != var_cl:
        return "swap a halogen (Cl ↔ methyl bioisostere)"

    if abs(dha) <= 2:
        if dha > 0:
            return ("add a small substituent (methyl/methoxy/hydroxyl) — "
                    "minor scaffold change preserving similarity")
        if dha < 0:
            return ("trim a terminal substituent — "
                    "reduces molecular weight while keeping the core scaffold")
        return "swap one atom keeping ring topology and heavy atom count"

    return f"apply a {abs(dha)}-atom edit while preserving the central scaffold"


def _pharmacophore_notes(seed_mol: Chem.Mol, var_mol: Chem.Mol) -> str:
    """Short note on HBD/HBA/ionizable changes."""
    d_hbd = Lipinski.NumHDonors(var_mol) - Lipinski.NumHDonors(seed_mol)
    d_hba = Lipinski.NumHAcceptors(var_mol) - Lipinski.NumHAcceptors(seed_mol)
    parts = []
    if d_hbd != 0:
        sign = "+" if d_hbd > 0 else ""
        parts.append(f"HBD {sign}{d_hbd}")
    if d_hba != 0:
        sign = "+" if d_hba > 0 else ""
        parts.append(f"HBA {sign}{d_hba}")
    if not parts:
        return "HBD/HBA balance is preserved"
    return "pharmacophore shift: " + ", ".join(parts)


def synthesize_cot(seed_smiles: str, variant_smiles: str,
                   tanimoto: Optional[float] = None) -> str:
    """
    Build a CoT reasoning trace for a (seed, variant) pair.

    Reference: §5.3.
    """
    seed_mol = Chem.MolFromSmiles(seed_smiles)
    var_mol = Chem.MolFromSmiles(variant_smiles)
    if seed_mol is None or var_mol is None:
        return "Reasoning unavailable — invalid molecule."

    qed_seed = qed_score(seed_mol)
    qed_var = qed_score(var_mol)
    delta_q = qed_var - qed_seed
    sa_var = sa_score(var_mol)
    bottleneck = _identify_qed_bottleneck(seed_mol)
    edit = _describe_edit(seed_mol, var_mol)
    zone = _golden_triangle_zone(seed_mol)
    pharmaco = _pharmacophore_notes(seed_mol, var_mol)
    sim_str = f"~{tanimoto:.2f}" if tanimoto is not None else "in the [0.3, 0.7] band"

    trace = (
        f"Seed QED is {qed_seed:.3f}; the main bottleneck is {bottleneck}. "
        f"The seed sits {zone}. "
        f"To improve QED I will {edit}. "
        f"Estimated Tanimoto similarity {sim_str} — the central scaffold is preserved "
        f"so this is a single-step medicinal edit, not a scaffold hop. "
        f"{pharmaco.capitalize()}. "
        f"Predicted variant QED ≈ {qed_var:.3f} (ΔQED {delta_q:+.3f}), "
        f"SA score {sa_var:.2f} which keeps the molecule synthesizable."
    )
    return trace


if __name__ == "__main__":
    seed = "CC(=O)Oc1ccccc1C(=O)O"
    var = "CC(=O)Oc1ccncc1C(=O)O"
    print(synthesize_cot(seed, var, tanimoto=0.55))
