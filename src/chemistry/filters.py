# """
# Filters: 10-gate seed filtering, validity, SA score, PAINS, formal charge.

# Reference: FINAL_TECHNICAL_DOCUMENTATION_v3.md §3.2 (10 gates),
# §8.5 (PAINS, formal charge, ring sanity).

# The 10 gates (in order) are applied AFTER the canonicalization pipeline
# (src/chemistry/smiles.py::canonicalize_smiles).
# """

# from __future__ import annotations

# import math
# import os
# import pickle
# from dataclasses import dataclass
# from typing import Dict, List, Optional, Tuple

# from rdkit import Chem
# from rdkit.Chem import AllChem, Crippen, Descriptors, FilterCatalog, RDConfig
# from rdkit.Chem.QED import qed as rdkit_qed

# # ---------------------------------------------------------------------------
# # SA score — RDKit ships SA_Score in Contrib/. We try to import; if missing
# # (older builds), we fall back to a deterministic Crippen-LogP-based proxy
# # that scales similarly. The proxy is documented as a fallback only.
# # ---------------------------------------------------------------------------
# _SA_AVAILABLE = False
# _sa_score_fn = None
# try:
#     import sys as _sys
#     _sa_path = os.path.join(RDConfig.RDContribDir, "SA_Score")
#     if _sa_path not in _sys.path:
#         _sys.path.append(_sa_path)
#     import sascorer as _sascorer  # type: ignore
#     _sa_score_fn = _sascorer.calculateScore
#     _SA_AVAILABLE = True
# except Exception:
#     _SA_AVAILABLE = False


# def sa_score(mol: Chem.Mol) -> float:
#     """Synthetic Accessibility score in [1, 10]; lower is more accessible."""
#     if mol is None:
#         return 10.0
#     if _SA_AVAILABLE:
#         try:
#             return float(_sa_score_fn(mol))
#         except Exception:
#             pass
#     # Fallback: rough proxy using ring complexity + heavy atoms + Crippen logP.
#     # Documented as a coarse fallback in §8.3.
#     try:
#         n_rings = Chem.GetSSSR(mol)
#         ha = mol.GetNumHeavyAtoms()
#         logp = Crippen.MolLogP(mol)
#         score = 1.0 + 0.05 * ha + 0.3 * abs(logp) + 0.4 * n_rings
#         return float(min(max(score, 1.0), 10.0))
#     except Exception:
#         return 10.0


# # ---------------------------------------------------------------------------
# # PAINS filter — pre-built FilterCatalog (rdkit.Chem.FilterCatalog).
# # ---------------------------------------------------------------------------
# _PAINS_PARAMS = FilterCatalog.FilterCatalogParams()
# _PAINS_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
# _PAINS_CATALOG = FilterCatalog.FilterCatalog(_PAINS_PARAMS)


# def has_pains(mol: Chem.Mol) -> bool:
#     """True if the molecule matches any PAINS structural alert."""
#     if mol is None:
#         return False
#     try:
#         return _PAINS_CATALOG.HasMatch(mol)
#     except Exception:
#         return False


# # ---------------------------------------------------------------------------
# # Allowed atom set (§3.2 gate 8)
# # ---------------------------------------------------------------------------
# ALLOWED_ATOMS = {"C", "N", "O", "F", "P", "S", "Cl", "Br", "I", "B", "H"}


# def allowed_atom_set(mol: Chem.Mol) -> bool:
#     """All atoms in the {C,N,O,F,P,S,Cl,Br,I,B} (+H) set."""
#     if mol is None:
#         return False
#     for atom in mol.GetAtoms():
#         if atom.GetSymbol() not in ALLOWED_ATOMS:
#             return False
#     return True


# # ---------------------------------------------------------------------------
# # Formal charge cap (§3.2 gate 10 / §8.5)
# # ---------------------------------------------------------------------------
# def max_abs_formal_charge(mol: Chem.Mol) -> int:
#     """Maximum |formal charge| over all atoms."""
#     if mol is None:
#         return 99
#     return max((abs(a.GetFormalCharge()) for a in mol.GetAtoms()), default=0)


# # ---------------------------------------------------------------------------
# # Ring stats (§8.5 ring sanity)
# # ---------------------------------------------------------------------------
# def ring_stats(mol: Chem.Mol) -> Dict[str, int]:
#     """Aromatic / aliphatic ring counts, and macrocycle presence."""
#     if mol is None:
#         return {"n_aromatic_rings": 0, "n_rings": 0, "has_macrocycle": 0}
#     ri = mol.GetRingInfo()
#     rings = ri.AtomRings()
#     n_rings = len(rings)
#     n_arom = 0
#     for ring in rings:
#         if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
#             n_arom += 1
#     has_macro = int(any(len(r) >= 8 for r in rings))
#     return {
#         "n_aromatic_rings": n_arom,
#         "n_rings": n_rings,
#         "has_macrocycle": has_macro,
#     }


# # ---------------------------------------------------------------------------
# # QED wrapper
# # ---------------------------------------------------------------------------
# def qed_score(mol: Chem.Mol) -> float:
#     if mol is None:
#         return 0.0
#     try:
#         return float(rdkit_qed(mol))
#     except Exception:
#         return 0.0


# # ---------------------------------------------------------------------------
# # Heavy atom count, MW, SMILES length
# # ---------------------------------------------------------------------------
# def heavy_atom_count(mol: Chem.Mol) -> int:
#     return mol.GetNumHeavyAtoms() if mol is not None else 0


# def mol_weight(mol: Chem.Mol) -> float:
#     return float(Descriptors.MolWt(mol)) if mol is not None else 0.0


# # ---------------------------------------------------------------------------
# # 10-gate filter
# # ---------------------------------------------------------------------------
# @dataclass
# class FilterResult:
#     """Outcome of running the 10 gates on a seed."""
#     passed: bool
#     canonical_smiles: Optional[str]
#     qed: float
#     mw: float
#     sa: float
#     heavy_atoms: int
#     failure_reason: Optional[str] = None


# def apply_seed_filter(
#     smiles: str,
#     *,
#     smiles_min_len: int = 15,
#     smiles_max_len: int = 100,
#     heavy_atoms_min: int = 10,
#     heavy_atoms_max: int = 50,
#     qed_min: float = 0.20,
#     qed_max: float = 0.80,
#     mw_min: float = 150.0,
#     mw_max: float = 600.0,
#     sa_max: float = 7.0,
#     formal_charge_max: int = 2,
# ) -> FilterResult:
#     """
#     Apply 10 gates (in order) AFTER full canonicalization.

#     The canonicalization pipeline itself enforces gates 1–3 (parseable,
#     sanitizable, single fragment) implicitly because it returns None on
#     failure. We re-check explicitly for clarity.
#     """
#     from src.chemistry.smiles import canonicalize_smiles

#     # Run full canonicalization pipeline (handles parse, sanitize,
#     # salt removal, isotope strip, neutralization, tautomer, etc.)
#     canon_res = canonicalize_smiles(smiles, keep_stereo=True, ionize=False)
#     if not canon_res.success or canon_res.canonical_smiles is None:
#         return FilterResult(False, None, 0.0, 0.0, 10.0, 0,
#                             failure_reason=f"canonicalization: {canon_res.error}")
#     canon = canon_res.canonical_smiles
#     mol = Chem.MolFromSmiles(canon)
#     if mol is None:
#         return FilterResult(False, None, 0.0, 0.0, 10.0, 0,
#                             failure_reason="gate 1: parse failed (post-canonical)")
#     # Gate 2 — sanitizable
#     try:
#         Chem.SanitizeMol(mol)
#     except Exception as e:
#         return FilterResult(False, canon, 0.0, 0.0, 10.0, 0,
#                             failure_reason=f"gate 2: sanitize: {e}")
#     # Gate 3 — single fragment
#     if "." in canon:
#         return FilterResult(False, canon, 0.0, 0.0, 10.0, 0,
#                             failure_reason="gate 3: multiple fragments")
#     # Gate 4 — SMILES length
#     if not (smiles_min_len <= len(canon) <= smiles_max_len):
#         return FilterResult(False, canon, 0.0, 0.0, 10.0, 0,
#                             failure_reason=f"gate 4: smiles len {len(canon)}")
#     # Gate 5 — heavy atoms
#     ha = heavy_atom_count(mol)
#     if not (heavy_atoms_min <= ha <= heavy_atoms_max):
#         return FilterResult(False, canon, 0.0, 0.0, 10.0, ha,
#                             failure_reason=f"gate 5: heavy atoms {ha}")
#     # Gate 6 — QED headroom
#     q = qed_score(mol)
#     if not (qed_min <= q <= qed_max):
#         return FilterResult(False, canon, q, 0.0, 10.0, ha,
#                             failure_reason=f"gate 6: qed {q:.3f}")
#     # Gate 7 — MW
#     mw = mol_weight(mol)
#     if not (mw_min <= mw <= mw_max):
#         return FilterResult(False, canon, q, mw, 10.0, ha,
#                             failure_reason=f"gate 7: mw {mw:.1f}")
#     # Gate 8 — atom set
#     if not allowed_atom_set(mol):
#         return FilterResult(False, canon, q, mw, 10.0, ha,
#                             failure_reason="gate 8: disallowed atom")
#     # Gate 9 — SA score
#     sa = sa_score(mol)
#     if sa > sa_max:
#         return FilterResult(False, canon, q, mw, sa, ha,
#                             failure_reason=f"gate 9: sa {sa:.2f}")
#     # Gate 10 — formal charge cap
#     fc = max_abs_formal_charge(mol)
#     if fc > formal_charge_max:
#         return FilterResult(False, canon, q, mw, sa, ha,
#                             failure_reason=f"gate 10: |charge| {fc}")

#     return FilterResult(True, canon, q, mw, sa, ha, None)


# # ---------------------------------------------------------------------------
# # Cached version for use inside training loops where the same SMILES may be
# # queried many times.
# # ---------------------------------------------------------------------------
# def quick_validity_qed(smiles: str) -> Tuple[bool, float]:
#     """Fast check: (is_valid_single_fragment, qed)."""
#     if not smiles:
#         return False, 0.0
#     mol = Chem.MolFromSmiles(smiles)
#     if mol is None:
#         return False, 0.0
#     try:
#         Chem.SanitizeMol(mol)
#     except Exception:
#         return False, 0.0
#     if len(Chem.GetMolFrags(mol)) != 1:
#         return False, 0.0
#     return True, qed_score(mol)


# if __name__ == "__main__":
#     cases = [
#         "CCO",                                    # too small
#         "CC(=O)Oc1ccccc1C(=O)O",                  # aspirin
#         "[Na+].[Cl-]",                            # salts -> after canon, fragments removed
#         "Cc1ccc(NC(=O)c2ccc(Cl)cc2)cc1",          # drug-like amide
#         "CCCCCCCCCCCCCCCCCC",                     # alkane
#     ]
#     for s in cases:
#         r = apply_seed_filter(s)
#         print(f"{s!r:50s} pass={r.passed} canon={r.canonical_smiles!r} "
#               f"qed={r.qed:.3f} mw={r.mw:.1f} sa={r.sa:.2f} reason={r.failure_reason}")





import sys
import os
from typing import Optional, Dict, List, Tuple, Any
from rdkit import Chem
from rdkit.Chem import (
    QED, Descriptors, rdMolDescriptors, AllChem,
    FilterCatalog, MolFromSmarts
)
from rdkit.Chem.rdMolDescriptors import (
    CalcTPSA, CalcNumHBD, CalcNumHBA,
    CalcNumAromaticRings, CalcNumRotatableBonds,
    CalcNumHeavyAtoms
)

# SA Score
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
try:
    from rdkit.Contrib.SA_Score import sascorer
    SA_AVAILABLE = True
except ImportError:
    SA_AVAILABLE = False
    print("WARNING: SA Score not available")

# PAINS filter catalog
_PAINS_PARAMS = FilterCatalog.FilterCatalogParams()
_PAINS_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
PAINS_CATALOG = FilterCatalog.FilterCatalog(_PAINS_PARAMS)

# Brenk filter (structural alerts for unfavorable groups)
_BRENK_PARAMS = FilterCatalog.FilterCatalogParams()
_BRENK_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
BRENK_CATALOG = FilterCatalog.FilterCatalog(_BRENK_PARAMS)


# ─────────────────────────────────────────────────────────────────────────────
# ALLOWED ATOMS
# ─────────────────────────────────────────────────────────────────────────────

ALLOWED_ATOMIC_NUMS = {6, 7, 8, 9, 15, 16, 17, 35, 53, 5}  # C,N,O,F,P,S,Cl,Br,I,B


def has_allowed_atoms(mol: Chem.Mol) -> bool:
    """Return True if all atoms are in the allowed organic set."""
    return all(a.GetAtomicNum() in ALLOWED_ATOMIC_NUMS for a in mol.GetAtoms())


# ─────────────────────────────────────────────────────────────────────────────
# QED COMPONENT DESCRIPTORS
# ─────────────────────────────────────────────────────────────────────────────

def get_qed_components(mol: Chem.Mol) -> Dict[str, float]:
    """
    Return all 8 QED component descriptors.
    These are the exact properties used in rdkit.Chem.QED.qed computation.
    """
    return {
        "MW":            Descriptors.MolWt(mol),
        "logP":          Descriptors.MolLogP(mol),
        "HBD":           CalcNumHBD(mol),
        "HBA":           CalcNumHBA(mol),
        "TPSA":          CalcTPSA(mol),
        "num_rot_bonds": CalcNumRotatableBonds(mol),
        "num_arom_rings": CalcNumAromaticRings(mol),
        "num_alerts":    _count_structural_alerts(mol),
        "QED":           QED.qed(mol),
    }


def _count_structural_alerts(mol: Chem.Mol) -> int:
    """Count PAINS-like structural alerts (used internally by QED)."""
    alerts = QED.properties(mol).ALERTS
    return alerts


# ─────────────────────────────────────────────────────────────────────────────
# SA SCORE
# ─────────────────────────────────────────────────────────────────────────────

def get_sa_score(mol: Chem.Mol) -> Optional[float]:
    """
    Synthetic Accessibility Score (Ertl & Schuffenhauer, 2009).
    Scale: 1 (easy) to 10 (hard). Returns None if SA scorer unavailable.
    """
    if not SA_AVAILABLE:
        return None
    try:
        return sascorer.calculateScore(mol)
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# PAINS & TOXICOPHORE FILTERS
# ─────────────────────────────────────────────────────────────────────────────

def has_pains_alert(mol: Chem.Mol) -> bool:
    """Return True if molecule matches any PAINS substructure alert."""
    return PAINS_CATALOG.HasMatch(mol)


def get_pains_matches(mol: Chem.Mol) -> List[str]:
    """Return list of PAINS alert names matched by this molecule."""
    matches = PAINS_CATALOG.GetMatches(mol)
    return [m.GetDescription() for m in matches]


def has_brenk_alert(mol: Chem.Mol) -> bool:
    """Return True if molecule matches any Brenk structural alert."""
    return BRENK_CATALOG.HasMatch(mol)


# Toxicophore SMARTS patterns (common reactive/toxic groups)
TOXICOPHORE_SMARTS = {
    "epoxide":             "[C;R]1[O;R]1",
    "michael_acceptor":    "[CH]=[CH][C](=O)",
    "aldehyde":            "[CH]=O",
    "acyl_halide":         "[C](=O)[F,Cl,Br,I]",
    "nitroso":             "[N]=O",
    "isocyanate":          "[N]=[C]=[O]",
    "isothiocyanate":      "[N]=[C]=[S]",
    "diazo":               "[N]=[N]=[C]",
    "peroxide":            "[O][O]",
    "hydrazine":           "[N][N]",
    "aziridine":           "[N]1[CH2][CH2]1",
    "beta_lactam":         "[C]1(=O)[N][CH][CH]1",
    "quinone_methide":     "[c]1[c][c](=[CH2])[c][c][c]1",
    "thiol_reactive":      "[S][S]",
    "phosphonate_ester":   "[P](=O)([OR])([OR])[OR]",
}

_TOXICOPHORE_MOLS = {}
for name, smarts in TOXICOPHORE_SMARTS.items():
    pattern = Chem.MolFromSmarts(smarts)
    if pattern:
        _TOXICOPHORE_MOLS[name] = pattern


def get_toxicophore_flags(mol: Chem.Mol) -> Dict[str, bool]:
    """Return dict of toxicophore name → True if substructure match found."""
    return {name: mol.HasSubstructMatch(pattern)
            for name, pattern in _TOXICOPHORE_MOLS.items()}


def has_toxicophore(mol: Chem.Mol) -> bool:
    """Return True if any toxicophore pattern matches."""
    return any(mol.HasSubstructMatch(p) for p in _TOXICOPHORE_MOLS.values())


# ─────────────────────────────────────────────────────────────────────────────
# PHARMACOPHORE FEATURES (electron density / functional group based)
# ─────────────────────────────────────────────────────────────────────────────

PHARMACOPHORE_SMARTS = {
    # Hydrogen bond donor: N-H or O-H
    "HBD":           "[$([N;!H0;v3,v4&+1]),$([n;H1]),$(O[H])]",
    # Hydrogen bond acceptor: N lone pairs, O, F
    "HBA":           "[$([N;H0&+0]),$([o,s;+0]),$([F;$(F-[#6]);!$(FC[F])]),"
                     "$(O[CX3]=[O]),$([OX1;H0]),$([N;H0;+0;!$([N]~[!#6])])]",
    # Aromatic ring
    "AromaticRing":  "a1aaaaa1",
    # Positive ionizable (amines, guanidines)
    "PosIonizable":  "[$([N;H2&+0][$([CX3][#6])]),"
                     "$([N;H1&+0]([$([CX3][#6])])[$([CX3][#6])]),"
                     "$([N;H0&+0]([CX4])[CX4]),$([N,n;X2;+0])]",
    # Negative ionizable (carboxylic acids, tetrazoles, sulfonamides)
    "NegIonizable":  "[$([C,S](=[O,S,P])-[O;H1,H0&-1]),"
                     "$([#16;X2;H1]),$([#16X2H0][!#6])]",
    # Hydrophobic (aliphatic/aromatic carbons without polar neighbours)
    "Hydrophobic":   "[$([CH2;!$([CH2]~[!#6;!#1;!H0])]),"
                     "$([cH;!$([cH]~[!#6;!#1])])]",
    # Aliphatic ring
    "AliphaticRing": "[R;!a]",
    # Amide
    "Amide":         "[C;X3](=O)[N]",
    # Sulfonamide
    "Sulfonamide":   "[S;X4](=O)(=O)[N]",
    # Carboxylic acid
    "CarboxylicAcid":"C(=O)[OH]",
    # Amine (primary/secondary)
    "Amine":         "[NH2,NH;!$(NC=O)]",
    # Ester
    "Ester":         "[C;X3](=O)[O;X2][#6]",
    # Ketone
    "Ketone":        "[#6][C;X3](=O)[#6]",
    # Nitrile
    "Nitrile":       "[C;X2]#[N;X1]",
    # Halide (aromatic or aliphatic)
    "Halide":        "[F,Cl,Br,I]",
}

_PHARMACOPHORE_MOLS = {}
for fname, fsmarts in PHARMACOPHORE_SMARTS.items():
    pattern = Chem.MolFromSmarts(fsmarts)
    if pattern:
        _PHARMACOPHORE_MOLS[fname] = pattern


def get_pharmacophore_features(mol: Chem.Mol) -> Dict[str, Any]:
    """
    Compute pharmacophore feature counts from electron density / functional group analysis.
    Returns counts of each pharmacophore feature type.
    """
    features = {}
    for name, pattern in _PHARMACOPHORE_MOLS.items():
        try:
            matches = mol.GetSubstructMatches(pattern)
            features[name] = len(matches)
        except Exception:
            features[name] = 0
    return features


def pharmacophore_similarity(mol1: Chem.Mol, mol2: Chem.Mol) -> float:
    """
    Compute Tanimoto-like similarity between pharmacophore feature vectors.
    Both molecules are represented as binary feature presence vectors.
    """
    feat1 = get_pharmacophore_features(mol1)
    feat2 = get_pharmacophore_features(mol2)
    keys = list(PHARMACOPHORE_SMARTS.keys())

    vec1 = [1 if feat1.get(k, 0) > 0 else 0 for k in keys]
    vec2 = [1 if feat2.get(k, 0) > 0 else 0 for k in keys]

    intersection = sum(a and b for a, b in zip(vec1, vec2))
    union = sum(a or b for a, b in zip(vec1, vec2))
    return intersection / union if union > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# GOLDEN TRIANGLE / PFIZER RULE
# ─────────────────────────────────────────────────────────────────────────────

def golden_triangle_check(mol: Chem.Mol) -> Dict[str, Any]:
    """
    Pfizer Golden Triangle (Edwards et al., J. Med. Chem. 2009):
    Plot of logD (approximated by logP) vs MW.
    Optimal zone: MW ≤ 400 Da AND logP in [-1, 3].
    Extended zone: MW ≤ 500 Da AND logP in [-2, 4.5].

    Also includes the classic Veber rules for oral bioavailability:
    - rotatable bonds ≤ 10
    - TPSA ≤ 140 Å²

    Returns detailed pass/fail per rule + zone classification.
    """
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = CalcTPSA(mol)
    rot = CalcNumRotatableBonds(mol)

    in_golden_core = (mw <= 400) and (-1.0 <= logp <= 3.0)
    in_golden_extended = (mw <= 500) and (-2.0 <= logp <= 4.5)

    # Pfizer 3/75 rule: logP < 3 AND TPSA > 75 associated with low tox
    pfizer_3_75 = (logp < 3.0) and (tpsa > 75.0)

    # Veber rules
    veber_pass = (rot <= 10) and (tpsa <= 140.0)

    # Zone classification for the triangle plot
    if in_golden_core:
        zone = "golden_core"
    elif in_golden_extended:
        zone = "golden_extended"
    elif mw <= 600 and logp <= 5.0:
        zone = "acceptable"
    else:
        zone = "outside"

    return {
        "MW":              mw,
        "logP":            logp,
        "TPSA":            tpsa,
        "rotatable_bonds": rot,
        "in_golden_core":  in_golden_core,
        "in_golden_extended": in_golden_extended,
        "pfizer_3_75":     pfizer_3_75,
        "veber_pass":      veber_pass,
        "zone":            zone,
    }


# ─────────────────────────────────────────────────────────────────────────────
# LIPINSKI RULE OF FIVE
# ─────────────────────────────────────────────────────────────────────────────

def lipinski_check(mol: Chem.Mol) -> Dict[str, Any]:
    """
    Lipinski Rule of Five:
    MW ≤ 500, logP ≤ 5, HBD ≤ 5, HBA ≤ 10.
    Returns per-rule pass/fail and total violations.
    """
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = CalcNumHBD(mol)
    hba = CalcNumHBA(mol)

    violations = {
        "MW":   mw > 500,
        "logP": logp > 5,
        "HBD":  hbd > 5,
        "HBA":  hba > 10,
    }
    n_violations = sum(violations.values())

    return {
        "MW": mw, "logP": logp, "HBD": hbd, "HBA": hba,
        "violations": violations,
        "n_violations": n_violations,
        "ro5_pass": n_violations <= 1,  # ≤1 violation is standard cutoff
    }


# ─────────────────────────────────────────────────────────────────────────────
# COMPREHENSIVE MOLECULE PROFILE
# ─────────────────────────────────────────────────────────────────────────────

def get_full_profile(mol: Chem.Mol) -> Dict[str, Any]:
    """
    Return comprehensive molecular profile for plotting and analysis:
    QED components + SA score + pharmacophore + toxicophore + golden triangle + Lipinski.
    """
    profile = {}
    profile.update(get_qed_components(mol))
    profile["SA_score"] = get_sa_score(mol)
    profile["heavy_atoms"] = CalcNumHeavyAtoms(mol)
    profile["smiles_len"] = len(Chem.MolToSmiles(mol, canonical=True))
    profile["has_pains"] = has_pains_alert(mol)
    profile["has_brenk"] = has_brenk_alert(mol)
    profile["has_toxicophore"] = has_toxicophore(mol)
    profile["lipinski"] = lipinski_check(mol)
    profile["golden_triangle"] = golden_triangle_check(mol)
    profile["pharmacophore"] = get_pharmacophore_features(mol)
    return profile


# ─────────────────────────────────────────────────────────────────────────────
# SEED FILTERING GATE FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def filter_seed(smiles: str) -> Tuple[bool, str]:
    """
    Apply all 8 + extended gates to a candidate seed molecule.
    Returns (passes: bool, reason: str).
    Reason is 'OK' on pass, or the failing gate name on fail.
    """
    # Gate 1: parseable
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False, "UNPARSEABLE"

    # Gate 2: sanitizable
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return False, "SANITIZATION_FAILED"

    # Gate 3: single fragment
    if '.' in smiles:
        return False, "MULTI_FRAGMENT"

    # Gate 4: canonical SMILES length
    can = Chem.MolToSmiles(mol, canonical=True)
    if not (15 <= len(can) <= 100):
        return False, f"SMILES_LEN_{len(can)}"

    # Gate 5: heavy atom count
    n_heavy = CalcNumHeavyAtoms(mol)
    if not (10 <= n_heavy <= 50):
        return False, f"HEAVY_ATOMS_{n_heavy}"

    # Gate 6: QED headroom
    try:
        qed_val = QED.qed(mol)
    except Exception:
        return False, "QED_COMPUTE_FAILED"
    if not (0.20 <= qed_val <= 0.80):
        return False, f"QED_OUT_OF_RANGE_{qed_val:.3f}"

    # Gate 7: molecular weight
    mw = Descriptors.MolWt(mol)
    if not (150 <= mw <= 600):
        return False, f"MW_OUT_OF_RANGE_{mw:.1f}"

    # Gate 8: allowed atoms
    if not has_allowed_atoms(mol):
        return False, "FORBIDDEN_ATOMS"

    # Extended Gate 9: SA score (don't want synthetically inaccessible seeds)
    sa = get_sa_score(mol)
    if sa is not None and sa > 7.0:
        return False, f"SA_TOO_HIGH_{sa:.1f}"

    # Extended Gate 10: No formal charges > 2 (unusual chemistry)
    if any(abs(a.GetFormalCharge()) > 2 for a in mol.GetAtoms()):
        return False, "EXTREME_FORMAL_CHARGE"

    return True, "OK"


# ─────────────────────────────────────────────────────────────────────────────
# MISSING FUNCTIONS — added for failure_analysis.py and train_grpo.py compat
# ─────────────────────────────────────────────────────────────────────────────

def has_pains(mol: Chem.Mol) -> bool:
    """Alias for has_pains_alert — required by failure_analysis.py import."""
    return has_pains_alert(mol)


def max_abs_formal_charge(mol: Chem.Mol) -> int:
    """Return the maximum absolute formal charge across all atoms."""
    if mol is None:
        return 0
    return max((abs(a.GetFormalCharge()) for a in mol.GetAtoms()), default=0)


def ring_stats(mol: Chem.Mol) -> Dict[str, Any]:
    """
    Return ring system statistics used by failure_analysis.py bucketing.
    Keys: has_macrocycle (bool), n_aromatic (int), n_rings (int)
    Macrocycle defined as any ring with ≥ 8 atoms.
    """
    if mol is None:
        return {"has_macrocycle": False, "n_aromatic": 0, "n_rings": 0}
    ri           = mol.GetRingInfo()
    ring_sizes   = [len(r) for r in ri.AtomRings()]
    has_macro    = any(s >= 8 for s in ring_sizes)
    n_arom       = CalcNumAromaticRings(mol)
    return {
        "has_macrocycle": has_macro,
        "n_aromatic":     n_arom,
        "n_rings":        len(ring_sizes),
    }