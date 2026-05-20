
from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
import random
import sys
from copy import deepcopy
from typing import Iterable, List, Optional

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from tqdm import tqdm

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.chemistry.cot_traces import synthesize_cot  # noqa: E402
from src.chemistry.fingerprints import tanimoto_smiles  # noqa: E402
from src.chemistry.filters import qed_score  # noqa: E402
from src.chemistry.smiles import canonicalize_or_none, is_valid_smiles  # noqa: E402

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Transformation helpers
# ---------------------------------------------------------------------------
def _safe_smiles(mol: Chem.Mol) -> Optional[str]:
    """Canonicalize a Mol if it survives sanitization."""
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return None


def _atom_substitute(mol: Chem.Mol, frm: str, to: str,
                     aromatic_only: bool = False) -> List[str]:
    """Replace one atom of type `frm` with `to`. Returns unique canonical SMILES."""
    out: List[str] = []
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != frm:
            continue
        if aromatic_only and not atom.GetIsAromatic():
            continue
        m = Chem.RWMol(mol)
        a = m.GetAtomWithIdx(atom.GetIdx())
        a.SetAtomicNum(Chem.Atom(to).GetAtomicNum())
        a.SetIsAromatic(atom.GetIsAromatic())
        smi = _safe_smiles(m.GetMol())
        if smi and smi not in out:
            out.append(smi)
    return out


def _add_substituent(mol: Chem.Mol, smarts: str = "[cH]",
                     group: str = "F") -> List[str]:
    """Add a group at H positions matching SMARTS (default: aromatic CH)."""
    out: List[str] = []
    patt = Chem.MolFromSmarts(smarts)
    if patt is None:
        return out
    matches = mol.GetSubstructMatches(patt)
    for (idx,) in matches:
        try:
            m = Chem.RWMol(mol)
            new_atom = Chem.Atom(group)
            ni = m.AddAtom(new_atom)
            m.AddBond(idx, ni, Chem.BondType.SINGLE)
            smi = _safe_smiles(m.GetMol())
            if smi and smi not in out:
                out.append(smi)
        except Exception:
            continue
    return out


def _halogen_swap(mol: Chem.Mol) -> List[str]:
    """Swap each halogen in turn to another halogen."""
    out: List[str] = []
    halogens = ["F", "Cl", "Br", "I"]
    for atom in mol.GetAtoms():
        if atom.GetSymbol() not in halogens:
            continue
        for other in halogens:
            if other == atom.GetSymbol():
                continue
            m = Chem.RWMol(mol)
            m.GetAtomWithIdx(atom.GetIdx()).SetAtomicNum(
                Chem.Atom(other).GetAtomicNum())
            smi = _safe_smiles(m.GetMol())
            if smi and smi not in out:
                out.append(smi)
    return out


def _remove_terminal_atom(mol: Chem.Mol) -> List[str]:
    """Drop one terminal (degree-1) heavy atom."""
    out: List[str] = []
    for atom in mol.GetAtoms():
        if atom.GetDegree() != 1:
            continue
        if atom.GetIsAromatic():
            continue  # skip aromatic ring atoms — would break rings
        m = Chem.RWMol(mol)
        m.RemoveAtom(atom.GetIdx())
        smi = _safe_smiles(m.GetMol())
        if smi and smi not in out:
            out.append(smi)
    return out


def _randomized_smiles(mol: Chem.Mol, n: int = 3,
                       rng: Optional[random.Random] = None) -> List[str]:
    """Generate randomized (non-canonical) SMILES of the same molecule."""
    rng = rng or random.Random(0)
    out: List[str] = []
    for _ in range(n):
        try:
            smi = Chem.MolToSmiles(mol, canonical=False, doRandom=True,
                                   isomericSmiles=True)
            # We CANONICALIZE before comparing — randomized SMILES of same molecule
            # collapse to the same string. So this transformation is only useful
            # for SMILES augmentation in the LM (not chemical diversity).
            can = canonicalize_or_none(smi)
            if can and can not in out:
                out.append(can)
        except Exception:
            continue
    return out


# ---------------------------------------------------------------------------
# Main variant generation
# ---------------------------------------------------------------------------
def generate_candidates(seed_smiles: str,
                        rng: Optional[random.Random] = None) -> List[str]:
    """Apply all 8 transformation classes; return a unique candidate list."""
    rng = rng or random.Random(0)
    mol = Chem.MolFromSmiles(seed_smiles)
    if mol is None:
        return []

    out: set = set()

    # Atom substitutions in rings
    for frm, to in [("C", "N"), ("C", "O"), ("N", "C")]:
        out.update(_atom_substitute(mol, frm, to, aromatic_only=True))

    # Aliphatic C->N substitution
    out.update(_atom_substitute(mol, "C", "N", aromatic_only=False))

    # H->F aromatic
    out.update(_add_substituent(mol, "[cH]", "F"))
    # H->OH aromatic
    out.update(_add_substituent(mol, "[cH]", "O"))

    # Halogen swaps
    out.update(_halogen_swap(mol))

    # Substituent trimming
    out.update(_remove_terminal_atom(mol))

    # Randomized SMILES augmentation (string-level, same molecule)
    out.update(_randomized_smiles(mol, n=2, rng=rng))

    # Deduplicate against seed canonical
    seed_can = canonicalize_or_none(seed_smiles) or seed_smiles
    return [s for s in out if s and s != seed_can]


def score_variant(seed_smiles: str, var_smiles: str) -> Optional[dict]:
    """Apply SFT acceptance filter and compute S_SFT score (§5.2)."""
    if not is_valid_smiles(var_smiles):
        return None
    seed_mol = Chem.MolFromSmiles(seed_smiles)
    var_mol = Chem.MolFromSmiles(var_smiles)
    if seed_mol is None or var_mol is None:
        return None

    q_seed = qed_score(seed_mol)
    q_var = qed_score(var_mol)
    delta = q_var - q_seed
    if delta <= 0:
        return None

    t = tanimoto_smiles(seed_smiles, var_smiles)
    if t is None or not (0.3 <= t <= 0.7):
        return None

    s_sft = delta + 0.1 * max(0.0, 1.0 - abs(t - 0.5) / 0.2)
    return {
        "seed_smiles": seed_smiles,
        "variant_smiles": var_smiles,
        "qed_seed": q_seed,
        "qed_variant": q_var,
        "delta_qed": delta,
        "tanimoto": t,
        "s_sft": s_sft,
    }


def variants_for_seed(seed_smiles: str, *, top_min: int = 3, top_max: int = 5,
                      rng: Optional[random.Random] = None) -> List[dict]:
    """Generate, score, and keep the top 3–5 variants for one seed."""
    cands = generate_candidates(seed_smiles, rng=rng)
    scored = []
    for c in cands:
        s = score_variant(seed_smiles, c)
        if s is not None:
            scored.append(s)
    scored.sort(key=lambda d: -d["s_sft"])
    keep = scored[:top_max]
    # If too few, fall back to whatever we have (>= 1)
    return keep if len(keep) >= 1 else []


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="data/processed/seeds_train.csv")
    ap.add_argument("--out", default="data/processed/sft_variants.jsonl")
    ap.add_argument("--top-min", type=int, default=3)
    ap.add_argument("--top-max", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.seeds)
    logger.info("Generating variants for %d seeds ...", len(df))

    rng = random.Random(args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    n_written = 0
    n_no_variants = 0
    with open(args.out, "w") as fout:
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Variants"):
            seed = row["smiles"]
            vlist = variants_for_seed(seed, top_min=args.top_min,
                                      top_max=args.top_max, rng=rng)
            if not vlist:
                n_no_variants += 1
                continue
            for v in vlist:
                v["cot_trace"] = synthesize_cot(
                    v["seed_smiles"], v["variant_smiles"],
                    tanimoto=v["tanimoto"],
                )
                fout.write(json.dumps(v) + "\n")
                n_written += 1

    logger.info("Wrote %d variants (no-variant seeds: %d) -> %s",
                n_written, n_no_variants, args.out)


if __name__ == "__main__":
    main()
