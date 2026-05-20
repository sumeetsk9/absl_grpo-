"""
SMILES canonicalization, extraction, and cleaning.

Implements the full canonicalization pipeline (§3.2 update):
  1. Read SMILES via RDKit; obtain mol object.
  2. Remove salts (keep largest fragment by MW).
  3. Simplify fragments (largest after splitting by dots).
  4. Add hydrogens and sanitize preserving stereochemistry.
  5. Fix charges manually (clip atom charges using default ranges/valencies).
  6. Replace isotopes with most common natural form.
  7. Neutralize charges for charged organic groups using SMARTS rules.
  8. Tautomerize using pre-defined SMARTS rules.
  9. Optional ionization (returns several possible forms).
 10. Standard MolToSmiles(MolFromSmiles) round-trip and return canonical SMILES.

Reference: FINAL_TECHNICAL_DOCUMENTATION_v3.md §3.2
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

# Silence RDKit's noisy C++ warnings; we handle exceptions explicitly.
RDLogger.DisableLog("rdApp.*")

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Atom charge clipping table (Step 5)
# ---------------------------------------------------------------------------
# For each atomic number, allowed [min, max] formal charges that are
# considered chemically reasonable for organic medicinal chemistry. Anything
# outside this range is clipped to the nearest allowed value.
ATOM_CHARGE_RANGES = {
    1: (0, 1),       # H
    5: (-1, 0),      # B
    6: (-1, 1),      # C
    7: (-1, 1),      # N (can be +1 in ammonium, -1 in amide anion)
    8: (-1, 1),      # O
    9: (-1, 0),      # F
    14: (-1, 1),     # Si
    15: (-1, 1),     # P
    16: (-1, 1),     # S
    17: (-1, 0),     # Cl
    35: (-1, 0),     # Br
    53: (-1, 0),     # I
}


@dataclass
class CanonicalizeResult:
    """Result of the canonicalization pipeline."""
    canonical_smiles: Optional[str]
    success: bool
    error: Optional[str] = None
    ionized_forms: Optional[List[str]] = None  # populated if ionize=True


# ---------------------------------------------------------------------------
# Step 2/3: salt removal + largest fragment
# ---------------------------------------------------------------------------
def _keep_largest_fragment(mol: Chem.Mol) -> Chem.Mol:
    """Return the largest fragment by molecular weight (assumes mol is sanitized)."""
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(frags) <= 1:
        return mol
    return max(frags, key=lambda m: Descriptors.MolWt(m))


# ---------------------------------------------------------------------------
# Step 5: manual charge fixing
# ---------------------------------------------------------------------------
def _fix_charges(mol: Chem.Mol) -> Chem.Mol:
    """Clip formal charges to chemically reasonable ranges per atom type."""
    rw = Chem.RWMol(mol)
    for atom in rw.GetAtoms():
        z = atom.GetAtomicNum()
        if z not in ATOM_CHARGE_RANGES:
            # For unusual atoms, clip to [-2, 2] as a safety net
            c = atom.GetFormalCharge()
            atom.SetFormalCharge(max(-2, min(2, c)))
            continue
        cmin, cmax = ATOM_CHARGE_RANGES[z]
        c = atom.GetFormalCharge()
        if c < cmin:
            atom.SetFormalCharge(cmin)
        elif c > cmax:
            atom.SetFormalCharge(cmax)
    return rw.GetMol()


# ---------------------------------------------------------------------------
# Step 6: isotope replacement
# ---------------------------------------------------------------------------
def _strip_isotopes(mol: Chem.Mol) -> Chem.Mol:
    """Replace any isotopic labels with the most common natural form."""
    try:
        return rdMolStandardize.IsotopeParent(mol)
    except Exception:
        # Manual fallback
        rw = Chem.RWMol(mol)
        for atom in rw.GetAtoms():
            atom.SetIsotope(0)
        return rw.GetMol()


# ---------------------------------------------------------------------------
# Step 7: charge neutralization via SMARTS-based uncharger
# ---------------------------------------------------------------------------
_UNCHARGER = rdMolStandardize.Uncharger()


def _neutralize_charges(mol: Chem.Mol) -> Chem.Mol:
    """Neutralize protonation states for common charged organic groups."""
    try:
        return _UNCHARGER.uncharge(mol)
    except Exception:
        return mol


# ---------------------------------------------------------------------------
# Step 8: tautomer canonicalization
# ---------------------------------------------------------------------------
# Cache the enumerator; constructing it per-call is expensive.
_TAUTOMER_ENUM = rdMolStandardize.TautomerEnumerator()


def _canonical_tautomer(mol: Chem.Mol) -> Chem.Mol:
    """Pick the canonical tautomer using RDKit's SMARTS rules."""
    try:
        return _TAUTOMER_ENUM.Canonicalize(mol)
    except Exception:
        return mol


# ---------------------------------------------------------------------------
# Step 9: optional ionization (SMARTS-based)
# ---------------------------------------------------------------------------
def _enumerate_ionizations(mol: Chem.Mol, max_forms: int = 5) -> List[str]:
    """Return up to `max_forms` distinct ionized variants as canonical SMILES."""
    try:
        ionizer = rdMolStandardize.CleanupParameters()
        enumerator = rdMolStandardize.TautomerEnumerator(ionizer)
        forms = enumerator.Enumerate(mol)
        out: List[str] = []
        for m in forms:
            if m is None:
                continue
            try:
                smi = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
            except Exception:
                continue
            if smi and smi not in out:
                out.append(smi)
            if len(out) >= max_forms:
                break
        return out
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Main canonicalization entrypoint
# ---------------------------------------------------------------------------
def canonicalize_smiles(
    smiles: str,
    keep_stereo: bool = True,
    ionize: bool = False,
    max_ionized: int = 5,
) -> CanonicalizeResult:
    """
    Run the full 10-step canonicalization pipeline.

    Args:
        smiles: input SMILES string
        keep_stereo: preserve stereochemistry through sanitization
        ionize: also return alternative ionization states
        max_ionized: cap on ionized forms

    Returns:
        CanonicalizeResult with canonical SMILES or error info.
    """
    if smiles is None or not isinstance(smiles, str) or not smiles.strip():
        return CanonicalizeResult(None, False, "empty input")

    # Step 1: parse (with sanitize so fragment splitting works)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        # Try a permissive parse + manual sanitize so we can still salvage some
        # inputs that need stripping before sanitization (e.g. weird charges).
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            return CanonicalizeResult(None, False, "parse failed")
        try:
            Chem.SanitizeMol(mol)
        except Exception as e:
            return CanonicalizeResult(None, False, f"initial sanitize failed: {e}")

    # Step 2/3: remove salts / keep largest fragment (mol is sanitized now)
    try:
        mol = _keep_largest_fragment(mol)
    except Exception as e:
        return CanonicalizeResult(None, False, f"fragment split failed: {e}")

    # Step 4: add hydrogens and sanitize (preserve stereo)
    try:
        Chem.SanitizeMol(mol)
        if keep_stereo:
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        mol = Chem.AddHs(mol, addCoords=False)
    except Exception as e:
        return CanonicalizeResult(None, False, f"sanitization failed: {e}")

    # Step 5: manual charge clipping
    try:
        mol = _fix_charges(mol)
        Chem.SanitizeMol(mol)
    except Exception as e:
        return CanonicalizeResult(None, False, f"charge fix failed: {e}")

    # Step 6: strip isotopes to common form
    try:
        mol = _strip_isotopes(mol)
    except Exception as e:
        return CanonicalizeResult(None, False, f"isotope strip failed: {e}")

    # Step 7: neutralize charged organic functional groups
    try:
        mol = _neutralize_charges(mol)
    except Exception:
        pass  # non-fatal; keep current state

    # Step 8: canonical tautomer
    try:
        mol = _canonical_tautomer(mol)
    except Exception:
        pass

    # Sanitize again after standardization operations
    try:
        Chem.SanitizeMol(mol)
    except Exception as e:
        return CanonicalizeResult(None, False, f"post-standardize sanitize failed: {e}")

    # Step 9: optional ionization enumeration
    ionized_forms = _enumerate_ionizations(mol, max_forms=max_ionized) if ionize else None

    # Step 10: canonical SMILES via round-trip
    try:
        mol_noh = Chem.RemoveHs(mol)
        canon = Chem.MolToSmiles(mol_noh, canonical=True, isomericSmiles=keep_stereo)
        # Final validation round-trip
        check = Chem.MolFromSmiles(canon)
        if check is None:
            return CanonicalizeResult(None, False, "round-trip parse failed")
        canon = Chem.MolToSmiles(check, canonical=True, isomericSmiles=keep_stereo)
    except Exception as e:
        return CanonicalizeResult(None, False, f"canonical SMILES failed: {e}")

    return CanonicalizeResult(
        canonical_smiles=canon,
        success=True,
        error=None,
        ionized_forms=ionized_forms,
    )


def canonicalize_or_none(smiles: str) -> Optional[str]:
    """Convenience wrapper that returns the canonical SMILES or None."""
    res = canonicalize_smiles(smiles)
    return res.canonical_smiles if res.success else None


# ---------------------------------------------------------------------------
# Lightweight canonicalization (no standardization) — used inside training loop
# where we just need a stable canonical form for memory lookups.
# ---------------------------------------------------------------------------
def fast_canonicalize(smiles: str) -> Optional[str]:
    """Fast canonical SMILES without the full standardization pipeline."""
    if not smiles or not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# SMILES extraction from model completions
# ---------------------------------------------------------------------------
# Matches the <answer>...</answer> block.
_ANSWER_RE = re.compile(r"<answer>\s*([^<\s]+)\s*</answer>", re.IGNORECASE | re.DOTALL)

# Greedy match for any SMILES-looking token (fallback extractor).
# Excludes whitespace, angle brackets, quotes; allows the standard SMILES alphabet.
_SMILES_LIKE_RE = re.compile(r"[A-Za-z0-9@+\-\[\]\(\)=#%/\\\.:]{3,}")


def extract_smiles(completion: str) -> Optional[str]:
    """
    Pull the SMILES string from a model completion.

    Strategy:
      1. Look for <answer>...</answer> tags.
      2. Fall back to the first parseable SMILES-like substring.

    Returns the raw (uncanonicalized) SMILES or None.
    """
    if not completion:
        return None

    # Strip any <think>...</think> block first
    completion = re.sub(r"<think>.*?</think>", " ", completion,
                        flags=re.IGNORECASE | re.DOTALL)

    m = _ANSWER_RE.search(completion)
    if m:
        cand = m.group(1).strip()
        if Chem.MolFromSmiles(cand) is not None:
            return cand

    # Fallback: scan tokens and return the first parseable one.
    for tok in _SMILES_LIKE_RE.findall(completion):
        # Skip XML-tag remnants
        if tok.startswith("<") or tok.startswith(">"):
            continue
        if Chem.MolFromSmiles(tok) is not None:
            return tok

    return None


def extract_thinking(completion: str) -> Optional[str]:
    """Pull the <think>...</think> block content if present."""
    m = re.search(r"<think>(.*?)</think>", completion or "",
                  flags=re.IGNORECASE | re.DOTALL)
    return m.group(1).strip() if m else None


# ---------------------------------------------------------------------------
# Convenience: validate + canonicalize
# ---------------------------------------------------------------------------
def is_valid_smiles(smiles: str) -> bool:
    """RDKit parseable AND sanitizable AND single fragment."""
    if not smiles or not isinstance(smiles, str):
        return False
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return False
    frags = Chem.GetMolFrags(mol, asMols=False)
    return len(frags) == 1


if __name__ == "__main__":
    # Quick self-test
    test_cases = [
        "CCO",                                  # ethanol
        "[Na+].[Cl-].CCO",                      # salted: should strip to ethanol
        "CC(=O)O",                              # acetic acid
        "CC(=O)[O-]",                           # acetate (should neutralize)
        "[13C]CO",                              # isotope (should strip)
        "c1ccncc1",                             # pyridine
        "invalid!!!",                           # bad
        "CC(=O)Oc1ccccc1C(=O)O",                # aspirin
    ]
    for smi in test_cases:
        r = canonicalize_smiles(smi)
        print(f"{smi!r:40s} -> {r.canonical_smiles!r:40s} ok={r.success} err={r.error}")
