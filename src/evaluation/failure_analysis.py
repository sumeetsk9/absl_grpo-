

from __future__ import annotations

import json
import logging
import os
from collections import Counter
from typing import Any, Dict, List, Optional

from rdkit import Chem
from rdkit.Chem import FilterCatalog

logger = logging.getLogger(__name__)

# ── PAINS catalog (built once at import) ─────────────────────────────────────
_PAINS_PARAMS = FilterCatalog.FilterCatalogParams()
_PAINS_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_PAINS_CAT = FilterCatalog.FilterCatalog(_PAINS_PARAMS)


def _has_pains(mol: Chem.Mol) -> bool:
    return _PAINS_CAT.HasMatch(mol)


def _max_abs_formal_charge(mol: Chem.Mol) -> int:
    return max((abs(a.GetFormalCharge()) for a in mol.GetAtoms()), default=0)


def _has_macrocycle(mol: Chem.Mol) -> bool:
    ri = mol.GetRingInfo()
    return any(len(ring) >= 8 for ring in ri.AtomRings())


# ─────────────────────────────────────────────────────────────────────────────
# BUCKETING — works with plain dict or EvalRow-like object
# ─────────────────────────────────────────────────────────────────────────────

def _get(row: Any, key: str, default=None):
    """Unified field access for both dicts and dataclass instances."""
    if isinstance(row, dict):
        return row.get(key, default)
    return getattr(row, key, default)


def bucket_row(row: Any) -> str:
    """
    Classify one completion result (dict or EvalRow) into a failure bucket.
    Returns the bucket name as a string.
    """
    valid          = _get(row, "valid", False)
    completion_smi = _get(row, "completion_smiles") or _get(row, "gen_smiles")
    tanimoto       = _get(row, "tanimoto") or _get(row, "sim")
    delta_qed      = _get(row, "delta_qed", 0.0)
    in_band        = _get(row, "in_band", False)

    # ── Layer 1: hard invalidity ──────────────────────────────────────────
    if not valid or completion_smi is None:
        return "invalid_smiles"

    if tanimoto is None:
        return "invalid_smiles"

    if tanimoto >= 0.9999:
        return "identity"

    # Re-parse mol for chemistry checks (fast — mol already validated upstream)
    mol = Chem.MolFromSmiles(completion_smi)
    if mol is None:
        return "invalid_smiles"

    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return "invalid_smiles"

    if len(Chem.GetMolFrags(mol)) > 1:
        return "multi_fragment"

    # ── Layer 2: medicinal chemistry alerts ───────────────────────────────
    if _has_pains(mol):
        return "pains_alert"

    if _max_abs_formal_charge(mol) > 1:
        return "extreme_charge"

    if _has_macrocycle(mol):
        return "macrocycle"

    # ── Layer 3: similarity failures ─────────────────────────────────────
    if tanimoto > 0.7:
        return "over_similar"

    if tanimoto < 0.3:
        return "under_similar"

    # ── Layer 4: in-band QED failures ────────────────────────────────────
    if delta_qed <= 0:
        if delta_qed < -0.05:
            return "in_band_negative_q"
        return "delta_qed_neutral"

    return "success"


# ─────────────────────────────────────────────────────────────────────────────
# DICT API  — used by evaluate.py (this project)
# ─────────────────────────────────────────────────────────────────────────────

CATEGORY_DESCRIPTIONS = {
    "success":            "Valid, in-band [0.3–0.7], ΔQED > 0",
    "invalid_smiles":     "Could not parse or sanitize as SMILES",
    "identity":           "Generated molecule identical to seed",
    "multi_fragment":     "Output contains multiple fragments",
    "pains_alert":        "PAINS structural alert matched",
    "extreme_charge":     "|formal charge| > 1",
    "macrocycle":         "Ring size ≥ 8",
    "over_similar":       "Tanimoto > 0.7 (cosmetic copy)",
    "under_similar":      "Tanimoto < 0.3 (generic template / far drift)",
    "in_band_negative_q": "In-band but ΔQED < −0.05",
    "delta_qed_neutral":  "In-band but ΔQED ≤ 0",
}

ORDERED_BUCKETS = [
    "success", "invalid_smiles", "identity", "multi_fragment",
    "pains_alert", "extreme_charge", "macrocycle",
    "over_similar", "under_similar", "in_band_negative_q", "delta_qed_neutral",
]


def build_failure_report(
    results: List[Any],
    n_examples: int = 5,
) -> dict:
    """
    Build a structured failure report from a list of scored result dicts
    (or EvalRow instances).

    Returns:
        {
          "n_total": int,
          "categories": {
              "bucket_name": {
                  "description": str,
                  "count": int,
                  "rate": float,
                  "examples": [...]
              }
          }
        }
    """
    n_total = len(results)
    bucketed: Dict[str, List[Any]] = {b: [] for b in ORDERED_BUCKETS}

    for r in results:
        b = bucket_row(r)
        bucketed.setdefault(b, []).append(r)

    report: dict = {"n_total": n_total, "categories": {}}

    for bucket in ORDERED_BUCKETS:
        items = bucketed.get(bucket, [])
        count = len(items)
        rate  = count / n_total if n_total > 0 else 0.0

        # Collect diverse examples (different seeds)
        seen_seeds: set = set()
        examples: list  = []
        for item in items:
            seed = _get(item, "seed") or _get(item, "seed_smiles", "")
            if seed not in seen_seeds:
                seen_seeds.add(seed)
                examples.append(_format_example(item, bucket))
            if len(examples) >= n_examples:
                break

        report["categories"][bucket] = {
            "description": CATEGORY_DESCRIPTIONS.get(bucket, bucket),
            "count":       count,
            "rate":        rate,
            "examples":    examples,
        }

    return report


def _format_example(row: Any, bucket: str) -> dict:
    """Format one result as a human-readable example dict."""
    return {
        "bucket":    bucket,
        "seed":      _get(row, "seed") or _get(row, "seed_smiles", "N/A"),
        "generated": _get(row, "gen_smiles") or _get(row, "completion_smiles", "N/A"),
        "sim":       _get(row, "sim") or _get(row, "tanimoto"),
        "delta_qed": _get(row, "delta_qed"),
        "qed_seed":  _get(row, "qed_seed") or _get(row, "seed_qed"),
        "qed_gen":   _get(row, "qed_gen")  or _get(row, "completion_qed"),
    }


def print_failure_report(report: dict) -> None:
    """Pretty-print failure report to stdout."""
    print(f"\n{'='*70}")
    print("FAILURE ANALYSIS REPORT")
    print("="*70)
    print(f"Total completions: {report['n_total']}\n")

    for bucket in ORDERED_BUCKETS:
        data = report["categories"].get(bucket, {})
        if not data:
            continue
        bar_len = int(data["rate"] * 40)
        bar     = "█" * bar_len + "░" * (40 - bar_len)
        print(f"  {bucket:<22} {data['count']:4d} ({data['rate']*100:5.1f}%) |{bar}|")

    print()
    for bucket in ORDERED_BUCKETS:
        data = report["categories"].get(bucket, {})
        if bucket == "success" or not data.get("examples"):
            continue
        if data["count"] == 0:
            continue
        print(f"\n{'─'*60}")
        print(f"FAILURE: {bucket.upper()}")
        print(f"  {data['description']}")
        print(f"  Count: {data['count']} ({data['rate']*100:.1f}%)")
        for i, ex in enumerate(data["examples"], 1):
            print(f"  [{i}] Seed:      {str(ex.get('seed', 'N/A'))[:60]}")
            print(f"       Generated: {str(ex.get('generated', 'N/A'))[:60]}")
            if ex.get("sim") is not None:
                print(f"       Sim={ex['sim']:.3f}  ΔQED={ex.get('delta_qed', 'N/A')}")
        print()


def save_failure_report(report: dict, path: str) -> None:
    """Save failure report to JSON."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info("Failure report saved → %s", path)


# ─────────────────────────────────────────────────────────────────────────────
# JSONL API  — used by the external evaluate.py (EvalRow dataclass)
# ─────────────────────────────────────────────────────────────────────────────

def write_failures(rows: List[Any], out_path: str) -> Dict[str, int]:
    """
    Write per-row JSONL (with bucket label) and return bucket counts.
    Compatible with both plain dicts and EvalRow dataclass instances.
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    counts: Counter = Counter()

    with open(out_path, "w") as f:
        for r in rows:
            b = bucket_row(r)
            counts[b] += 1
            # Serialise to dict — handle both dicts and dataclasses
            if isinstance(r, dict):
                row_dict = dict(r)
            else:
                try:
                    from dataclasses import asdict
                    row_dict = asdict(r)
                except Exception:
                    row_dict = {k: getattr(r, k, None) for k in
                                ["seed_smiles", "completion_smiles", "delta_qed",
                                 "tanimoto", "in_band", "valid", "scaffold"]}
            row_dict["bucket"] = b
            f.write(json.dumps(row_dict, default=str) + "\n")

    logger.info("Wrote %d rows → %s", len(rows), out_path)
    return dict(counts)