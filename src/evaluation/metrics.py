

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set

import numpy as np
from rdkit import Chem
from rdkit.Chem import QED

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.chemistry.smiles import extract_smiles, canonicalize_smiles
# from src.chemistry.fingerprints import tanimoto_from_mols
from src.chemistry.fingerprints import tanimoto_smiles
from src.chemistry.scaffolds import get_murcko_scaffold, get_murcko_scaffold_from_smiles


@dataclass
class EvalRow:
    """One model completion's outcome."""
    seed_smiles:        str
    seed_qed:           float
    completion_smiles:  Optional[str]    # canonical, None if invalid
    completion_qed:     float
    delta_qed:          float
    tanimoto:           Optional[float]
    in_band:            bool
    valid:              bool
    scaffold:           Optional[str]


@dataclass
class EvalMetrics:
    validity:            float
    mean_delta_qed:      float
    in_band_rate:        float
    success_rate:        float
    mean_tanimoto:       float
    novel_scaffold_rate: float
    n_total:             int
    n_valid:             int

    def as_dict(self) -> dict:
        return {
            "validity":            self.validity,
            "mean_delta_qed":      self.mean_delta_qed,
            "in_band_rate":        self.in_band_rate,
            "success_rate":        self.success_rate,
            "mean_tanimoto":       self.mean_tanimoto,
            "novel_scaffold_rate": self.novel_scaffold_rate,
            "n_total":             self.n_total,
            "n_valid":             self.n_valid,
        }


def compute_metrics(
    rows: List[EvalRow],
    train_scaffolds: Set[str],
) -> EvalMetrics:
    """Aggregate EvalRow records into the 6 benchmark metrics."""
    if not rows:
        return EvalMetrics(0, 0, 0, 0, 0, 0, 0, 0)

    n_total    = len(rows)
    valid_rows = [r for r in rows if r.valid]
    n_valid    = len(valid_rows)
    validity   = n_valid / n_total

    if valid_rows:
        mean_delta  = float(np.mean([r.delta_qed for r in valid_rows]))
        in_band     = sum(r.in_band for r in valid_rows) / n_valid
        tans        = [r.tanimoto for r in valid_rows if r.tanimoto is not None]
        mean_t      = float(np.mean(tans)) if tans else 0.0
        novel_count = sum(
            1 for r in valid_rows
            if r.scaffold and r.scaffold not in train_scaffolds
        )
        novel_rate  = novel_count / n_valid
    else:
        mean_delta = in_band = mean_t = novel_rate = 0.0

    success_count = sum(
        1 for r in rows if r.valid and r.in_band and r.delta_qed > 0
    )

    return EvalMetrics(
        validity=validity,
        mean_delta_qed=mean_delta,
        in_band_rate=in_band,
        success_rate=success_count / n_total,
        mean_tanimoto=mean_t,
        novel_scaffold_rate=novel_rate,
        n_total=n_total,
        n_valid=n_valid,
    )


# ─────────────────────────────────────────────────────────────────────────────
# DICT API  (used by evaluate.py in this project)
# ─────────────────────────────────────────────────────────────────────────────

def score_completion(
    seed_smiles: str,
    completion_text: str,
    training_scaffolds: Optional[Set[str]] = None,
) -> dict:
    """
    Score one raw completion text against one seed SMILES.

    Returns a dict with keys:
        valid, in_band, success, identity,
        sim, delta_qed, qed_seed, qed_gen,
        gen_smiles, seed, gen_scaffold, seed_scaffold,
        novel_scaffold, error
    """
    seed_mol = Chem.MolFromSmiles(seed_smiles)
    if seed_mol is None:
        return {"valid": False, "error": "seed_invalid", "seed": seed_smiles}

    gen_smiles = extract_smiles(completion_text)

    if gen_smiles is None:
        return {
            "valid": False, "error": "no_smiles_extracted",
            "seed": seed_smiles, "completion_raw": completion_text[:80],
        }

    gen_mol = Chem.MolFromSmiles(gen_smiles)
    if gen_mol is None:
        return {"valid": False, "error": "gen_invalid", "seed": seed_smiles,
                "gen_smiles_raw": gen_smiles}

    try:
        Chem.SanitizeMol(gen_mol)
    except Exception:
        return {"valid": False, "error": "sanitization_failed", "seed": seed_smiles}

    if len(Chem.GetMolFrags(gen_mol)) > 1:
        return {"valid": False, "error": "multi_fragment", "seed": seed_smiles}

    gen_can  = Chem.MolToSmiles(gen_mol, canonical=True)
    seed_can = Chem.MolToSmiles(seed_mol, canonical=True)

    qed_seed   = QED.qed(seed_mol)
    qed_gen    = QED.qed(gen_mol)
    delta_qed  = qed_gen - qed_seed

    from src.chemistry.fingerprints import ecfp4, tanimoto
    sim = tanimoto(ecfp4(seed_mol), ecfp4(gen_mol))
    if sim is None:
        return {"valid": False, "error": "fp_failed", "seed": seed_smiles}

    identity      = (gen_can == seed_can)
    in_band       = (0.3 <= sim <= 0.7) and not identity
    success       = in_band and delta_qed > 0

    gen_scaffold  = get_murcko_scaffold(gen_mol)
    seed_scaffold = get_murcko_scaffold(seed_mol)
    novel_scaffold = (
        gen_scaffold is not None
        and gen_scaffold != seed_scaffold
        and (training_scaffolds is None or gen_scaffold not in training_scaffolds)
    )

    return {
        "valid":          True,
        "identity":       identity,
        "in_band":        in_band,
        "success":        success,
        "sim":            sim,
        "delta_qed":      delta_qed,
        "qed_seed":       qed_seed,
        "qed_gen":        qed_gen,
        "gen_smiles":     gen_can,
        "seed":           seed_can,
        "gen_scaffold":   gen_scaffold,
        "seed_scaffold":  seed_scaffold,
        "novel_scaffold": novel_scaffold,
        "error":          None,
    }


def aggregate_metrics(results: List[dict]) -> dict:
    """
    Compute all 6 benchmark metrics from a flat list of scored result dicts.
    Also includes diagnostic extras (std, percentiles, error breakdown).
    """
    n_total = len(results)
    if n_total == 0:
        return {}

    valid   = [r for r in results if r.get("valid", False)]
    n_valid = len(valid)

    metrics: dict = {
        "n_total":  n_total,
        "n_valid":  n_valid,

        # 1. Validity rate (denominator = all completions)
        "validity_rate": n_valid / n_total,

        # 2. Mean ΔQED (valid only)
        "mean_delta_qed": (
            float(np.mean([r["delta_qed"] for r in valid])) if valid else 0.0
        ),

        # 3. In-band rate (valid only)
        "in_band_rate": (
            float(np.mean([r["in_band"] for r in valid])) if valid else 0.0
        ),

        # 4. Composite success rate (all completions denominator)
        "success_rate": sum(r.get("success", False) for r in results) / n_total,

        # 5. Mean Tanimoto (valid only)
        "mean_tanimoto": (
            float(np.mean([r["sim"] for r in valid if r.get("sim") is not None]))
            if valid else 0.0
        ),

        # 6. Novel scaffold rate (valid only)
        "novel_scaffold_rate": (
            float(np.mean([r.get("novel_scaffold", False) for r in valid]))
            if valid else 0.0
        ),
    }

    # Extra diagnostics
    if valid:
        dqeds = [r["delta_qed"] for r in valid]
        sims  = [r["sim"] for r in valid if r.get("sim") is not None]
        metrics.update({
            "delta_qed_std":  float(np.std(dqeds)),
            "delta_qed_p25":  float(np.percentile(dqeds, 25)),
            "delta_qed_p75":  float(np.percentile(dqeds, 75)),
            "tanimoto_std":   float(np.std(sims)) if sims else 0.0,
            "tanimoto_p25":   float(np.percentile(sims, 25)) if sims else 0.0,
            "tanimoto_p75":   float(np.percentile(sims, 75)) if sims else 0.0,
            "identity_rate":  float(np.mean([r.get("identity", False) for r in valid])),
            "n_success":      sum(r.get("success", False) for r in results),
            "mean_qed_gen":   float(np.mean([r["qed_gen"]  for r in valid])),
            "mean_qed_seed":  float(np.mean([r["qed_seed"] for r in valid])),
        })

    # Error breakdown for invalid completions
    invalid = [r for r in results if not r.get("valid", False)]
    if invalid:
        errors: dict = {}
        for r in invalid:
            e = r.get("error", "unknown")
            errors[e] = errors.get(e, 0) + 1
        metrics["error_breakdown"] = errors

    return metrics


def per_seed_metrics(seed_results: Dict[str, List[dict]]) -> Dict[str, dict]:
    """Compute aggregate_metrics per seed for a detailed per-seed breakdown."""
    return {seed: aggregate_metrics(results)
            for seed, results in seed_results.items()}


METRICS_TABLE_HEADER = (
    "| Model                     "
    "| Validity "
    "| Mean ΔQED "
    "| In-Band "
    "| Success "
    "| Mean Tan "
    "| Novel Scaffold |\n"
    "|---------------------------|"
    "----------|"
    "-----------|"
    "---------|"
    "---------|"
    "----------|"
    "----------------|"
)


def format_metrics_table(metrics: dict, label: str = "Model") -> str:
    """Format a metrics dict as one markdown table row."""
    # Accept both dict API keys and EvalMetrics.as_dict() keys
    def _get(key, alt=None, scale=1.0):
        v = metrics.get(key, metrics.get(alt, 0.0))
        return (v or 0.0) * scale

    return (
        f"| {label:<25} "
        f"| {_get('validity_rate', 'validity') * 100:5.1f}% "
        f"| {_get('mean_delta_qed'):+.4f}  "
        f"| {_get('in_band_rate') * 100:5.1f}% "
        f"| {_get('success_rate') * 100:5.1f}% "
        f"| {_get('mean_tanimoto'):6.4f} "
        f"| {_get('novel_scaffold_rate') * 100:6.1f}%       |"
    )