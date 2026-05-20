# """
# Full verifiable reward function for GRPO molecular optimization.

# Reference: FINAL_TECHNICAL_DOCUMENTATION_v3.md §8, §14.2.

# Two reward variants are exposed:

#   * `full_reward`        — ABLS-Mol condition (§14.2). Includes all augmentations:
#                             asymmetric similarity penalty, RTRL, PAINS, charge,
#                             ring sanity, medicinal edit prior, metadynamics repeat.

#   * `plain_reward`       — Plain GRPO baseline condition (§18.1). Symmetric
#                             quadratic similarity penalty; only base + ΔQED +
#                             in-band + SA + length + RTRL (no metadynamics, no
#                             PAINS, no charge, no ring, no edit prior).

# Both share the same hard-gate layer:

#     invalid SMILES         -> -1.0
#     multi-fragment         -> -1.0
#     sanitization failure   -> -1.0
#     identity (canon(m')==canon(m)) -> -0.5
# """

# from __future__ import annotations

# from dataclasses import dataclass, field
# from typing import Dict, List, Optional, Set, Tuple

# from rdkit import Chem
# from rdkit.Chem import AllChem, Descriptors, Lipinski

# from src.chemistry import filters as F
# from src.chemistry.fingerprints import tanimoto_smiles, tanimoto_cached
# from src.chemistry.rtrl import round_trip_consistency
# from src.chemistry.scaffolds import murcko_scaffold_smiles
# from src.chemistry.smiles import fast_canonicalize


# # ---------------------------------------------------------------------------
# # Default reward weight container — exact values from §8.6 / §19.6
# # ---------------------------------------------------------------------------
# @dataclass
# class RewardWeights:
#     w_base: float = 0.05
#     w_delta_q: float = 2.0
#     w_band: float = 0.5
#     w_sim: float = 1.0
#     w_sa: float = 0.10
#     w_len: float = 0.05
#     w_rt: float = 0.30
#     w_pains: float = 0.25
#     w_charge: float = 0.15
#     w_ring: float = 0.10
#     w_edit: float = 0.10
#     w_repeat: float = 1.0

#     # Asymmetric similarity penalty coefficients (§11.2)
#     alpha_low: float = 18.0
#     alpha_high: float = 10.0
#     # Symmetric quadratic alpha (§10) for plain baseline
#     alpha_sym: float = 10.0

#     # Metadynamics
#     lambda_smiles: float = 0.25
#     lambda_scaffold: float = 0.10

#     # Hard gates
#     invalid_penalty: float = -1.0
#     identity_penalty: float = -0.5


# # ---------------------------------------------------------------------------
# # Penalty helpers
# # ---------------------------------------------------------------------------
# def asymmetric_sim_penalty(s: float, alpha_low: float = 18.0, alpha_high: float = 10.0) -> float:
#     """P_asym(s) = α_low·max(0, 0.3-s)² + α_high·max(0, s-0.7)²  (§11.2)."""
#     d_low = max(0.0, 0.3 - s)
#     d_high = max(0.0, s - 0.7)
#     return alpha_low * d_low * d_low + alpha_high * d_high * d_high


# def symmetric_sim_penalty(s: float, alpha: float = 10.0) -> float:
#     """Symmetric quadratic penalty for plain GRPO baseline (§10)."""
#     if s < 0.3:
#         d = 0.3 - s
#     elif s > 0.7:
#         d = s - 0.7
#     else:
#         return 0.0
#     return alpha * d * d


# def sa_penalty(sa: float) -> float:
#     """P_SA = max(0, SA - 6) / 4  (§8.3)."""
#     return max(0.0, sa - 6.0) / 4.0


# def length_penalty(seed_smiles: str, variant_smiles: str) -> float:
#     """P_len = max(0, |Δlen|/|seed| - 0.5)  (§8.3)."""
#     if not seed_smiles or not variant_smiles:
#         return 0.0
#     seed_can = fast_canonicalize(seed_smiles) or seed_smiles
#     var_can = fast_canonicalize(variant_smiles) or variant_smiles
#     if len(seed_can) == 0:
#         return 0.0
#     ratio = abs(len(var_can) - len(seed_can)) / len(seed_can)
#     return max(0.0, ratio - 0.5)


# def formal_charge_penalty(mol: Chem.Mol) -> float:
#     """Indicator: any atom with |charge| > 1  (§8.5)."""
#     if mol is None:
#         return 0.0
#     return 1.0 if F.max_abs_formal_charge(mol) > 1 else 0.0


# def ring_penalty(seed_mol: Chem.Mol, var_mol: Chem.Mol) -> float:
#     """
#     P_ring = 0.15·1[macrocycle] + 0.10·1[|Δarom| > 2] + 0.10·1[|Δring| > 2]  (§8.5).
#     """
#     if var_mol is None or seed_mol is None:
#         return 0.0
#     s = F.ring_stats(seed_mol)
#     v = F.ring_stats(var_mol)
#     p = 0.0
#     if v["has_macrocycle"]:
#         p += 0.15
#     if abs(v["n_aromatic_rings"] - s["n_aromatic_rings"]) > 2:
#         p += 0.10
#     if abs(v["n_rings"] - s["n_rings"]) > 2:
#         p += 0.10
#     return p


# # ---------------------------------------------------------------------------
# # Medicinal chemistry edit detector — §8.5
# # A coarse heuristic: detect "recognized" small edits like aromatic C→N,
# # H→F aromatic substitution, methyl/chloro swaps, etc.
# # ---------------------------------------------------------------------------
# _AROM_N_SMARTS = Chem.MolFromSmarts("[n]")
# _FLUORO_AROM_SMARTS = Chem.MolFromSmarts("c[F]")


# def medicinal_edit_indicator(seed_mol: Chem.Mol, var_mol: Chem.Mol) -> float:
#     """
#     Returns 0.1 if a recognized medicinal edit is detected, else 0.0.

#     Heuristics (intentionally coarse — the goal is to provide a small shaping
#     signal toward drug-design-like edits, not to enforce specific patterns):

#       * aromatic C -> N replacement (increase in aromatic-N count, small ΔHA)
#       * H -> F aromatic substitution (gain of c-F, no big HA jump)
#       * methyl <-> chloro swap (HA roughly preserved, halogen count change)
#       * small alkyl trimming / addition (small ΔHA <= 3)
#       * HBD/HBA balancing edit (HBD count change but heavy atom count similar)
#     """
#     if seed_mol is None or var_mol is None:
#         return 0.0

#     try:
#         ha_seed = seed_mol.GetNumHeavyAtoms()
#         ha_var = var_mol.GetNumHeavyAtoms()
#         if abs(ha_var - ha_seed) > 5:
#             return 0.0  # too big to be a "single recognized edit"

#         # aromatic-N count change
#         n_arom_n_seed = len(seed_mol.GetSubstructMatches(_AROM_N_SMARTS))
#         n_arom_n_var = len(var_mol.GetSubstructMatches(_AROM_N_SMARTS))
#         if n_arom_n_var > n_arom_n_seed and abs(ha_var - ha_seed) <= 1:
#             return 0.1  # aromatic C->N

#         # aromatic fluorine gain
#         n_arf_seed = len(seed_mol.GetSubstructMatches(_FLUORO_AROM_SMARTS))
#         n_arf_var = len(var_mol.GetSubstructMatches(_FLUORO_AROM_SMARTS))
#         if n_arf_var > n_arf_seed and abs(ha_var - ha_seed) <= 1:
#             return 0.1  # H->F aromatic

#         # halogen swap (methyl <-> chloro)
#         if abs(ha_var - ha_seed) <= 1:
#             seed_cl = sum(1 for a in seed_mol.GetAtoms() if a.GetSymbol() == "Cl")
#             var_cl = sum(1 for a in var_mol.GetAtoms() if a.GetSymbol() == "Cl")
#             if seed_cl != var_cl:
#                 return 0.1

#         # small alkyl trimming / addition
#         if 1 <= abs(ha_var - ha_seed) <= 3:
#             return 0.1

#         # HBD balancing
#         hbd_seed = Lipinski.NumHDonors(seed_mol)
#         hbd_var = Lipinski.NumHDonors(var_mol)
#         if hbd_seed != hbd_var and abs(ha_var - ha_seed) <= 2:
#             return 0.1
#     except Exception:
#         return 0.0

#     return 0.0


# # ---------------------------------------------------------------------------
# # Repeat memory — used for metadynamics anti-collapse (§13)
# # ---------------------------------------------------------------------------
# @dataclass
# class RepeatMemory:
#     """
#     Rolling memory of recently emitted SMILES and Murcko scaffolds.

#     Reset at epoch boundaries to avoid stale signals across training stages
#     and BEFORE evaluation to avoid contamination (§13.4).
#     """
#     window: int = 200
#     smiles: List[str] = field(default_factory=list)
#     scaffolds: List[str] = field(default_factory=list)

#     def add(self, smi: str, scaffold: Optional[str]) -> None:
#         if smi:
#             self.smiles.append(smi)
#             if len(self.smiles) > self.window:
#                 self.smiles = self.smiles[-self.window:]
#         if scaffold:
#             self.scaffolds.append(scaffold)
#             if len(self.scaffolds) > self.window:
#                 self.scaffolds = self.scaffolds[-self.window:]

#     def contains_smiles(self, smi: str) -> bool:
#         return smi in self.smiles

#     def contains_scaffold(self, scaffold: str) -> bool:
#         return scaffold in self.scaffolds

#     def reset(self) -> None:
#         self.smiles.clear()
#         self.scaffolds.clear()


# def metadynamics_penalty(
#     canon_smiles: str,
#     scaffold: Optional[str],
#     memory: RepeatMemory,
#     lambda_smiles: float = 0.25,
#     lambda_scaffold: float = 0.10,
# ) -> float:
#     """P_repeat(m') from §8.4 / §13.3."""
#     p = 0.0
#     if memory.contains_smiles(canon_smiles):
#         p += lambda_smiles
#     if scaffold and memory.contains_scaffold(scaffold):
#         p += lambda_scaffold
#     return p


# # ---------------------------------------------------------------------------
# # Reward result container
# # ---------------------------------------------------------------------------
# @dataclass
# class RewardBreakdown:
#     """Per-term breakdown for logging and debugging."""
#     total: float
#     valid: bool
#     in_band: bool
#     similarity: float
#     delta_qed: float
#     qed_variant: float
#     components: Dict[str, float] = field(default_factory=dict)
#     reason: Optional[str] = None  # populated when hard-gated


# # ---------------------------------------------------------------------------
# # Full reward (ABLS-Mol condition)
# # ---------------------------------------------------------------------------
# def full_reward(
#     seed_smiles: str,
#     variant_smiles: str,
#     *,
#     seed_qed: Optional[float] = None,
#     weights: Optional[RewardWeights] = None,
#     memory: Optional[RepeatMemory] = None,
#     phase: int = 4,
# ) -> RewardBreakdown:
#     """
#     Full composite reward (§8 + §11 + §13 + §15).

#     Args:
#         seed_smiles: input seed (must already be canonical/standardized)
#         variant_smiles: model's generated SMILES (raw; will be canonicalized)
#         seed_qed: precomputed seed QED (saves work; computed if None)
#         weights: RewardWeights dataclass
#         memory: optional RepeatMemory for metadynamics. If None, no repeat
#                 penalty is applied (e.g. during eval).
#         phase: curriculum phase 2, 3, or 4 (§15). 4 = all terms at full weight.

#     Returns:
#         RewardBreakdown with `total` ready to feed into GRPO advantage computation.
#     """
#     if weights is None:
#         weights = RewardWeights()

#     # ---- Hard gate: invalid / multi-fragment / sanitize failure ----
#     var_mol = Chem.MolFromSmiles(variant_smiles) if variant_smiles else None
#     if var_mol is None:
#         return RewardBreakdown(
#             total=weights.invalid_penalty, valid=False, in_band=False,
#             similarity=0.0, delta_qed=0.0, qed_variant=0.0, reason="invalid"
#         )
#     try:
#         Chem.SanitizeMol(var_mol)
#     except Exception:
#         return RewardBreakdown(
#             total=weights.invalid_penalty, valid=False, in_band=False,
#             similarity=0.0, delta_qed=0.0, qed_variant=0.0, reason="sanitize"
#         )
#     if len(Chem.GetMolFrags(var_mol)) != 1:
#         return RewardBreakdown(
#             total=weights.invalid_penalty, valid=False, in_band=False,
#             similarity=0.0, delta_qed=0.0, qed_variant=0.0, reason="fragments"
#         )

#     canon_var = Chem.MolToSmiles(var_mol, canonical=True, isomericSmiles=True)
#     canon_seed = fast_canonicalize(seed_smiles) or seed_smiles
#     if canon_var == canon_seed:
#         return RewardBreakdown(
#             total=weights.identity_penalty, valid=False, in_band=False,
#             similarity=1.0, delta_qed=0.0, qed_variant=0.0, reason="identity"
#         )

#     # ---- Continuous scoring ----
#     seed_mol = Chem.MolFromSmiles(seed_smiles)
#     if seed_qed is None:
#         seed_qed = F.qed_score(seed_mol) if seed_mol is not None else 0.0

#     q_var = F.qed_score(var_mol)
#     delta_q = q_var - seed_qed

#     sim = tanimoto_cached(canon_seed, canon_var) or 0.0
#     in_band = 0.3 <= sim <= 0.7

#     # Asymmetric similarity penalty
#     p_sim = asymmetric_sim_penalty(sim, weights.alpha_low, weights.alpha_high)

#     # SA score penalty
#     sa = F.sa_score(var_mol)
#     p_sa = sa_penalty(sa)

#     # Length penalty
#     p_len = length_penalty(canon_seed, canon_var)

#     # RTRL consistency
#     c_rt = round_trip_consistency(canon_seed, canon_var)

#     # Additional medicinal chemistry penalties
#     p_pains = 1.0 if F.has_pains(var_mol) else 0.0
#     p_charge = formal_charge_penalty(var_mol)
#     p_ring = ring_penalty(seed_mol, var_mol)

#     # Medicinal edit prior
#     r_edit = medicinal_edit_indicator(seed_mol, var_mol)

#     # Metadynamics repeat penalty
#     p_repeat = 0.0
#     if memory is not None:
#         scaffold = murcko_scaffold_smiles(canon_var)
#         p_repeat = metadynamics_penalty(
#             canon_var, scaffold, memory,
#             weights.lambda_smiles, weights.lambda_scaffold,
#         )

#     # ---- Phase gating (§15.2) ----
#     if phase == 2:
#         # Validity + similarity only
#         if in_band:
#             total = 0.5
#         else:
#             total = 0.1 - weights.w_sim * p_sim
#         components = {
#             "base": 0.0, "delta_q": 0.0, "band": 0.5 if in_band else 0.0,
#             "sim_penalty": -weights.w_sim * p_sim,
#         }
#         return RewardBreakdown(
#             total=total, valid=True, in_band=in_band, similarity=sim,
#             delta_qed=delta_q, qed_variant=q_var, components=components,
#         )

#     if phase == 3:
#         # Add ΔQED at half weight, RTRL, medicinal terms
#         delta_q_w = 1.0 * delta_q
#     else:
#         delta_q_w = weights.w_delta_q * delta_q

#     total = (
#         weights.w_base
#         + delta_q_w
#         + (weights.w_band if in_band else 0.0)
#         - weights.w_sim * p_sim
#         - weights.w_sa * p_sa
#         - weights.w_len * p_len
#         + weights.w_rt * c_rt
#         - weights.w_pains * p_pains
#         - weights.w_charge * p_charge
#         - weights.w_ring * p_ring
#         + weights.w_edit * r_edit
#         - weights.w_repeat * p_repeat
#     )

#     components = {
#         "base": weights.w_base,
#         "delta_q": delta_q_w,
#         "band": weights.w_band if in_band else 0.0,
#         "sim_penalty": -weights.w_sim * p_sim,
#         "sa_penalty": -weights.w_sa * p_sa,
#         "len_penalty": -weights.w_len * p_len,
#         "rtrl": weights.w_rt * c_rt,
#         "pains_penalty": -weights.w_pains * p_pains,
#         "charge_penalty": -weights.w_charge * p_charge,
#         "ring_penalty": -weights.w_ring * p_ring,
#         "edit_bonus": weights.w_edit * r_edit,
#         "repeat_penalty": -weights.w_repeat * p_repeat,
#     }

#     return RewardBreakdown(
#         total=float(total), valid=True, in_band=in_band, similarity=sim,
#         delta_qed=delta_q, qed_variant=q_var, components=components,
#     )


# # ---------------------------------------------------------------------------
# # Plain GRPO baseline reward — used by the `plain_grpo` evaluation condition.
# # ---------------------------------------------------------------------------
# def plain_reward(
#     seed_smiles: str,
#     variant_smiles: str,
#     *,
#     seed_qed: Optional[float] = None,
#     weights: Optional[RewardWeights] = None,
# ) -> RewardBreakdown:
#     """
#     Plain GRPO reward (§18.1):
#       * Symmetric quadratic similarity penalty
#       * Only base + ΔQED + in-band + SA + length + RTRL
#       * No metadynamics, no PAINS, no charge, no ring sanity, no edit prior
#     """
#     if weights is None:
#         weights = RewardWeights()

#     var_mol = Chem.MolFromSmiles(variant_smiles) if variant_smiles else None
#     if var_mol is None:
#         return RewardBreakdown(weights.invalid_penalty, False, False, 0, 0, 0,
#                                reason="invalid")
#     try:
#         Chem.SanitizeMol(var_mol)
#     except Exception:
#         return RewardBreakdown(weights.invalid_penalty, False, False, 0, 0, 0,
#                                reason="sanitize")
#     if len(Chem.GetMolFrags(var_mol)) != 1:
#         return RewardBreakdown(weights.invalid_penalty, False, False, 0, 0, 0,
#                                reason="fragments")

#     canon_var = Chem.MolToSmiles(var_mol, canonical=True, isomericSmiles=True)
#     canon_seed = fast_canonicalize(seed_smiles) or seed_smiles
#     if canon_var == canon_seed:
#         return RewardBreakdown(weights.identity_penalty, False, False, 1, 0, 0,
#                                reason="identity")

#     seed_mol = Chem.MolFromSmiles(seed_smiles)
#     if seed_qed is None:
#         seed_qed = F.qed_score(seed_mol)
#     q_var = F.qed_score(var_mol)
#     delta_q = q_var - seed_qed

#     sim = tanimoto_cached(canon_seed, canon_var) or 0.0
#     in_band = 0.3 <= sim <= 0.7

#     p_sim = symmetric_sim_penalty(sim, weights.alpha_sym)
#     p_sa = sa_penalty(F.sa_score(var_mol))
#     p_len = length_penalty(canon_seed, canon_var)
#     c_rt = round_trip_consistency(canon_seed, canon_var)

#     total = (
#         weights.w_base
#         + weights.w_delta_q * delta_q
#         + (weights.w_band if in_band else 0.0)
#         - weights.w_sim * p_sim
#         - weights.w_sa * p_sa
#         - weights.w_len * p_len
#         + weights.w_rt * c_rt
#     )

#     return RewardBreakdown(
#         total=float(total), valid=True, in_band=in_band, similarity=sim,
#         delta_qed=delta_q, qed_variant=q_var,
#         components={
#             "base": weights.w_base,
#             "delta_q": weights.w_delta_q * delta_q,
#             "band": weights.w_band if in_band else 0.0,
#             "sim_penalty": -weights.w_sim * p_sim,
#             "sa_penalty": -weights.w_sa * p_sa,
#             "len_penalty": -weights.w_len * p_len,
#             "rtrl": weights.w_rt * c_rt,
#         },
#     )


# if __name__ == "__main__":
#     seed = "CC(=O)Oc1ccccc1C(=O)O"  # aspirin
#     candidates = [
#         "CC(=O)Oc1ccccc1C(=O)OC",        # methyl ester  (close edit)
#         "CCO",                            # ethanol         (way off)
#         "CC(=O)Oc1ccccc1C(=O)O",          # identity
#         "not_a_smiles",                   # invalid
#         "Cc1ccc(NC(=O)c2ccc(F)cc2)cc1",   # different structure
#     ]
#     for c in candidates:
#         r = full_reward(seed, c)
#         print(f"{c!r:40s} total={r.total:+.3f} sim={r.similarity:.3f} "
#               f"Δq={r.delta_qed:+.3f} valid={r.valid} band={r.in_band} "
#               f"reason={r.reason}")




"""
Full reward function for GRPO training.

Implements:
- Hard validity gates
- QED delta (primary signal)  
- Tanimoto band indicator (binary bonus)
- Quadratic similarity penalty (smooth gradient)
- RTRL property-vector consistency
- SA score penalty
- Length penalty
- Staged reward curriculum (phases 2-4)
"""

from typing import Optional, Tuple, Dict
from rdkit import Chem
from rdkit.Chem import QED, Descriptors

from .smiles import extract_smiles, canonicalize_smiles
from .fingerprints import tanimoto_smiles, ecfp4_from_smiles
from .rtrl import round_trip_consistency
from .filters import get_sa_score

# ─────────────────────────────────────────────────────────────────────────────
# DEFAULT REWARD WEIGHTS
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_WEIGHTS = {
    "invalid_reward":  -1.0,
    "identity_reward": -0.5,
    "valid_base":       0.05,
    "w_delta_qed":      2.0,
    "w_band":           0.5,
    "w_sim":            1.5,   # applied to P_quad
    "quad_alpha":      10.0,   # α in P_quad = α*(violation)²
    "w_sa":             0.1,
    "w_length":         0.05,
    "w_rt":             0.3,
    "sim_low":          0.3,
    "sim_high":         0.7,
}

# ─────────────────────────────────────────────────────────────────────────────
# PENALTY FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def compute_rtrl_reward(seed_mol: Chem.Mol, gen_mol: Chem.Mol, weight: float = 0.3) -> float:
    """
    Wrapper for RTRL consistency used in the reward.
    Returns already weighted score so it can be added directly.
    """
    if seed_mol is None or gen_mol is None:
        return 0.0
    
    # Convert back to SMILES for the round_trip_consistency function
    seed_smiles = Chem.MolToSmiles(seed_mol, canonical=True)
    gen_smiles = Chem.MolToSmiles(gen_mol, canonical=True)
    
    consistency = round_trip_consistency(seed_smiles, gen_smiles)
    
    return weight * consistency




def quadratic_sim_penalty(sim: float, low: float = 0.3, high: float = 0.7,
                          alpha: float = 10.0) -> float:
    """
    P_quad(s) = alpha*(low - s)^2  if s < low
              = alpha*(s - high)^2 if s > high
              = 0                  otherwise

    Quadratic penalty gives stronger gradient for large violations
    while being smooth near the boundary.
    """
    if sim < low:
        return alpha * (low - sim) ** 2
    elif sim > high:
        return alpha * (sim - high) ** 2
    return 0.0


def sa_penalty(mol: Chem.Mol) -> float:
    """P_SA = max(0, SA - 6) / 4. Penalises SA > 6 up to max 1.0 at SA=10."""
    sa = get_sa_score(mol)
    if sa is None:
        return 0.0
    return max(0.0, (sa - 6.0) / 4.0)


def length_penalty(seed_can: str, gen_can: str) -> float:
    """
    P_len = max(0, |len(gen) - len(seed)| / len(seed) - 0.5)
    No penalty if length changes by <50% of seed length.
    """
    if not seed_can:
        return 0.0
    ratio = abs(len(gen_can) - len(seed_can)) / len(seed_can)
    return max(0.0, ratio - 0.5)


# ─────────────────────────────────────────────────────────────────────────────
# CORE REWARD COMPUTATION
# ─────────────────────────────────────────────────────────────────────────────

def compute_reward(
    seed_smiles: str,
    completion: str,
    weights: Optional[Dict] = None,
    phase: int = 4,
    return_breakdown: bool = False,
) -> float | Tuple[float, Dict]:
    """
    Full verifiable RDKit reward for GRPO training.

    Reward formula:
      R = valid_base
        + w_delta_qed * ΔQ
        + w_band * 1[0.3 ≤ s ≤ 0.7]
        - w_sim  * P_quad(s)
        - w_sa   * P_SA
        - w_len  * P_len
        + w_rt   * C_rt

    Hard gates:
      Invalid SMILES         → -1.0
      Sanitization failure   → -1.0
      Multi-fragment         → -1.0
      Identical to seed      → -0.5

    Args:
        seed_smiles:      Canonical or non-canonical seed SMILES
        completion:       Full model completion text
        weights:          Override DEFAULT_WEIGHTS (partial ok)
        phase:            Curriculum phase 2/3/4
        return_breakdown: If True return (reward, detail_dict)

    Returns:
        float reward, or (float, dict) if return_breakdown=True
    """
    w = {**DEFAULT_WEIGHTS, **(weights or {})}

    # ── Extract generated SMILES from completion ──────────────────────────
    gen_smiles = extract_smiles(completion)

    def _ret(r, reason=""):
        if return_breakdown:
            return r, {"reward": r, "reason": reason, "valid": r > -0.9}
        return r

    if gen_smiles is None:
        return _ret(w["invalid_reward"], "NO_SMILES_EXTRACTED")

    # ── Parse seed ────────────────────────────────────────────────────────
    seed_mol = Chem.MolFromSmiles(seed_smiles)
    if seed_mol is None:
        return _ret(w["invalid_reward"], "SEED_INVALID")

    # ── Parse generated molecule ──────────────────────────────────────────
    gen_mol = Chem.MolFromSmiles(gen_smiles)
    if gen_mol is None:
        return _ret(w["invalid_reward"], "GEN_INVALID")

    try:
        Chem.SanitizeMol(gen_mol)
    except Exception:
        return _ret(w["invalid_reward"], "SANITIZATION_FAILED")

    # Single fragment check
    if len(Chem.GetMolFrags(gen_mol)) > 1:
        return _ret(w["invalid_reward"], "MULTI_FRAGMENT")

    # Extreme formal charge
    if any(abs(a.GetFormalCharge()) > 2 for a in gen_mol.GetAtoms()):
        return _ret(w["invalid_reward"] * 0.5, "EXTREME_CHARGE")

    # ── Canonicalise both ─────────────────────────────────────────────────
    gen_can = Chem.MolToSmiles(gen_mol, canonical=True)
    seed_can = Chem.MolToSmiles(seed_mol, canonical=True)

    if gen_can == seed_can:
        return _ret(w["identity_reward"], "IDENTITY")

    # ── Core properties ───────────────────────────────────────────────────
    qed_seed = QED.qed(seed_mol)
    qed_gen  = QED.qed(gen_mol)
    delta_q  = qed_gen - qed_seed

    from src.chemistry.fingerprints import ecfp4, tanimoto
    sim = tanimoto(ecfp4(seed_mol), ecfp4(gen_mol))
    if sim is None:
        return _ret(w["invalid_reward"], "FP_FAILED")

    in_band = 1.0 if (w["sim_low"] <= sim <= w["sim_high"]) else 0.0
    p_quad  = quadratic_sim_penalty(sim, w["sim_low"], w["sim_high"], w["quad_alpha"])

    # ── Phase-based curriculum reward ────────────────────────────────────
    if phase == 2:
        # Teach: stay in band. No QED yet.
        r = 0.05 + 0.5 * in_band - w["w_sim"] * p_quad
        breakdown = {"reward": r, "valid": True, "in_band": bool(in_band),
                     "sim": sim, "delta_qed": delta_q, "phase": 2, "reason": "OK"}
        return (r, breakdown) if return_breakdown else r

    if phase == 3:
        # Teach: QED at half weight + RTRL
        rt = compute_rtrl_reward(seed_mol, gen_mol, w["w_rt"])
        r  = (0.05 + 1.0 * delta_q + w["w_band"] * in_band
              - w["w_sim"] * p_quad + rt)
        breakdown = {"reward": r, "valid": True, "in_band": bool(in_band),
                     "sim": sim, "delta_qed": delta_q, "rtrl": rt, "phase": 3, "reason": "OK"}
        return (r, breakdown) if return_breakdown else r

    # ── Phase 4: Full reward ──────────────────────────────────────────────
    rt      = compute_rtrl_reward(seed_mol, gen_mol, w["w_rt"])
    p_sa    = sa_penalty(gen_mol)
    p_len   = length_penalty(seed_can, gen_can)

    r = (w["valid_base"]
         + w["w_delta_qed"] * delta_q
         + w["w_band"]      * in_band
         - w["w_sim"]       * p_quad
         - w["w_sa"]        * p_sa
         - w["w_length"]    * p_len
         + w["w_rt"]        * (rt / w["w_rt"]))  # rt already weighted internally

    # Clamp to reasonable range
    r = max(-1.5, min(2.0, r))

    breakdown = {
        "reward":    r,
        "valid":     True,
        "in_band":   bool(in_band),
        "sim":       sim,
        "delta_qed": delta_q,
        "qed_seed":  qed_seed,
        "qed_gen":   qed_gen,
        "rtrl":      rt,
        "p_quad":    p_quad,
        "p_sa":      p_sa,
        "p_len":     p_len,
        "phase":     4,
        "reason":    "OK",
    }
    return (r, breakdown) if return_breakdown else r


# ─────────────────────────────────────────────────────────────────────────────
# GRPO GROUP REWARD WRAPPER
# ─────────────────────────────────────────────────────────────────────────────

def compute_group_rewards(
    seed_smiles: str,
    completions: list,
    weights: Optional[Dict] = None,
    phase: int = 4,
) -> list:
    """
    Compute rewards for all G completions for one seed prompt.
    Returns list of floats for GRPO advantage computation.
    """
    return [
        compute_reward(seed_smiles, c, weights=weights, phase=phase)
        for c in completions
    ]


def group_advantage(rewards: list, eps: float = 1e-8) -> list:
    """
    Compute group-relative normalised advantages:
      A_i = (r_i - μ_G) / (σ_G + ε)

    This is the GRPO baseline: group mean replaces learned critic.
    """
    import numpy as np
    r = np.array(rewards, dtype=float)
    mu = r.mean()
    sigma = r.std()
    return ((r - mu) / (sigma + eps)).tolist()