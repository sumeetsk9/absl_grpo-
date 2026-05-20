

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from src.chemistry.fingerprints import pairwise_tanimoto_distance


# ---------------------------------------------------------------------------
# Config dataclass
# ---------------------------------------------------------------------------
@dataclass
class ABLSConfig:
    r_min: float = -1.2
    u_min: float = 1e-3
    u_max: float = 3.0
    epsilon: float = 1e-4
    sigma_min_sq: float = 0.03
    sigma_max_sq: float = 1.25
    d_chem_min: float = 0.10
    n_valid_min: int = 2
    n_unique_min: int = 3
    a_max_neg: float = 1.5
    a_max_pos: float = 2.5
    memory_window: int = 200
    temperature_resample_delta: float = -0.15
    temperature_min: float = 0.55
    temperature_max: float = 1.05
    rolling_window_size: int = 20

    # Threshold-based per-seed temperature rule (§11.6)
    temp_low_valid: float = 0.60        # if valid_rate < 0.50
    temp_high_far: float = 0.65         # if far_drift > 0.40
    temp_high_copy: float = 0.95        # if copy_rate > 0.40
    temp_in_band: float = 0.80          # if in_band_rate > 0.50
    temp_default: float = 0.75


# ---------------------------------------------------------------------------
# Log-utility transformation & bounded log-variance
# ---------------------------------------------------------------------------
def log_utility(rewards: np.ndarray, cfg: ABLSConfig) -> np.ndarray:
    """u_i = clip(r_i - r_min + ε, [u_min, u_max]);  z_i = log(u_i)."""
    u = np.clip(rewards - cfg.r_min + cfg.epsilon, cfg.u_min, cfg.u_max)
    return np.log(u)


def bounded_log_variance(z: np.ndarray, cfg: ABLSConfig) -> float:
    """σ²_BLV(x) = clip(var(z), σ²_min, σ²_max)."""
    var = float(np.var(z))
    return float(np.clip(var, cfg.sigma_min_sq, cfg.sigma_max_sq))


# ---------------------------------------------------------------------------
# Four-signal acceptance & advantage
# ---------------------------------------------------------------------------
@dataclass
class GroupStats:
    accept: bool
    reason: str
    sigma_blv_sq: float
    d_chem: float
    n_valid: int
    n_unique: int
    advantages: np.ndarray = field(default_factory=lambda: np.zeros(0))
    needs_resample: bool = False
    raw_sigma_log_sq: float = 0.0


def accept_and_score(
    rewards: List[float],
    smiles_list: List[Optional[str]],
    valid_flags: List[bool],
    cfg: ABLSConfig,
) -> GroupStats:
    """
    Run the four-signal acceptance check + bounded asymmetric advantage.

    Args:
        rewards: list of length G of scalar rewards
        smiles_list: canonical SMILES (or None if invalid)
        valid_flags: per-completion validity (RDKit parseable + sanitizable + 1 fragment)
        cfg: ABLSConfig

    Returns:
        GroupStats including the per-completion advantages (zeros if rejected).
    """
    G = len(rewards)
    rewards_arr = np.asarray(rewards, dtype=np.float64)

    z = log_utility(rewards_arr, cfg)
    raw_var = float(np.var(z))
    sigma_blv_sq = bounded_log_variance(z, cfg)
    sigma_blv = math.sqrt(sigma_blv_sq)

    n_valid = sum(1 for v in valid_flags if v)
    valid_smiles = [s for s, v in zip(smiles_list, valid_flags) if v and s]
    n_unique = len(set(valid_smiles))

    d_chem = pairwise_tanimoto_distance(valid_smiles) if valid_smiles else 0.0

    # ---- Four-signal acceptance ----
    if not (cfg.sigma_min_sq <= raw_var <= cfg.sigma_max_sq):
        # If raw variance is below sigma_min, the group is informationally
        # uniform — reject. If above sigma_max, mark for resampling.
        if raw_var > cfg.sigma_max_sq:
            return GroupStats(False, "var_too_high", sigma_blv_sq, d_chem,
                              n_valid, n_unique, np.zeros(G),
                              needs_resample=True, raw_sigma_log_sq=raw_var)
        return GroupStats(False, "var_too_low", sigma_blv_sq, d_chem,
                          n_valid, n_unique, np.zeros(G),
                          raw_sigma_log_sq=raw_var)

    if d_chem < cfg.d_chem_min:
        return GroupStats(False, "low_diversity", sigma_blv_sq, d_chem,
                          n_valid, n_unique, np.zeros(G),
                          raw_sigma_log_sq=raw_var)
    if n_valid < cfg.n_valid_min:
        return GroupStats(False, "too_few_valid", sigma_blv_sq, d_chem,
                          n_valid, n_unique, np.zeros(G),
                          raw_sigma_log_sq=raw_var)
    if n_unique < cfg.n_unique_min:
        return GroupStats(False, "too_few_unique", sigma_blv_sq, d_chem,
                          n_valid, n_unique, np.zeros(G),
                          raw_sigma_log_sq=raw_var)

    # ---- Bounded asymmetric advantage ----
    z_mean = float(np.mean(z))
    A_raw = (z - z_mean) / (sigma_blv + cfg.epsilon)
    A = np.clip(A_raw, -cfg.a_max_neg, cfg.a_max_pos)

    return GroupStats(True, "ok", sigma_blv_sq, d_chem, n_valid, n_unique, A,
                      raw_sigma_log_sq=raw_var)


def plain_advantage(rewards: List[float], eps: float = 1e-8,
                    variance_threshold: float = 0.05) -> Tuple[np.ndarray, bool]:
    """
    Plain GRPO advantage with DAPO single-signal variance filter.
    Used by the `plain_grpo` evaluation condition (§18.1).

    Returns (advantages, accepted). If accepted is False, the caller should
    discard this group.
    """
    arr = np.asarray(rewards, dtype=np.float64)
    sigma = float(np.std(arr))
    if sigma < variance_threshold:
        return np.zeros_like(arr), False
    mu = float(np.mean(arr))
    return (arr - mu) / (sigma + eps), True


# ---------------------------------------------------------------------------
# Per-seed adaptive temperature (§11.6)
# ---------------------------------------------------------------------------
class AdaptiveTemperatureManager:
    """
    Maintains a rolling window per seed of {valid_rate, in_band_rate,
    copy_rate, far_drift_rate} and returns a threshold-based temperature.
    """

    def __init__(self, cfg: ABLSConfig):
        self.cfg = cfg
        # Per-seed buffers: each entry is (valid, in_band, copy, far_drift)
        self._buf: Dict[str, Deque[tuple]] = defaultdict(
            lambda: deque(maxlen=cfg.rolling_window_size)
        )

    def update(self, seed: str, valid_flags: List[bool],
               sims: List[Optional[float]]) -> None:
        """Push the latest rollout's outcomes for `seed`."""
        # Aggregate over the G completions of this rollout
        if not valid_flags:
            return
        valid_rate = sum(valid_flags) / len(valid_flags)
        valid_sims = [s for s, v in zip(sims, valid_flags) if v and s is not None]
        if not valid_sims:
            in_band = copy_rate = far_drift = 0.0
        else:
            in_band = sum(0.3 <= s <= 0.7 for s in valid_sims) / len(valid_sims)
            copy_rate = sum(s > 0.7 for s in valid_sims) / len(valid_sims)
            far_drift = sum(s < 0.3 for s in valid_sims) / len(valid_sims)
        self._buf[seed].append((valid_rate, in_band, copy_rate, far_drift))

    def temperature(self, seed: str) -> float:
        """Return T_x per §11.6 with the threshold-based rule."""
        if seed not in self._buf or len(self._buf[seed]) == 0:
            return self.cfg.temp_default
        rows = np.asarray(self._buf[seed], dtype=np.float64)
        valid_rate = float(rows[:, 0].mean())
        in_band = float(rows[:, 1].mean())
        copy_rate = float(rows[:, 2].mean())
        far_drift = float(rows[:, 3].mean())

        if valid_rate < 0.50:
            t = self.cfg.temp_low_valid
        elif far_drift > 0.40:
            t = self.cfg.temp_high_far
        elif copy_rate > 0.40:
            t = self.cfg.temp_high_copy
        elif in_band > 0.50:
            t = self.cfg.temp_in_band
        else:
            t = self.cfg.temp_default
        return float(np.clip(t, self.cfg.temperature_min, self.cfg.temperature_max))

    def reset(self) -> None:
        self._buf.clear()


if __name__ == "__main__":
    cfg = ABLSConfig()
    # Smoke test
    rewards = [0.7, 0.3, -1.0, 0.9, -0.5, 0.5, 0.2, -1.0]
    smis = ["CCO", "CCN", None, "c1ccccc1", None, "CC=O", "CCC", None]
    valids = [True, True, False, True, False, True, True, False]
    gs = accept_and_score(rewards, smis, valids, cfg)
    print("accept", gs.accept, "reason", gs.reason)
    print("sigma_blv²", gs.sigma_blv_sq, "d_chem", gs.d_chem,
          "n_valid", gs.n_valid, "n_unique", gs.n_unique)
    print("advantages", gs.advantages)
