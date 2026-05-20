
from __future__ import annotations

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

try:
    import wandb
    _WANDB_AVAILABLE = True
except Exception:
    _WANDB_AVAILABLE = False

logger = logging.getLogger(__name__)


@dataclass
class StepMetrics:
    step: int
    phase: int
    # Reward & advantage
    mean_reward: float = 0.0
    max_reward: float = 0.0
    min_reward: float = 0.0
    mean_advantage: float = 0.0
    # Validity / similarity
    validity_rate: float = 0.0
    in_band_rate: float = 0.0
    copy_rate: float = 0.0
    far_drift_rate: float = 0.0
    mean_tanimoto: float = 0.0
    # QED
    mean_delta_q: float = 0.0
    mean_qed: float = 0.0
    # Group acceptance
    group_accepted: bool = True
    group_reject_reason: str = "ok"
    sigma_blv_sq: float = 0.0
    d_chem: float = 0.0
    n_valid: int = 0
    n_unique: int = 0
    # Memory / collapse
    smiles_repeat_rate: float = 0.0
    scaffold_repeat_rate: float = 0.0
    # KL / losses
    kl_divergence: float = 0.0
    loss_grpo: float = 0.0
    loss_repo: float = 0.0
    loss_total: float = 0.0
    # Adaptive temperature
    temperature: float = 0.0
    # Free-form extras
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "step": self.step,
            "phase": self.phase,
            "reward/mean": self.mean_reward,
            "reward/max": self.max_reward,
            "reward/min": self.min_reward,
            "advantage/mean": self.mean_advantage,
            "metrics/validity_rate": self.validity_rate,
            "metrics/in_band_rate": self.in_band_rate,
            "metrics/copy_rate": self.copy_rate,
            "metrics/far_drift_rate": self.far_drift_rate,
            "metrics/mean_tanimoto": self.mean_tanimoto,
            "metrics/mean_delta_q": self.mean_delta_q,
            "metrics/mean_qed": self.mean_qed,
            "abls/group_accepted": int(self.group_accepted),
            "abls/group_reject_reason": self.group_reject_reason,
            "abls/sigma_blv_sq": self.sigma_blv_sq,
            "abls/d_chem": self.d_chem,
            "abls/n_valid": self.n_valid,
            "abls/n_unique": self.n_unique,
            "metadyn/smiles_repeat_rate": self.smiles_repeat_rate,
            "metadyn/scaffold_repeat_rate": self.scaffold_repeat_rate,
            "loss/kl": self.kl_divergence,
            "loss/grpo": self.loss_grpo,
            "loss/repo": self.loss_repo,
            "loss/total": self.loss_total,
            "sampling/temperature": self.temperature,
        }
        d.update({f"extras/{k}": v for k, v in self.extras.items()})
        return d


class WandbCallback:
    """
    Lightweight W&B wrapper that no-ops when W&B isn't available or disabled.
    """

    def __init__(self, project: str, run_name: str, config: Optional[dict] = None,
                 enabled: bool = True):
        self.project = project
        self.run_name = run_name
        self.config = config or {}
        self.enabled = enabled and _WANDB_AVAILABLE
        self._run = None
        self._reject_counts: Counter = Counter()

        if self.enabled:
            try:
                self._run = wandb.init(project=project, name=run_name,
                                       config=self.config, reinit=True)
                logger.info("W&B initialised: %s/%s", project, run_name)
            except Exception as e:
                logger.warning("W&B init failed (%s); disabling logging.", e)
                self.enabled = False

    def log(self, metrics: StepMetrics) -> None:
        self._reject_counts[metrics.group_reject_reason] += 1
        if not self.enabled or self._run is None:
            return
        try:
            wandb.log(metrics.to_dict(), step=metrics.step)
        except Exception as e:
            logger.warning("W&B log failed: %s", e)

    def log_dict(self, d: Dict[str, Any], step: Optional[int] = None) -> None:
        if not self.enabled or self._run is None:
            return
        try:
            wandb.log(d, step=step)
        except Exception as e:
            logger.warning("W&B log failed: %s", e)

    def summary(self) -> Dict[str, int]:
        return dict(self._reject_counts)

    def finish(self) -> None:
        if self.enabled and self._run is not None:
            try:
                wandb.finish()
            except Exception:
                pass


if __name__ == "__main__":
    cb = WandbCallback("test", "test-run", enabled=False)
    cb.log(StepMetrics(step=0, phase=2, mean_reward=0.3, validity_rate=0.7))
    print("reject summary:", cb.summary())
