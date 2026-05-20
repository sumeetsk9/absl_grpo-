

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional


@dataclass
class CurriculumConfig:
    phase_2_steps: int = 50
    phase_3_steps: int = 150
    soft_in_band_threshold: float = 0.50
    soft_delta_q_threshold: float = 0.05
    soft_window: int = 20


class RewardCurriculum:
    """
    Tracks training step and rolling metrics; reports the current phase.

    Use:
        cur = RewardCurriculum(CurriculumConfig())
        for step in range(...):
            phase = cur.current_phase()
            ...rollout & reward computation with phase=phase...
            cur.update(in_band_rate=..., mean_delta_q=...)
            cur.step()
    """

    def __init__(self, config: CurriculumConfig):
        self.cfg = config
        self.step_count: int = 0
        self._in_band: Deque[float] = deque(maxlen=config.soft_window)
        self._delta_q: Deque[float] = deque(maxlen=config.soft_window)
        self._phase: int = 2  # GRPO starts in Phase 2

    # ------------------------------------------------------------------
    def step(self) -> None:
        self.step_count += 1
        self._update_phase()

    def update(self, in_band_rate: float, mean_delta_q: float) -> None:
        """Push the latest rolling-window observation."""
        self._in_band.append(float(in_band_rate))
        self._delta_q.append(float(mean_delta_q))

    def current_phase(self) -> int:
        return self._phase

    # ------------------------------------------------------------------
    def _rolling_mean(self, dq: Deque[float]) -> Optional[float]:
        if len(dq) < self.cfg.soft_window:
            return None
        return sum(dq) / len(dq)

    def _update_phase(self) -> None:
        # Hard cap by step count
        if self.step_count >= self.cfg.phase_3_steps:
            self._phase = 4
            return
        if self.step_count >= self.cfg.phase_2_steps:
            self._phase = max(self._phase, 3)

        # Soft transitions
        if self._phase == 2:
            ib = self._rolling_mean(self._in_band)
            if ib is not None and ib > self.cfg.soft_in_band_threshold:
                self._phase = 3
        if self._phase == 3:
            dq = self._rolling_mean(self._delta_q)
            if dq is not None and dq > self.cfg.soft_delta_q_threshold:
                self._phase = 4


if __name__ == "__main__":
    cur = RewardCurriculum(CurriculumConfig(phase_2_steps=5, phase_3_steps=10,
                                            soft_window=3))
    for s in range(20):
        cur.update(in_band_rate=0.55 if s > 2 else 0.1, mean_delta_q=0.06)
        cur.step()
        print(s, cur.current_phase())
