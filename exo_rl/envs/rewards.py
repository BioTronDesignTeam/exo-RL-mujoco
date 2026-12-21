"""Effort-based reward.

    r = alive
        - w_effort    * muscle effort (mean activation^2 of reward.effort_groups)
        - w_tracking  * mean((q - q_ref)^2) / sigma^2
        - w_smooth    * mean((d tau_exo / tau_exo_max)^2)
        - w_magnitude * mean((tau_exo / tau_exo_max)^2)
        - w_helpers   * (|F| / mg)^2 + (|T| / mgL)^2 of the non-muscle helper forces

Whole-body effort is logged as "effort_all". Every term is returned separately for logging.
"""
from __future__ import annotations

import numpy as np


class EffortReward:
    def __init__(self, cfg: dict, tau_exo_max: np.ndarray):
        self.alive = float(cfg.get("alive", 1.0))
        self.w = {k: float(cfg[f"w_{k}"]) for k in ("effort", "tracking", "smooth", "magnitude")}
        self.w["helpers"] = float(cfg.get("w_helpers", 0.0))      # 0 in configs from before it existed
        self.sigma = np.radians(float(cfg.get("tracking_sigma_deg", 10.0)))
        self.tau_exo_max = np.asarray(tau_exo_max, dtype=float)

    def __call__(self, effort: float, q_err: np.ndarray, tau_exo: np.ndarray, tau_exo_prev: np.ndarray,
                 helpers: float = 0.0):
        """effort: the human's muscle effort; helpers: the helper-force term. Both averaged over the
        control step's sim substeps."""
        terms = {
            "effort": float(effort),
            "tracking": float(np.mean(q_err ** 2) / self.sigma ** 2),
            "smooth": float(np.mean(((tau_exo - tau_exo_prev) / self.tau_exo_max) ** 2)),
            "magnitude": float(np.mean((tau_exo / self.tau_exo_max) ** 2)),
            "helpers": float(helpers),
        }
        reward = self.alive - sum(self.w[k] * terms[k] for k in self.w)
        return reward, terms
