"""Effort-based reward.

    r = alive
        - w_effort    * muscle effort (mean activation^2 of reward.effort_groups)   primary
        - w_tracking  * mean((q - q_ref)^2) / sigma^2           keep the motion intact
        - w_smooth    * mean((d tau_exo / tau_exo_max)^2)       no jerky torque
        - w_magnitude * mean((tau_exo / tau_exo_max)^2)         don't push harder than needed
        - w_helpers   * helper forces, in body-weight units      no free help from the simulation

Notes
  * Effort counts only the muscle groups in reward.effort_groups (default: hip and knee muscles,
    the ones the exo can help). Whole-body effort is logged next to it ("effort_all") so a
    controller that shifts work onto the ankles or feet shows up in evaluation.
  * Helpers: the simulated person gets help that isn't muscle (a hip reserve torque and balance
    forces/torques on the pelvis that hold the trunk and forward speed). In a real person, muscles
    would do that work, so it costs reward like effort does; otherwise the policy could push work
    onto the free helpers. Measured as (|F| / mg)^2 + (|T| / mgL)^2 (m body mass, L leg length).
  * There is no term rewarding a match to a hand-designed target torque
    (-|T_target - T_user|): it would only teach the policy to copy the feedforward.
  * Tracking is secondary. The human model already tracks the reference; this term
    penalises exo torque that knocks the human off their motion (matters when the
    randomized human adaptation beta < 1).
  * `alive` keeps per-step reward positive so early termination is never attractive. Keep it
    small: it is a constant, and the larger it is, the smaller the effort signal looks next to it.
  * Every term is returned separately so it can be logged (see exo_rl/training.py, episodes.csv).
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
