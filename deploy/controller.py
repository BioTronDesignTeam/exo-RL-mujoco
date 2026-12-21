"""Deployment controller: sensors in, exo torque out.

Uses the same ObservationBuilder and ExoTorquePipeline as training (from deploy_config.json).
Checked against the training env by tests/test_consistency.py.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from exo_rl.control.observation import ObservationBuilder
from exo_rl.control.torque_pipeline import ExoTorquePipeline, LimbParams


class OnnxPolicy:
    """Exported actor on onnxruntime (CPU): obs (obs_dim,) -> action (4,)."""

    def __init__(self, path: str):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1  # tiny MLP: threads only add latency
        self.sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.sess.run(None, {self.input: np.asarray(obs, np.float32)[None]})[0][0]


class DeployController:
    def __init__(self, policy, deploy_cfg: dict):
        """policy: torch nn.Module, or callable(np.ndarray obs) -> np.ndarray action."""
        self.cfg = deploy_cfg
        dt = float(deploy_cfg["control_dt"])
        self.obs_builder = ObservationBuilder(deploy_cfg["observation"], dt)
        self.pipeline = ExoTorquePipeline(deploy_cfg["exo"], LimbParams(**deploy_cfg["limb"]), dt)
        self.policy = policy
        if self.obs_builder.dim != deploy_cfg["obs_dim"]:
            raise ValueError(f"obs dim mismatch: builder {self.obs_builder.dim} vs policy {deploy_cfg['obs_dim']}")
        for _ in range(3):              # warm up: the first calls are slow, keep them out of the loop
            self._infer(np.zeros(self.obs_builder.dim, np.float32))
        self.reset()

    @classmethod
    def from_export(cls, export_dir: str):
        with open(os.path.join(export_dir, "deploy_config.json")) as f:
            cfg = json.load(f)
        return cls(OnnxPolicy(os.path.join(export_dir, "policy.onnx")), cfg)

    def reset(self):
        self.obs_builder.reset()
        self.pipeline.reset()
        self.prev_action = np.zeros(4)

    def _infer(self, obs: np.ndarray) -> np.ndarray:
        torch = sys.modules.get("torch")  # never imported here: deployment runs without torch
        if torch is not None and isinstance(self.policy, torch.nn.Module):
            with torch.no_grad():
                a = self.policy(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).numpy()[0]
        else:
            a = np.asarray(self.policy(obs))
        return np.clip(a, -1.0, 1.0)

    def step(self, sensors: dict) -> np.ndarray:
        """One control tick, same order as ExoAssistEnv. Returns torque for
        [hip_l, knee_l, hip_r, knee_r] (Nm, + = flexion)."""
        obs = self.obs_builder(sensors, self.prev_action)
        action = self._infer(obs)
        tau = self.pipeline(action, np.asarray(sensors["q_exo"], dtype=float), float(sensors["trunk_pitch"]))
        self.prev_action = action
        return tau
