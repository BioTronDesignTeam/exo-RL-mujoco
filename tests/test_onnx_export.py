"""The ONNX export runs the same network as PyTorch."""
import numpy as np
import pytest
import torch

pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

from deploy.controller import OnnxPolicy  # noqa: E402
from exo_rl.agents.td3 import TD3Agent  # noqa: E402


def test_onnx_matches_torch(cfg, tmp_path):
    torch.manual_seed(0)
    agent = TD3Agent(280, 4, cfg["agent"])
    actor = agent.actor.eval()
    path = str(tmp_path / "policy.onnx")
    torch.onnx.export(actor, (torch.zeros(1, 280),), path, input_names=["obs"],
                      output_names=["action"], dynamo=False)
    policy = OnnxPolicy(path)
    obs = np.random.default_rng(1).standard_normal((100, 280)).astype(np.float32)
    with torch.no_grad():
        ref = actor(torch.as_tensor(obs)).numpy()
    got = np.stack([policy(o) for o in obs])
    np.testing.assert_allclose(got, ref, atol=1e-5)
