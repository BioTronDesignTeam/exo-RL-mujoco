"""How the controller is chosen: smoothed score -> best.pt, checkpoints/top/, scripts/final_check.py."""
import csv
import os
import subprocess
import sys

import numpy as np
import yaml

from exo_rl.agents.td3 import TD3Agent
from exo_rl.evaluation import FinishedEval
from exo_rl.training import Trainer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FakeLog:
    def write(self, row):
        pass


class FakeEvaluator:
    def discard(self, finished):
        pass


def bare_trainer(tmp_path, smooth, keep_top):
    """A Trainer with only what _report needs (no simulation)."""
    tr = object.__new__(Trainer)
    tr.ckpt_dir = str(tmp_path)
    tr.top_dir = os.path.join(tr.ckpt_dir, "top")
    tr.best, tr.score_hist, tr.top = -np.inf, [], []
    tr.best_metric, tr.best_smooth, tr.keep_top = "mean", smooth, keep_top
    tr.ev_log, tr.evaluator = FakeLog(), FakeEvaluator()
    return tr


def report(tr, step, score):
    res = {"squat": {"score_pct": score, "effort_reduction_pct": score, "fail_rate": 0.0}}

    def save_to(path):
        with open(path, "w") as f:
            f.write(str(step))
    tr._report([FinishedEval(step, res, save_to)])


def test_one_lucky_evaluation_does_not_win_when_smoothed(tmp_path):
    tr = bare_trainer(tmp_path, smooth=3, keep_top=0)
    for step, score in [(1, 0.0), (2, 30.0), (3, 0.0), (4, 0.0), (5, 12.0), (6, 12.0), (7, 12.0)]:
        report(tr, step, score)
    assert open(tmp_path / "best.pt").read() == "7"       # steady 12 beats one lucky 30
    assert np.isclose(tr.best, 12.0)


def test_plot_marks_the_same_best_as_training():
    from exo_rl.plotting import best_step
    scores = [0.0, 30.0, 0.0, 0.0, 12.0, 12.0, 12.0]
    ev = {"squat": {"step": np.arange(1.0, 8.0), "score": np.array(scores)}}
    assert best_step(ev, "mean", 3) == (7.0, 12.0)


def test_single_evaluation_picks_the_lucky_one(tmp_path):
    tr = bare_trainer(tmp_path, smooth=1, keep_top=0)
    for step, score in [(1, 0.0), (2, 30.0), (3, 12.0)]:
        report(tr, step, score)
    assert open(tmp_path / "best.pt").read() == "2"


def test_top_folder_keeps_the_best_few(tmp_path):
    tr = bare_trainer(tmp_path, smooth=1, keep_top=2)
    for step, score in [(1, 5.0), (2, 1.0), (3, 9.0), (4, 7.0), (5, 2.0)]:
        report(tr, step, score)
    assert sorted(os.listdir(tmp_path / "top")) == ["step_3.pt", "step_4.pt"]
    assert sorted(t for _, t in tr.top) == [3, 4]


def test_final_check_ranks_candidates_and_writes_final_pt(tmp_path, cfg):
    cfg["sim"]["episode_seconds"] = 0.2
    cfg["tasks"]["names"] = ["squat"]
    run = tmp_path / "run"
    (run / "checkpoints" / "top").mkdir(parents=True)
    with open(run / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f)
    from exo_rl.envs.exo_env import ExoAssistEnv
    obs_dim = ExoAssistEnv(cfg, seed=0).observation_space.shape[0]
    for step in (100, 200):
        TD3Agent(obs_dim, 4, cfg["agent"]).save(run / "checkpoints" / "top" / f"step_{step}.pt", step)
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "final_check.py"), "--run", str(run),
           "--people", "2", "--workers", "2"]
    out = subprocess.run(cmd, check=True, cwd=ROOT, capture_output=True, text=True, timeout=300).stdout
    assert "winner" in out
    rows = list(csv.DictReader(open(run / "final_check.csv")))
    assert {r["ckpt"] for r in rows} == {os.path.join("checkpoints", "top", f"step_{s}.pt") for s in (100, 200)}
    assert (run / "checkpoints" / "final.pt").exists()
