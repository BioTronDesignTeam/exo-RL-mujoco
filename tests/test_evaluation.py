import os

import numpy as np

from exo_rl.agents.td3 import TD3Agent
from exo_rl.envs.exo_env import ExoAssistEnv
from exo_rl.evaluation import PeriodicEval, eval_score, evaluate, run_episode


def test_eval_score_worst_task_counts():
    res = {"a": {"score_pct": 30.0}, "b": {"score_pct": -10.0}}
    assert eval_score(res, "mean") == 10.0
    assert eval_score(res, "worst") == -10.0


def test_score_counts_helpers_whole_body_and_falls(cfg):
    """score = cost reduction (effort + helpers, reward weights) - whole-body increase - 100 x fail rate."""
    cfg["sim"]["episode_seconds"] = 0.3
    cfg["tasks"]["names"] = ["squat"]
    env = ExoAssistEnv(cfg, seed=0)
    agent = TD3Agent(env.observation_space.shape[0], 4, cfg["agent"])
    res, base = evaluate(env, lambda o: agent.act(o, 0.0), ["squat"], 1, nominal=False)
    r, b, w = res["squat"], base["squat"], cfg["reward"]
    cost = lambda m: w["w_effort"] * m["effort"] + w["w_helpers"] * m["helpers"]  # noqa: E731
    assert set(b) == {"effort", "effort_all", "helpers"}
    assert np.isclose(r["cost_reduction_pct"], 100 * (1 - cost(r) / cost(b)))
    assert np.isclose(r["score_pct"], r["cost_reduction_pct"] - max(0.0, -r["effort_all_reduction_pct"])
                      - 100 * r["fail_rate"])


def test_training_evaluates_randomized_pilots_by_default(tmp_path, cfg):
    env = ExoAssistEnv(cfg, seed=0)
    assert PeriodicEval(cfg, env, ["squat"], 1, str(tmp_path)).nominal is False
    cfg["train"]["eval_randomized"] = False
    assert PeriodicEval(cfg, env, ["squat"], 1, str(tmp_path)).nominal is True


def test_async_eval_matches_inline_and_queues_newest(tmp_path, cfg):
    cfg["sim"]["episode_seconds"] = 0.3
    cfg["tasks"]["names"] = ["squat"]
    env = ExoAssistEnv(cfg, seed=0)
    agents = [TD3Agent(env.observation_space.shape[0], 4, cfg["agent"]) for _ in range(3)]
    inline = PeriodicEval(cfg, env, ["squat"], 1, str(tmp_path))
    ref = [inline.run(a, s)[0].results for a, s in zip(agents, (100, 200, 300))]

    ev = PeriodicEval(cfg, env, ["squat"], 1, str(tmp_path), async_=True)
    try:
        for a, s in zip(agents, (100, 200, 300)):
            assert ev.run(a, s) == []                     # returns immediately
        done = ev.poll(wait=True)
    finally:
        ev.close()
    assert [d.step for d in done] == [100, 300]           # 200 was replaced in the queue
    for fin, r in zip(done, (ref[0], ref[2])):
        assert np.isclose(fin.results["squat"]["effort"], r["squat"]["effort"])
    done[1].save_to(str(tmp_path / "best.pt"))            # winner's weights are copied to best.pt
    ev.discard(done)
    assert sorted(os.listdir(tmp_path)) == ["best.pt"]


def test_randomized_pilot_is_same_with_and_without_exo(cfg):
    cfg0 = {**cfg, "exo_hardware": {**cfg["exo_hardware"], "enabled": False}}
    for c in (cfg, cfg0):
        env = ExoAssistEnv(c, seed=0)
        run_episode(env, None, "squat", "off", seed=3001, nominal=False)
        c["_mass"] = env.ep.mass
    assert cfg["_mass"] == cfg0["_mass"] and cfg["_mass"] != cfg["subject"]["mass"]
