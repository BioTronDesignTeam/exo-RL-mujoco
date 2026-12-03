"""The reward must reflect assistance: helpful torque lowers human effort, opposing raises it."""
import numpy as np
import pytest

from exo_rl.envs.exo_env import ExoAssistEnv
from exo_rl.envs.rewards import EffortReward


def mean_effort(env, task, gain, beta):
    env.reset(seed=3, options={"task": task, "exo_mode": "policy"})
    env.human.beta = beta
    eff = []
    for k in range(300):
        a = gain * env.tau_needed / env.pipeline.action_scale     # oracle: share of the torque the human needs
        *_, info = env.step(a)
        eff.append(info["reward_terms"]["effort"])
    return np.mean(eff[50:])


# Known MyoLeg issues (hip + knee effort, vs exo off):
#   squat, beta 1: helpful torque works (-23%), but opposing torque doesn't raise effort (-5%).
#   high knees: helpful torque barely helps (beta 1: -3%) or hurts (beta 0.6: +5%).
OPPOSING_DOESNT_HURT = pytest.mark.xfail(strict=True, reason="opposing exo torque doesn't raise effort")
HIGH_KNEES = pytest.mark.xfail(strict=True, reason="exo torque doesn't lower effort on high knees")


@pytest.mark.parametrize("task,beta", [
    pytest.param("squat", 1.0, marks=OPPOSING_DOESNT_HURT),
    ("squat", 0.6),
    pytest.param("high_knees", 1.0, marks=HIGH_KNEES),
    pytest.param("high_knees", 0.6, marks=HIGH_KNEES),
])
def test_helpful_torque_reduces_effort(cfg, task, beta):
    cfg["randomization"]["enabled"] = False
    env = ExoAssistEnv(cfg, seed=0)
    off = mean_effort(env, task, 0.0, beta)
    helpful = mean_effort(env, task, 0.5, beta)
    opposing = mean_effort(env, task, -0.5, beta)
    assert helpful < 0.95 * off
    assert opposing > 1.05 * off


# Unit tests of the reward formula in exo_rl/envs/rewards.py (fast, no simulation).

W = {"alive": 2.0, "w_effort": 2.0, "w_tracking": 0.3, "tracking_sigma_deg": 10, "w_smooth": 0.5,
     "w_magnitude": 0.05, "w_helpers": 0.5}


def make_reward(**overrides):
    return EffortReward({**W, **overrides}, tau_exo_max=np.full(4, 40.0))


def test_reward_is_alive_bonus_when_everything_is_zero():
    r, terms = make_reward()(0.0, np.zeros(6), np.zeros(4), np.zeros(4))
    assert r == 2.0 and all(v == 0.0 for v in terms.values())


def test_reward_terms_match_formula():
    effort = 0.25                                      # mean muscle activation^2
    q_err = np.full(6, np.radians(5.0))                # half of sigma -> tracking term 0.25
    tau, tau_prev = np.full(4, 20.0), np.full(4, 10.0)  # magnitude (20/40)^2, smooth (10/40)^2
    r, t = make_reward()(effort, q_err, tau, tau_prev, 0.2)
    assert np.isclose(t["effort"], 0.25) and np.isclose(t["tracking"], 0.25)
    assert np.isclose(t["magnitude"], 0.25) and np.isclose(t["smooth"], 0.0625) and t["helpers"] == 0.2
    expected = 2.0 - (2.0 * 0.25 + 0.3 * 0.25 + 0.5 * 0.0625 + 0.05 * 0.25 + 0.5 * 0.2)
    assert np.isclose(r, expected)


def test_each_penalty_lowers_reward():
    base, _ = make_reward()(0.0, np.zeros(6), np.zeros(4), np.zeros(4))
    worse = [
        make_reward()(0.1, np.zeros(6), np.zeros(4), np.zeros(4))[0],                 # effort
        make_reward()(0.0, np.full(6, 0.1), np.zeros(4), np.zeros(4))[0],             # tracking
        make_reward()(0.0, np.zeros(6), np.full(4, 10.0), np.full(4, 10.0))[0],       # magnitude
        make_reward()(0.0, np.zeros(6), np.zeros(4), np.full(4, 10.0))[0],            # smoothness
        make_reward()(0.0, np.zeros(6), np.zeros(4), np.zeros(4), 0.1)[0],            # helpers
    ]
    assert all(r < base for r in worse)


def test_reward_weights_come_from_config():
    args = (0.5, np.zeros(6), np.zeros(4), np.zeros(4))
    r1, _ = make_reward(w_effort=1.0)(*args)
    r2, _ = make_reward(w_effort=3.0)(*args)
    assert np.isclose(r1 - r2, 2.0 * 0.5)


def test_default_config_keeps_typical_step_reward_positive(cfg):
    # 'alive' must outweigh a typical step's penalties, or ending the episode early looks attractive.
    # Hip + knee muscle effort is 0.07-0.29 on the ACE tasks (exo off or helping); helpers up to ~0.5
    # on average (high knees with helpful torque).
    rw = EffortReward(cfg["reward"], np.full(4, 40.0))
    r, _ = rw(0.3, np.full(6, np.radians(5.0)), np.full(4, 20.0), np.full(4, 18.0), 0.5)
    assert r > 0


def test_env_reward_counts_hip_and_knee_muscles_and_logs_whole_body(cfg):
    cfg["sim"]["episode_seconds"] = 0.2
    env = ExoAssistEnv(cfg, seed=0)
    env.reset(seed=0, options={"task": "squat", "nominal": True})
    terms = env.step(np.zeros(4))[4]["reward_terms"]
    assert 0 < terms["effort"] < 1 and 0 < terms["effort_all"] < 1
    assert terms["effort"] != terms["effort_all"]
    cfg["reward"]["effort_groups"] = None                  # all muscles: the two are the same
    env = ExoAssistEnv(cfg, seed=0)
    env.reset(seed=0, options={"task": "squat", "nominal": True})
    terms = env.step(np.zeros(4))[4]["reward_terms"]
    assert np.isclose(terms["effort"], terms["effort_all"])


def test_old_configs_without_w_helpers_leave_helpers_free():
    cfg = {k: v for k, v in W.items() if k != "w_helpers"}
    rw = EffortReward(cfg, tau_exo_max=np.full(4, 40.0))
    assert rw(0.0, np.zeros(6), np.zeros(4), np.zeros(4), 0.3)[0] == 2.0


def test_env_reward_charges_for_helper_forces(cfg):
    cfg["sim"]["episode_seconds"] = 0.2
    rewards = {}
    for w in (0.0, 1.0):
        cfg["reward"]["w_helpers"] = w
        env = ExoAssistEnv(cfg, seed=0)
        env.reset(seed=0, options={"task": "high_knees", "nominal": True})
        for _ in range(10):
            _, r, _, _, info = env.step(np.zeros(4))
        rewards[w] = r
        helpers = info["reward_terms"]["helpers"]
    assert helpers > 0
    assert np.isclose(rewards[0.0] - rewards[1.0], helpers)
