"""Sensor realism: what the controller sees vs the true readings (delay, fixed bias, drift, jitter)."""
import numpy as np
import pytest

from exo_rl.envs.exo_env import ExoAssistEnv
from exo_rl.envs.randomization import rotate

NO_NOISE = {"angle": 0.0, "velocity": 0.0, "gyro": 0.0, "accel": 0.0}
NO_BIAS = {"encoder_deg": 0.0, "imu_tilt_deg": 0.0, "gyro": 0.0, "pitch_deg": 0.0, "pitch_drift_deg": 0.0}


def sensor_env(cfg, latency=(0, 0), **bias):
    r = cfg["randomization"]
    r["sensor_noise"], r["sensor_latency_steps"], r["sensor_bias"] = NO_NOISE, list(latency), {**NO_BIAS, **bias}
    env = ExoAssistEnv(cfg, seed=0)
    env.reset(seed=1, options={"task": "walk"})
    return env


def run(env, n=60):
    """(seen, true) sensor dicts after each of n steps."""
    seen, true = [], []
    for _ in range(n):
        env.step(np.zeros(4))
        seen.append(env.sensors)
        true.append(env.hm.sensors())
    return seen, true


def test_nominal_sensors_are_perfect(cfg):
    env = ExoAssistEnv(cfg, seed=0)
    env.reset(seed=0, options={"task": "walk", "nominal": True})
    seen, true = run(env, 5)
    for s, t in zip(seen, true):
        for k in t:
            np.testing.assert_array_equal(s[k], t[k])


def test_sensor_delay_shows_the_previous_reading(cfg):
    env = sensor_env(cfg, latency=(1, 1))
    seen, true = run(env)
    for k in range(1, len(seen)):
        np.testing.assert_allclose(seen[k]["q_exo"], true[k - 1]["q_exo"])
        np.testing.assert_allclose(seen[k]["gyro_pelvis"], true[k - 1]["gyro_pelvis"])


def test_encoder_offset_is_fixed_for_the_episode(cfg):
    env = sensor_env(cfg, encoder_deg=2.0)
    seen, true = run(env)
    err = np.degrees([s["q_exo"] - t["q_exo"] for s, t in zip(seen, true)])
    assert np.allclose(err, err[0])                          # same offset all episode
    assert np.all(np.abs(err[0]) <= 2.0) and len(set(np.round(err[0], 6))) == 4
    env.reset(seed=2, options={"task": "walk"})              # a new episode draws a new offset
    s, t = run(env, 1)
    assert not np.allclose(np.degrees(s[0]["q_exo"] - t[0]["q_exo"]), err[0])


def test_imu_tilt_rotates_but_keeps_the_reading_size(cfg):
    env = sensor_env(cfg, imu_tilt_deg=3.0)
    seen, true = run(env, 10)
    for s, t in zip(seen, true):
        a, b = s["acc_pelvis"], t["acc_pelvis"]
        assert np.isclose(np.linalg.norm(a), np.linalg.norm(b))
        angle = np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1)))
        assert angle <= 3.0 + 1e-6
    assert not np.allclose(seen[0]["acc_pelvis"], true[0]["acc_pelvis"])


def test_rotate_matches_a_quarter_turn():
    np.testing.assert_allclose(rotate(np.array([1.0, 0, 0]), np.array([0, 0, np.pi / 2])), [0, 1, 0], atol=1e-12)


def test_trunk_pitch_drifts_slowly_and_stays_small(cfg):
    env = sensor_env(cfg, pitch_drift_deg=1.0)
    seen, true = run(env, 300)
    err = np.degrees([s["trunk_pitch"] - t["trunk_pitch"] for s, t in zip(seen, true)])
    assert np.ptp(err) > 0.2                                  # it wanders...
    assert np.std(np.diff(err)) < 0.15                        # ...slowly (about 0.1 deg per step)
    assert np.max(np.abs(err)) < 5.0                          # ...and stays within a few degrees


@pytest.mark.parametrize("key", ["sensor_latency_steps", "sensor_bias"])
def test_old_configs_without_the_new_settings_still_work(cfg, key):
    del cfg["randomization"][key]
    env = ExoAssistEnv(cfg, seed=0)
    env.reset(seed=0, options={"task": "walk"})
    env.step(np.zeros(4))
