"""Domain randomization, including the payload.

Sampled once per episode. Ranges live in configs/*.yaml under `randomization`.
Center the actuator/sensor ranges on values measured from your hardware (system ID)
before trusting them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..sim.subject import IMU_SITES

IMUS = tuple(IMU_SITES)


@dataclass
class SensorBias:
    """Sensor errors that stay fixed for a whole episode (real calibration and mounting errors),
    on top of the per-step jitter in EpisodeParams.sensor_noise. All zero = perfect sensors."""
    encoder: np.ndarray = field(default_factory=lambda: np.zeros(4))      # rad, zero-offset error per joint
    imu_tilt: dict = field(default_factory=lambda: {k: np.zeros(3) for k in IMUS})   # rotation vector, rad
    gyro: dict = field(default_factory=lambda: {k: np.zeros(3) for k in IMUS})       # rad/s
    pitch: float = 0.0           # rad, trunk-pitch estimate offset
    pitch_drift: float = 0.0     # rad, size of the slow wander of the trunk-pitch estimate


@dataclass
class EpisodeParams:
    height: float
    mass: float
    payload_mass: float
    payload_offset: tuple
    floor_friction: float
    human_gain_scale: float
    exo_adaptation: float        # beta in sim/muscle_human.py
    latency_steps: int           # actuator delay in control steps
    torque_noise_frac: float
    sensor_noise: dict
    exo_mass_scale: float = 1.0  # CAD exo link masses/inertias (if exo_hardware is enabled)
    tempo: float = 1.0           # motion pace: 1.2 = 20% faster than the motion's normal pace
    sensor_latency_steps: int = 0   # sensor delay in control steps (what the controller sees is this old)
    sensor_bias: SensorBias = field(default_factory=SensorBias)


def nominal(cfg: dict) -> EpisodeParams:
    subj, pay, sim, hum = cfg["subject"], cfg["payload"], cfg["sim"], cfg["human"]
    return EpisodeParams(
        height=subj["height"], mass=subj["mass"],
        payload_mass=pay["mass"] if pay["enabled"] else 0.0,
        payload_offset=tuple(pay["offset"]),
        floor_friction=sim["floor_friction"],
        human_gain_scale=1.0, exo_adaptation=hum.get("exo_adaptation", 1.0),
        latency_steps=0, torque_noise_frac=0.0,
        sensor_noise={"angle": 0.0, "velocity": 0.0, "gyro": 0.0, "accel": 0.0},
        exo_mass_scale=float((cfg.get("exo_hardware") or {}).get("mass_scale", 1.0)),
    )


def sample(cfg: dict, rng: np.random.Generator) -> EpisodeParams:
    p = nominal(cfg)
    r = cfg.get("randomization", {})
    if not r.get("enabled", False):
        return p

    def u(key, default):
        lo, hi = r.get(key, default)
        return float(rng.uniform(lo, hi))

    p.height = u("height", [p.height, p.height])
    p.mass = u("mass", [p.mass, p.mass])
    if p.payload_mass > 0:
        p.payload_mass *= u("payload_mass_scale", [1.0, 1.0])
        off = float(r.get("payload_offset_m", 0.0))
        p.payload_offset = tuple(np.asarray(p.payload_offset) + rng.uniform(-off, off, 3) * [1, 0, 1])
    p.floor_friction = u("floor_friction", [p.floor_friction, p.floor_friction])
    p.human_gain_scale = u("human_gain_scale", [1.0, 1.0])
    p.exo_adaptation = u("exo_adaptation", [p.exo_adaptation, p.exo_adaptation])
    lo, hi = r.get("latency_steps", [0, 0])
    p.latency_steps = int(rng.integers(lo, hi + 1))
    p.torque_noise_frac = float(r.get("torque_noise_frac", 0.0))
    p.sensor_noise = dict(r.get("sensor_noise", p.sensor_noise))
    p.exo_mass_scale *= u("exo_mass_scale", [1.0, 1.0])     # CAD uncertainty around the design mass
    p.tempo = u("tempo", [1.0, 1.0])                         # later draws: earlier ones stay as before
    lo, hi = r.get("sensor_latency_steps", [0, 0])
    p.sensor_latency_steps = int(rng.integers(lo, hi + 1))
    b = r.get("sensor_bias") or {}
    sym = lambda x, n=None: rng.uniform(-x, x, n)  # noqa: E731
    p.sensor_bias = SensorBias(
        encoder=np.radians(sym(float(b.get("encoder_deg", 0.0)), 4)),
        imu_tilt={k: _random_tilt(rng, np.radians(float(b.get("imu_tilt_deg", 0.0)))) for k in IMUS},
        gyro={k: sym(float(b.get("gyro", 0.0)), 3) for k in IMUS},
        pitch=float(np.radians(sym(float(b.get("pitch_deg", 0.0))))),
        pitch_drift=float(np.radians(float(b.get("pitch_drift_deg", 0.0)))))
    return p


def _random_tilt(rng, max_angle: float) -> np.ndarray:
    """Rotation vector: a random axis, angle uniform in [0, max_angle]."""
    axis = rng.normal(size=3)
    return axis / np.linalg.norm(axis) * rng.uniform(0.0, max_angle)


def rotate(v: np.ndarray, rotvec: np.ndarray) -> np.ndarray:
    """Rotate v by a rotation vector (Rodrigues)."""
    angle = float(np.linalg.norm(rotvec))
    if angle == 0.0:
        return v
    k = rotvec / angle
    return v * np.cos(angle) + np.cross(k, v) * np.sin(angle) + k * (k @ v) * (1 - np.cos(angle))
