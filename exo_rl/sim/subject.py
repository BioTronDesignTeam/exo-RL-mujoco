"""The pilot: joint names, subject parameters, and leg segment data.

Shared by the MyoLeg model (myo_model.py), the env, and the hardware export
(scripts/export_policy.py), which sizes the exo's gravity feedforward for a real pilot from
Winter's anthropometric ratios (segment_info).
"""
from __future__ import annotations

from dataclasses import dataclass, field

HUMAN_JOINTS = ["hip_l", "knee_l", "ankle_l", "hip_r", "knee_r", "ankle_r"]
EXO_JOINTS = ["hip_l", "knee_l", "hip_r", "knee_r"]
IMU_SITES = ["pelvis", "thigh_l", "thigh_r"]

# Winter (2009): (mass fraction of body mass, length fraction of body height)
WINTER = {
    "thigh": (0.100, 0.245),
    "shank": (0.0465, 0.246),
    "foot": (0.0145, 0.152),
}
TRUNK_LEN_FRAC = 0.35
ANKLE_HEIGHT_FRAC = 0.039


@dataclass
class SubjectParams:
    height: float = 1.75            # m (MyoLeg's legs have a fixed size: height sets the trunk length)
    mass: float = 75.0              # kg (pilot only, without payload)
    payload_mass: float = 11.34     # kg (25 lb). 0 disables the payload.
    payload_offset: tuple = (-0.12, 0.0, 0.40)  # m, relative to the hip centers' midpoint (on the exo waist band)
    floor_friction: float = 1.0
    timestep: float = 0.002
    exo: object = None              # ExoHardware (exo_rl/sim/exo_hardware.py) or None
    exo_mass_scale: float = 1.0
    exo_quality: str = "lo"         # "lo" meshes for training, "hi" for viewing


@dataclass
class SegmentInfo:
    """Segment inertial data used by the analytic feedforward in control/torque_pipeline.py."""
    thigh_mass: float
    thigh_len: float
    thigh_com: float        # distance hip -> thigh COM
    shank_foot_mass: float
    shank_len: float
    shank_foot_com: float   # distance knee -> combined shank+foot COM
    leg_len: float
    extras: dict = field(default_factory=dict)


def segment_info(p: SubjectParams) -> SegmentInfo:
    """Leg segments of a pilot of p.height / p.mass from Winter's ratios (for the hardware export)."""
    m_t, l_t = WINTER["thigh"][0] * p.mass, WINTER["thigh"][1] * p.height
    m_s, l_s = WINTER["shank"][0] * p.mass, WINTER["shank"][1] * p.height
    m_f = WINTER["foot"][0] * p.mass
    ha = ANKLE_HEIGHT_FRAC * p.height
    # Winter COM locations: thigh 0.433 from proximal, shank 0.433 from proximal.
    com_s = 0.433 * l_s
    com_sf = (m_s * com_s + m_f * (l_s + 0.5 * ha)) / (m_s + m_f)
    return SegmentInfo(
        thigh_mass=m_t, thigh_len=l_t, thigh_com=0.433 * l_t,
        shank_foot_mass=m_s + m_f, shank_len=l_s, shank_foot_com=com_sf,
        leg_len=l_t + l_s + ha,
    )
