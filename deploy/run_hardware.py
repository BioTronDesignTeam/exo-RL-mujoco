"""Real-time control loop for the physical exoskeleton.

    python -m deploy.run_hardware --export runs/mk1/export --sim     # dry run against the simulator
    python -m deploy.run_hardware --export runs/mk1/export --torque-scale 0.3   # real exo, first tests

To connect your hardware, implement HardwareInterface for your motor drivers / IMUs
(or a ROS 2 node that publishes/subscribes the same fields). read_sensors() must return
the same dict layout as MyoHumanExoModel.sensors():

    q_exo[4], qd_exo[4]      rad, rad/s   order hip_l, knee_l, hip_r, knee_r; + = flexion
    trunk_pitch              rad          + = forward lean (from pelvis IMU orientation filter)
    gyro_pelvis/thigh_l/thigh_r[3]  rad/s  in the IMU frame (x forward, z up when standing)
    acc_pelvis/thigh_l/thigh_r[3]   m/s^2  specific force, same frames
    stamp                    s      time.perf_counter() when the readings were taken (watchdog)

Sign conventions and frames MUST match the simulator; verify them one sensor at a time
with the exo unpowered before closing the loop. Use deploy.joint_map.MotorMap (signs are
exported in deploy_config.json) to convert encoder readings to the human convention and
torque commands back to motor convention inside your HardwareInterface:

    mmap = MotorMap.from_config(ctrl.cfg)
    q_exo  = mmap.q_to_human(encoders)        # in read_sensors()
    motor_cmd = mmap.tau_to_motor(tau)        # in send_torque()

Safety: the checks here are a second layer on top of the pipeline's limits. The motor
drivers/firmware must enforce their own torque limits and a hardware e-stop.
  * soft start / stop: torque ramps up over --ramp seconds and back down at the end
  * --torque-scale: run at a fraction of the trained torque (first tests on a person)
  * watchdog: stops if the sensor readings are older than 30 ms (needs "stamp"), or the loop
    misses its deadline 5 ticks in a row
  * stops on joint limits, joint speed, non-finite values, or torque above exo.max_torque
On any fault the loop stops at once and disable() is called (no ramp down).
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from deploy.controller import DeployController


class HardwareInterface:
    """Implement these four methods for your exoskeleton."""

    def connect(self):
        raise NotImplementedError

    def read_sensors(self) -> dict:
        raise NotImplementedError

    def send_torque(self, tau: np.ndarray):
        raise NotImplementedError

    def disable(self):
        """Zero torque / power stage off. Must be safe to call at any time."""
        raise NotImplementedError


class SimHardware(HardwareInterface):
    """Stands in for the real exo using the training simulator (no randomization), with the
    trained run's config when it can be found (deploy_config.json "source"), else the default."""

    SCALE = 1000.0

    def __init__(self, task: str = "squat", run_dir: str | None = None):
        from exo_rl.envs.exo_env import ExoAssistEnv
        from exo_rl.utils import load_config
        path = os.path.join(run_dir, "config.yaml") if run_dir else ""
        cfg = load_config(path if os.path.exists(path) else "configs/default.yaml")
        cfg["randomization"]["enabled"] = False
        self.env = ExoAssistEnv(cfg, seed=0)
        self.task = task
        self.pending = np.zeros(4)

    def connect(self):
        self.env.reset(options={"task": self.task, "nominal": True})
        # Drive the env with torques instead of actions: make its own pipeline a pass-through
        # (action = tau / SCALE), since the deploy controller already applied the real pipeline.
        p = self.env.pipeline
        p.alpha, p.action_scale = 0.0, np.full(4, self.SCALE)
        p.tau_max, p.rate_limit, p.directions = np.full(4, 1e6), 1e12, ["both"] * 4

    def read_sensors(self) -> dict:
        return {**self.env.sensors, "stamp": time.perf_counter()}

    def send_torque(self, tau):
        self.env.step(np.asarray(tau) / self.SCALE)

    def disable(self):
        pass


class SafetyMonitor:
    def __init__(self, deploy_cfg: dict, joint_limits_deg=((-30, 120), (-5, 130)) * 2,
                 max_velocity=12.0, max_sensor_age=0.03, max_overruns=5):
        self.tau_max = np.asarray(deploy_cfg["exo"]["max_torque"], dtype=float)
        self.limits = np.radians(np.asarray(joint_limits_deg, dtype=float))
        self.max_velocity = max_velocity
        self.max_sensor_age = max_sensor_age      # s; older readings = a stuck sensor or bus
        self.max_overruns = max_overruns          # missed deadlines in a row before stopping
        self.overruns_in_a_row = 0

    def deadline(self, missed: bool) -> str:
        """Call once per tick: whether the loop missed its deadline. Returns a fault or ""."""
        self.overruns_in_a_row = self.overruns_in_a_row + 1 if missed else 0
        if self.overruns_in_a_row >= self.max_overruns:
            return f"control loop too slow: {self.overruns_in_a_row} missed deadlines in a row"
        return ""

    def check(self, s: dict, tau: np.ndarray, now: float | None = None) -> str:
        q, qd = np.asarray(s["q_exo"]), np.asarray(s["qd_exo"])
        if "stamp" in s:
            age = (time.perf_counter() if now is None else now) - float(s["stamp"])
            if age > self.max_sensor_age:
                return f"sensor readings are {1000 * age:.0f} ms old"
        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(tau))):
            return "non-finite value"
        if np.any(q < self.limits[:, 0]) or np.any(q > self.limits[:, 1]):
            return f"joint limit exceeded: {np.degrees(q).round(1)}"
        if np.any(np.abs(qd) > self.max_velocity):
            return f"joint velocity too high: {qd.round(1)}"
        if np.any(np.abs(tau) > self.tau_max + 1e-6):
            return f"torque above limit: {tau.round(1)}"
        return ""


def torque_gain(t: float, duration: float, ramp: float, scale: float) -> float:
    """scale x soft start/stop: 0 -> 1 over the first `ramp` seconds, 1 -> 0 over the last."""
    if ramp <= 0:
        return scale
    return scale * float(np.clip(min(t / ramp, (duration - t) / ramp), 0.0, 1.0))


def run(hw: HardwareInterface, ctrl: DeployController, duration: float, realtime: bool = True,
        ramp: float = 2.0, torque_scale: float = 1.0) -> str:
    """Run the loop for `duration` seconds. Returns the fault that stopped it, or "" if none."""
    dt = float(ctrl.cfg["control_dt"])
    safety = SafetyMonitor(ctrl.cfg)
    hw.connect()
    ctrl.reset()
    overruns, n, fault, k = 0, int(duration / dt), "", -1
    ramp = min(ramp, duration / 2)
    next_tick = time.perf_counter()
    try:
        for k in range(n):
            s = hw.read_sensors()
            received = time.perf_counter()               # sensor age is judged on arrival
            if k == 0 and "stamp" not in s:
                print("[safety] WARNING: read_sensors() gives no 'stamp'; the stale-sensor watchdog is off")
            tau = ctrl.step(s) * torque_gain((k + 1) * dt, duration, ramp, torque_scale)
            fault = safety.check(s, tau, now=received)
            if fault:
                break
            hw.send_torque(tau)
            if realtime:
                next_tick += dt
                slack = next_tick - time.perf_counter()
                if slack > 0:
                    time.sleep(slack)
                else:
                    overruns += 1
                fault = safety.deadline(slack <= 0)
                if fault:
                    break
            if k % int(1.0 / dt) == 0:
                print(f"[run] t={k * dt:5.1f}s tau={np.round(tau, 1)}")
    finally:
        hw.disable()
    if fault:
        print(f"[safety] {fault} at tick {k}: disabled")
    print(f"[run] finished; {overruns} deadline overruns out of {k + 1} ticks")
    return fault


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True, help="folder from scripts/export_policy.py")
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--sim", action="store_true", help="dry run against the simulator")
    ap.add_argument("--task", default="squat")
    ap.add_argument("--torque-scale", type=float, default=1.0,
                    help="fraction of the trained torque, e.g. 0.3 for first tests on a person")
    ap.add_argument("--ramp", type=float, default=2.0, help="soft start/stop time in seconds")
    args = ap.parse_args()
    if not 0.0 < args.torque_scale <= 1.0:
        raise SystemExit("--torque-scale must be in (0, 1]")
    ctrl = DeployController.from_export(args.export)
    if args.sim:
        hw = SimHardware(args.task, ctrl.cfg.get("source", {}).get("run"))
    else:
        raise SystemExit("Implement HardwareInterface for your exo in deploy/run_hardware.py first.")
    run(hw, ctrl, args.duration, realtime=not args.sim, ramp=args.ramp, torque_scale=args.torque_scale)


if __name__ == "__main__":
    main()
