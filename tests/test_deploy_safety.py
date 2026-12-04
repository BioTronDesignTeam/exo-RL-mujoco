"""The real-exo loop (deploy/run_hardware.py): soft start/stop, reduced torque, watchdogs."""
import time

import numpy as np

from deploy.run_hardware import HardwareInterface, SafetyMonitor, run, torque_gain

CFG = {"control_dt": 0.01, "exo": {"max_torque": [40, 40, 40, 40]}}


class FakeController:
    """Always asks for 20 Nm on every joint."""
    cfg = CFG

    def reset(self):
        pass

    def step(self, s):
        return np.full(4, 20.0)


class FakeExo(HardwareInterface):
    def __init__(self, stamp_age=0.0, read_delay=0.0, stamp=True):
        self.sent, self.disabled = [], False
        self.stamp_age, self.read_delay, self.stamp = stamp_age, read_delay, stamp

    def connect(self):
        pass

    def read_sensors(self):
        time.sleep(self.read_delay)
        s = {"q_exo": np.zeros(4), "qd_exo": np.zeros(4), "trunk_pitch": 0.0}
        if self.stamp:
            s["stamp"] = time.perf_counter() - self.stamp_age
        return s

    def send_torque(self, tau):
        self.sent.append(np.asarray(tau).copy())

    def disable(self):
        self.disabled = True


def test_torque_ramps_up_and_down():
    exo = FakeExo()
    assert run(exo, FakeController(), duration=1.0, realtime=False, ramp=0.3) == ""
    tau = np.array(exo.sent)[:, 0]
    assert len(tau) == 100 and exo.disabled
    assert tau[0] < 1.0 and np.isclose(tau.max(), 20.0) and tau[-1] < 1.0
    assert np.all(np.diff(tau[:30]) >= 0) and np.all(np.diff(tau[-30:]) <= 0)


def test_torque_scale_runs_at_reduced_torque():
    exo = FakeExo()
    run(exo, FakeController(), duration=1.0, realtime=False, ramp=0.1, torque_scale=0.3)
    assert np.isclose(np.max(exo.sent), 6.0)


def test_torque_gain_never_exceeds_scale():
    t = np.linspace(0, 5, 501)
    g = [torque_gain(x, 5.0, 2.0, 0.5) for x in t]
    assert max(g) <= 0.5 and g[0] == 0.0 and np.isclose(g[-1], 0.0)


def test_stale_sensor_readings_stop_the_exo():
    exo = FakeExo(stamp_age=0.1)
    fault = run(exo, FakeController(), duration=1.0, realtime=False)
    assert "old" in fault and exo.sent == [] and exo.disabled


def test_missing_stamp_only_warns(capsys):
    exo = FakeExo(stamp=False)
    assert run(exo, FakeController(), duration=0.2, realtime=False, ramp=0.0) == ""
    assert "watchdog is off" in capsys.readouterr().out


def test_slow_loop_stops_the_exo():
    exo = FakeExo(read_delay=0.015)                    # 15 ms per tick > 10 ms period
    fault = run(exo, FakeController(), duration=2.0, realtime=True)
    assert "too slow" in fault and len(exo.sent) <= 6 and exo.disabled


def test_one_missed_deadline_is_tolerated():
    s = SafetyMonitor(CFG)
    assert [s.deadline(m) for m in (True, True, False, True)] == ["", "", "", ""]
