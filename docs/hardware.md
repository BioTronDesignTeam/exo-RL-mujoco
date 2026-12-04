# Running on the real exo

The controller that runs on the exo uses the same code as in simulation (`exo_rl/control/`), so
it behaves the same given the same sensor readings.

## Steps

1. **Pick and export the controller** for the real wearer's size:
   ```bash
   python scripts/final_check.py --run runs/mk1          # picks the best on new people -> final.pt
   python scripts/export_policy.py --run runs/mk1 --ckpt final.pt --height 1.78 --mass 72
   ```
2. **Connect your motor drivers.** Fill in `HardwareInterface` in `deploy/run_hardware.py`:
   `connect`, `read_sensors`, `send_torque` and `disable`.
3. **Check the motor signs.** `deploy/joint_map.py` converts between motor and body directions.
   The signs come from the URDF: `python scripts/exo_info.py` prints them, and the export saves
   them in `deploy_config.json`. For the FA900: hip_l −1, knee_l +1, hip_r +1, knee_r −1.
   Verify them on the real exo.
4. **Calibrate the zero positions** of the encoders in `configs/exo_mk1_fa900.yaml`
   (`motor_zero_offsets`). The controller is trained to tolerate errors up to ±2° on the encoders,
   ±3° of IMU mounting tilt and 10 ms of sensor delay (`randomization.sensor_bias`,
   `sensor_latency_steps`). Stay within that, or widen the ranges and retrain.
5. **Match your actuators.** Set `exo.max_torque`, `exo.rate_limit` and `sim.control_dt` to
   the real values, and retrain if they changed.
6. **Test step by step.**
   - Practice run against the simulator:
     ```bash
     python -m deploy.run_hardware --export runs/mk1/export --sim
     ```
   - Then on the exo at reduced torque: `--torque-scale 0.3`, raised step by step. Torque always
     fades in and out over 2 s (`--ramp`). `read_sensors()` must return a `stamp`
     (`time.perf_counter()` of the reading) so the stale-sensor watchdog works.

## Safety

Always keep torque limits in the motor firmware and a hardware emergency stop. The safety
checks in the Python code are only a second layer.
