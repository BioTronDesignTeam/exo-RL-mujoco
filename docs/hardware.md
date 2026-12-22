# Running on the real exo

The controller runs on a Jetson Orin Nano through ROS 2, from the
[exo-ros](https://github.com/BioTronDesignTeam/exo-ros) repository. This repository trains and
exports it.

The `exo_policy` node in exo-ros loads the export with `deploy/controller.py` from this repository.
That uses the same code as in simulation (`exo_rl/control/`), so it behaves the same given the same
sensor readings. Keep `deploy/controller.py` and `exo_rl/control/` compatible with that node.

## Steps

1. **Pick and export the controller** for the real wearer's size:
   ```bash
   python scripts/final_check.py --run runs/mk1          # picks the best on new people -> final.pt
   python scripts/export_policy.py --run runs/mk1 --ckpt final.pt --height 1.78 --mass 72
   ```
2. **Connect the motor drivers in exo-ros.** The real motors (`hardware_type:=real`) are not
   implemented there yet. Joint angles and torques on the ROS topics must be in the controller's
   convention: hip_l, knee_l, hip_r, knee_r, + = flexion, 0 = standing straight.
3. **Check the motor signs.** The motor driver must convert between motor and body directions;
   `deploy/joint_map.py` has the formulas.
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
   - In simulation first, with the real ROS nodes:
     ```bash
     ros2 launch bringup_robot bringup.launch.py hardware_type:=sim \
         ml_repo:=/path/to/exo-RL-mujoco policy_export:=/path/to/exo-RL-mujoco/runs/mk1/export
     ```
   - Then on the exo at reduced torque: start with a low `blend_ratio` and raise it step by step.

To set up the Jetson, see `docs/jetson.md` in exo-ros.

## Safety

Always keep torque limits in the motor firmware and a hardware emergency stop. The software safety
checks (torque, rate and position limits, stale commands, emergency stop) are in `exo_controller`
in exo-ros and are only a second layer. It has no joint speed limit yet.
