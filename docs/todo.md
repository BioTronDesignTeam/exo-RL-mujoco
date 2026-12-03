# Open tasks

Pick one, put your name next to it, and read [CONTRIBUTING.md](../CONTRIBUTING.md) for where
things live.

## Simulation

- [ ] **Make exo help reduce muscle effort on high knees.** Most important open problem.
  - **Fixed for squat:** the simulated person used to react to the exo 10 ms late, which made
    the hip muscles fight knee assistance. With the delay removed, helpful exo torque lowers
    hip + knee effort on squat by 23–44%.
  - **Still open:** on high knees, helpful torque barely helps (−3%) or hurts (+5%). The
    warm-start teacher lowers squat effort by only 7%.
  - **To check later:** evaluate a trained controller with the 10 ms delay switched back on,
    to see whether it still helps a wearer who doesn't anticipate the exo perfectly.

  The tests marked `xfail` in `tests/test_reward.py` and `tests/test_warmstart.py` track these.
- [ ] **Fix the backward walk → high knees switch.** The person loses track of the motion during
  the blend (`tests/test_sim.py::test_task_transition`). Training can still pick this pair.
- [ ] **Real motions.** Replace the synthetic motions with recorded ones (see
  [simulation.md](simulation.md#motions)).
- [ ] **Randomization ranges.** Check `randomization:` in the config against real measurements
  (people's sizes, actuator delay, torque noise) once hardware data exists.
- [ ] **Motor limits.** The URDF's 10 Nm limit looks like a CAD-exporter default. Set the real
  values.

## Training

- [ ] **Re-run the benchmark** in [training.md](training.md#benchmark) on the current person, with
  3 seeds each.
- [ ] **Improve quick steps.** It was the weakest task. Try a stronger teacher for it, or
  reward shaping.
- [ ] **Tune the warm start.** Try different `agent.bc_weight`, `bc_decay_steps` and
  `actor_freeze_steps`.
- [ ] **Smaller networks.** Check whether `agent.hidden=[128,128]` trains faster without getting
  worse.
- [ ] **GPU simulation.** Port the simulation to MuJoCo MJX or Warp to run hundreds of
  simulations at once. The muscle controller (`exo_rl/sim/muscle_human.py`) would need to be
  rewritten for batches.

## Evaluation

- [ ] **Random people during training.** `evaluate.py --randomized N` exists; add the same check
  to the evaluation that runs during training.

## Hardware

- [ ] **Hardware interface.** Fill in `HardwareInterface` in `deploy/run_hardware.py`.
- [ ] **Calibration.** Set encoder zero offsets and verify motor signs on the real exo.
- [ ] **First tests.** Run an exported controller at reduced torque, with firmware limits and an
  emergency stop.

## Tooling

- [ ] **macOS.** Test the live window with `mjpython` (`view.py`, `watch_training.py`).
- [ ] **Linux servers.** Test video recording without a screen (`MUJOCO_GL=egl` or `osmesa`).
