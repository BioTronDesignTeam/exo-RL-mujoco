# Open tasks

Pick one, put your name next to it, and read [CONTRIBUTING.md](../CONTRIBUTING.md) for where
things live.

## Simulation

- [ ] **Re-check a trained controller with the 10 ms human reaction delay** switched back on, to
  see whether it still helps a wearer who doesn't anticipate the exo perfectly.
- [ ] **Squat at beta 1:** pushing against the person doesn't raise their effort (the `xfail` in
  `tests/test_reward.py`). The warm-start teacher lowers nominal squat effort by only 7%
  (`tests/test_warmstart.py`).
- [ ] **Spikes in the walk motions.** The synthetic walk and backward walk have sudden jumps in
  knee acceleration (up to ~2600 rad/s²). Smooth them in `exo_rl/sim/reference.py`.
- [ ] **Real motions.** Replace the synthetic motions with recorded ones (see
  [simulation.md](simulation.md#motions)).
- [ ] **Randomization ranges.** Check `randomization:` in the config against real measurements
  (people's sizes, actuator delay, torque noise) once hardware data exists.
- [ ] **Motor rate limit.** The torque limit is 40 Nm (set). Check `exo.rate_limit` (1500 Nm/s)
  against the real motors.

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
