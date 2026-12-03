# Open tasks

Pick one, put your name next to it, and read [CONTRIBUTING.md](../CONTRIBUTING.md) for where
things live.

## Simulation

- [ ] **Make exo help reduce muscle effort.** This is the most important open problem. Right now:
  - On squat, an exo that supplies half the torque the person needs doesn't lower effort.
    Supplying all of it does.
  - On high knees, any exo torque raises effort.
  - The warm-start teacher doesn't lower squat effort either.

  A first lead: on squat, the torque the person "needs" (`tau_needed` in
  `exo_rl/sim/muscle_human.py`) is about 35 Nm at the exo joints, but the muscles only produce
  about 6 Nm. If that estimate is too high, the exo pushes harder than the muscles were working,
  and they end up fighting it. The tests marked `KNOWN_MYO_ISSUE` in `tests/test_reward.py` and
  `tests/test_warmstart.py` will start passing once this is fixed.
- [ ] **Fix the backward walk → high knees switch.** The person loses track of the motion during
  the blend (`KNOWN_FAILING_TRANSITIONS` in `tests/test_sim.py`). Training can still pick this pair.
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
