# Simulation

- [The virtual person](#person)
- [Tasks](#tasks)
- [Using recorded motions](#motions)
- [The exo model](#exo)
- [Randomization](#randomization)
- [Good to know](#good-to-know)

---

<a id="person"></a>
## The virtual person

The person is **MyoLeg**: two legs and a pelvis with 80 muscles, from the `myo-sim` package
(installed with `requirements.txt`). We add a simple rigid upper body, the 25 lb payload the ACE
rules require, and the exo.

**How it moves.** Every 2 ms, the person works out which muscle activations make its joints follow
the reference motion (`exo_rl/sim/muscle_human.py`). If the exo pushes in the right direction, the
person needs less from their muscles.

**Effort** is the average of each muscle's activation squared. Lower is better.

- The reward only counts the **hip and knee muscles** (quads, hamstrings, glutes, hip flexors,
  adductors), the ones the exo can help (`reward.effort_groups`).
- Evaluation also reports **whole-body effort**, all 80 muscles. If hip + knee effort drops
  but whole-body effort rises, the controller is shifting work onto the ankles or feet.
- The toe muscles are oddly busy (40–55% during a squat), because the model holds the toes
  rigid. That's another reason the reward leaves them out.

**Things to know:**

- **Leg size is fixed.** Changing the person's height only changes the upper body.
- **Hip helper.** The muscles alone can't keep the hips from rotating and spreading sideways while
  squatting or stepping. A small helper torque holds them in place. Evaluation reports it as
  `hip_reserve_nm`. Settings: `human.muscle.hip_reserve` and `hip_reserve_max_nm`.
- **Balance helpers.** The model has no upper body or arms to balance with, so helper forces
  keep the trunk upright and the forward speed on track. On high knees and quick steps they are
  large (around 300 Nm to hold the trunk).
- **Helpers cost reward.** A real person's muscles would do the helpers' work, so the reward
  charges for them (`reward.w_helpers`, measured in body-weight units). Otherwise the controller
  could "save effort" by pushing work onto free help. Evaluation reports it as `helpers`.
  On high knees and quick steps, exo help makes the helpers work harder; this is part of why
  those tasks are hard.
- **Speed.** About 90 simulation steps per second.

All person settings are under `human:` in `configs/default.yaml`.

> An earlier, simpler torque-driven person was removed. Run folders trained on it have
> `human.model: torque` in their `config.yaml` and can no longer be loaded.

---

<a id="tasks"></a>
## Tasks

| Task | Moves | Trained by default | Normal pace | Notes |
|---|---|---|---|---|
| `squat` | in place | yes | 2.5 s per squat | ACE section 1 |
| `high_knees` | in place | yes | 60 lifts/min per leg | ACE section 2 |
| `quick_steps` | in place | yes | 92 steps/min per leg | ACE section 3 |
| `backward_walk` | backward | yes | 1.3 s per stride | ACE section 4 |
| `walk` | forward | yes | 1.1 s per stride | |
| `high_knees_travel` | forward | no | 0.9 s per stride | High knees while moving forward |
| `jog` | forward | no | 0.75 s per stride | Running with one foot always down |

- **Medium paces on purpose.** The exo (40 Nm, real mass) is meant to help across everyday-to-brisk
  speeds, not sprint drills. At faster paces (the old 86 high-knee lifts/min) the virtual person
  can't keep up with the motion, and 40 Nm makes no difference.
- **Pace varies in training:** each episode plays the motions 20% slower to 20% faster
  (`randomization.tempo`), so the controller learns to help across a range of speeds.

- **Train on more or fewer tasks:** change `tasks.names` in the config.
- **Chained tasks:** 30% of training episodes chain several tasks, blending from one to the next
  over 0.5 s (`tasks.circuit_prob`, `tasks.blend_seconds`). Pairs listed in
  `tasks.forbidden_transitions` are never chained.

---

<a id="motions"></a>
## Using recorded motions

By default the tasks use **recorded motions** from `data/motions/<task>/gatech_ab01.csv` (Georgia
Tech 2023 dataset, subject AB01, CC BY 4.0; one folder per task, see `data/motions/README.md`): squat 1.9 s, high knees 0.65 s, backward walk 1.3 s, walk 1.1 s.
`quick_steps` has no recording and stays synthetic. Checked in our simulation: the person tracks
every motion (hip error 1-3 deg), and exo help lowers effort.

- **All synthetic:** `--set tasks.data_dir=null` (motions in `exo_rl/sim/reference.py`).
- **Other recordings:** put the raw trial in `data/motions/<task>/recordings/`, run
  `scripts/prepare_motions.py --name <name>` to turn it into a clean, looping cycle, and train with
  `--set tasks.source=<name>` (steps in `data/motions/README.md`).

A task without a CSV keeps its synthetic motion. The "Normal pace" column above is for the
synthetic motions.

---

<a id="exo"></a>
## The exo model

The exo is described in `configs/exo_mk1_fa900.yaml`, which points to its URDF and meshes in
`assets/exo_mk1_fa900/`. Its parts ride on the person's pelvis, thighs and shins with their real
CAD masses. Motors at both hips and knees apply the controller's torque.

To check the model, run `python scripts/exo_info.py`. It prints masses, how well the exo's joints
line up with the person's, and the motor signs.

**A new CAD export:**

```bash
python scripts/prepare_urdf.py <SolidWorks export folder> assets/<name>
```

This makes a MuJoCo-ready copy with simplified meshes. Then write a spec like
`configs/exo_mk1_fa900.yaml` and point `exo_hardware.spec` in the config at it.

---

<a id="randomization"></a>
## Randomization

So the controller doesn't rely on one perfect person or perfect hardware, every training episode
draws new values (`randomization:` in the config):

| What varies | Range |
|---|---|
| Person: height, weight, strength | 1.60–1.90 m, 55–95 kg, ±20% |
| How well the person cooperates with the exo (`beta`) | 0.6–1.0 |
| Pace of the motions | 20% slower to 20% faster |
| Payload, floor friction, exo mass | small ranges |
| Motor delay, torque error | 0–20 ms, ±5% |
| Sensor delay | 0–10 ms |
| Sensor jitter | new every step |
| Sensor errors fixed for the episode | encoder zero ±2°, IMU tilt ±3°, gyro bias, trunk-angle offset ±2° plus a slow ~1° drift |

These ranges are educated guesses. Once the real exo is measured, center them on the measured
values (see [todo.md](todo.md)).

---

<a id="good-to-know"></a>
## Good to know

- **Compare, don't read absolute numbers.** Look at effort with the exo vs. without it.
- **Wearing the exo costs effort.** Its weight makes the person work harder when it's switched
  off. The controller has to make up for that before the wearer comes out ahead.
- **Motor limit:** 40 Nm per joint, the real hardware limit (`exo.max_torque`). The URDF says
  100 Nm, a CAD-exporter default that isn't used.
- **Placeholders:** the synthetic motions.
