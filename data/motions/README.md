# Motion data

One folder per task. Each holds the cycle the human model plays in training, and the raw
recording it was made from.

```
data/motions/
  squat/
    gatech_ab01.csv               <- training cycle (one loop, made by scripts/prepare_motions.py)
    recordings/
      gatech_ab01.csv             <- raw recording (12.5 s continuous trial)
      gatech_ab01.json            <- where it came from: source URL, hash, units, limitations
  high_knees/      same layout
  backward_walk/   same layout
  walk/            same layout
  quick_steps/
    recordings/                   <- two near matches (tire run, obstacle walk); no training cycle yet,
                                     the tire run was too irregular to average. Synthetic motion used.
  sources/
    catalog.json                  <- index of all recordings, with hashes
    gatech_ab01.json / .md        <- how the gatech_ab01 cycles were made and checked, attribution
    full_collection.md            <- the larger 1.6 GB collection these came from (kept locally)
  example_walk.csv                <- format example (synthetic, not real data)
```

File names say who was recorded: `gatech_ab01` = Georgia Tech 2023 dataset, subject AB01.

## Which motions training uses

`configs/default.yaml`:

```yaml
tasks:
  data_dir: data/motions
  source: gatech_ab01     # loads data/motions/<task>/gatech_ab01.csv
```

A task without that file uses its synthetic motion (`exo_rl/sim/reference.py`). All synthetic:
`--set tasks.data_dir=null`.

## Adding a recording

1. Put the raw trial in `<task>/recordings/<name>.csv` and add an entry to `sources/catalog.json`
   (path, hash, source, license).
2. Add the task to `TASKS` in `scripts/prepare_motions.py` and run it:
   `python scripts/prepare_motions.py --name <name>`. It writes `<task>/<name>.csv` for each task
   the human model can perform, and a report in `sources/<name>.json/.md`.
3. Train with `--set tasks.source=<name>`.

## Cycle format

Each training cycle holds **one full cycle**, which is looped:

| column | unit | sign |
|---|---|---|
| `time` | s | starts anywhere; the span is one period |
| `hip_l`, `hip_r` | deg | + = flexion |
| `knee_l`, `knee_r` | deg | + = flexion |
| `ankle_l`, `ankle_r` | deg | + = dorsiflexion |
| `trunk` (optional) | deg | + = forward lean |

`scripts/prepare_motions.py` (logic in `exo_rl/motion_data.py`) makes one from a long recording:
it averages the repeats, smooths and loops the cycle, keeps it inside the human model's joint
range, and checks that the human model can perform it (keeping the feet flat if the recorded ankles
fail). If you make one by hand:

- Average several cycles and make the first and last rows match, or you'll get a jump.
- Low-pass filter (~6 Hz) before exporting; the human model differentiates twice.
- Sample at 500 Hz or more. The table is interpolated linearly and differentiated over 2 ms, so at
  100–200 Hz most of the acceleration fed to the human model is interpolation noise.
- Stay inside the human model's joint range (MyoLeg: knee 0–120, ankle −40–30, hip −30–120 deg).
- Use joint angles from IMU/mocap inverse kinematics (e.g. OpenSim IK or AddBiomechanics).
- Record the pilot's height and mass alongside each file.

## Attribution

Georgia Tech recordings: Scherpereel K, et al. A human lower-limb biomechanics and wearable sensors
dataset during cyclic and non-cyclic activities. Georgia Tech, 2023.
https://doi.org/10.35090/gatech/70296. CC BY 4.0; the training cycles are modified as described in
`sources/gatech_ab01.md`.
