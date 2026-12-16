# Commands

Every script, what it does, and its options. Run them from the repository folder.

- [train.py](#train) · [pretrain_bc.py](#pretrain_bc) · [view.py](#view) · [watch_training.py](#watch_training)
- [plot_training.py](#plot_training) · [evaluate.py](#evaluate) · [final_check.py](#final_check) ·
  [export_policy.py](#export_policy)
- [exo_info.py](#exo_info) · [run_hardware.py](#run_hardware) · [tests](#tests)

Every script that takes `--config` and `--set` works the same way: `--config` picks a settings file
(default `configs/default.yaml`), and `--set KEY=VALUE` changes one setting, e.g.
`--set train.num_envs=4`. You can repeat `--set`.

---

<a id="train"></a>
## `scripts/train.py`: train a controller

```bash
python scripts/train.py --name mk1 --max-minutes 60
```

| Option | Default | What it does |
|---|---|---|
| `--name NAME` | the current time | Saves to `runs/NAME/` |
| `--max-minutes N` | no limit | Stop after N minutes and save |
| `--resume` | off | Continue `runs/NAME/` where it stopped |
| `--init-from FILE` | | Start from an existing controller instead of from scratch (see [training.md](training.md#warm-start)) |
| `--init-buffer FILE` | | Start with saved experience, e.g. `bc_buffer.npz` from `pretrain_bc.py` |

It saves into `runs/NAME/`:

- `config.yaml`: the settings used
- `episodes.csv`: reward details for every episode
- `eval.csv`: effort reduction per task at each evaluation
- `checkpoints/`: saved controllers (`best.pt`, `latest.pt`, `step_N.pt`)
- `resume/`: what `--resume` needs

Training has no window. To watch it while it runs, use `watch_training.py` in another terminal.

---

<a id="pretrain_bc"></a>
## `scripts/pretrain_bc.py`: give training a head start

```bash
python scripts/pretrain_bc.py --name bc
```

The simulator knows how much torque the person needs. A "teacher" uses that knowledge to help, and
a controller learns to copy the teacher using only the sensors the real exo has. That gives
training a good starting point. See [training.md](training.md#warm-start).

| Option | Default | What it does |
|---|---|---|
| `--name NAME` | the current time | Saves to `runs/NAME/` |
| `--steps N` | `200000` | How much data to collect |
| `--epochs N` | `warmstart.epochs` | Training passes after each collection round |
| `--teacher-fraction K` | `warmstart.teacher_fraction` | Share of the needed torque the teacher supplies |

It writes `runs/NAME/checkpoints/bc.pt` and prints how well the teacher and the copy do per task.

---

<a id="view"></a>
## `scripts/view.py`: watch the simulation or record a video

```bash
python scripts/view.py --task squat                          # exo switched off
python scripts/view.py --run runs/mk1 --task walk            # a trained controller drives the exo
python scripts/view.py --task squat --record squat.mp4       # save a video, no window
```

| Option | Default | What it does |
|---|---|---|
| `--task NAME` | `squat` | A task from [simulation.md](simulation.md#tasks), or `circuit` for the whole ACE course |
| `--run PATH` | | Use this run's controller |
| `--ckpt FILE` | `best.pt` | Which saved controller in the run |
| `--mode` | `policy` with `--run`, else `off` | `policy`, `off` (no exo torque) or `feedforward` (simple gravity help only) |
| `--camera` | `track` | `track` follows the person; `fixed` is a still side view |
| `--speed X` | `1.0` | Playback speed (`0.25` = slow motion) |
| `--seconds N` | until closed | Stop after N seconds |
| `--no-exo` | off | The person without the exo |
| `--randomize` | off | A random person instead of the standard one |
| `--seed N` | `0` | Random seed |
| `--record FILE` | | Save `.mp4`, `.gif` or `.png` instead of opening a window |
| `--width`, `--height` | `720`, `528` | Video size |
| `--save-xml FILE` | | Save the MuJoCo model file and exit |

Once a second it prints the task, effort and exo torque.

- **macOS:** use `mjpython` instead of `python` for the window.
- **Recording on a server without a screen:** set `MUJOCO_GL=egl` (with a GPU) or
  `MUJOCO_GL=osmesa` (CPU only; needs `apt install libosmesa6`).

---

<a id="watch_training"></a>
## `scripts/watch_training.py`: watch a controller while it trains

```bash
python scripts/watch_training.py --run runs/mk1                                # live window
python scripts/watch_training.py --run runs/mk1 --record-dir runs/mk1/videos   # save videos instead
```

It checks for a newer `latest.pt` every few seconds and switches to it.

| Option | Default | What it does |
|---|---|---|
| `--run PATH` | required | The run to watch |
| `--poll S` | `10` | Seconds between checks |
| `--tasks T [T ...]` | the run's tasks | Tasks to cycle through |
| `--camera`, `--speed` | `track`, `1.0` | As in `view.py` |
| `--record-dir DIR` | | No window: save a video per task for each new checkpoint |
| `--seconds N` | `8` | Video length per task |
| `--width`, `--height` | `720`, `528` | Video size |

---

<a id="plot_training"></a>
## `scripts/plot_training.py`: plot training progress

```bash
python scripts/plot_training.py --run runs/mk1                          # saves runs/mk1/training.png
python scripts/plot_training.py --run runs/mk1 runs/ws --out cmp.png    # compare two runs
```

| Option | Default | What it does |
|---|---|---|
| `--run PATH [PATH ...]` | required | One run, or several to compare |
| `--smooth N` | `20` | Smooth the curves over N episodes (`1` = no smoothing) |
| `--out FILE` | `<run>/training.png` | Where to save the image |

It shows reward, effort, and effort reduction per task over time, with the best checkpoint
marked. It also works while training is still running.

---

<a id="evaluate"></a>
## `scripts/evaluate.py`: measure a trained controller

```bash
python scripts/evaluate.py --run runs/mk1
```

It compares three cases on every task:

- **no exo**: the person without the exo (this is how ACE scores it)
- **exo off**: wearing the exo, no torque
- **policy**: wearing the exo, with the trained controller

| Option | Default | What it does |
|---|---|---|
| `--run PATH` | required | The run to test |
| `--ckpt FILE` | `best.pt` | Which saved controller |
| `--episodes N` | `3` | Episodes per task and case |
| `--randomized N` | `0` | Also test on N random people (size, strength, delays, noise) |
| `--set KEY=VALUE` | | Change a setting for this evaluation only |
| `--tag NAME` | | Add a suffix to the output folder |

Results go to `runs/NAME/eval_best/`:

- `summary.csv`: per task, hip + knee effort (what the reward uses), whole-body effort, their
  reduction, tracking error and torques
- `effort_by_task.png`: the main result as a bar chart
- `gait_<task>.png`: joint angles and torques over one motion cycle
- `muscle_groups.csv`: how hard each muscle group (quads, glutes, ...) works
- `summary_randomized.csv`: with `--randomized`

---

<a id="final_check"></a>
## `scripts/final_check.py`: pick the final controller

```bash
python scripts/final_check.py --run runs/mk1
```

Run it after training. It tests the run's best few checkpoints (`checkpoints/top/`) on the same
new random people, each compared with themselves with the exo off, and picks the winner. See
[training.md](training.md#best) for why.

| Option | Default | What it does |
|---|---|---|
| `--run PATH` | required | The run |
| `--ckpts FILE ...` | `checkpoints/top/` | Other candidates, e.g. `best.pt latest.pt` |
| `--people N` | `20` | Random people per task (more: surer, slower) |
| `--workers N` | one per CPU core | Processes in parallel |

It prints each candidate's score, its worst task, and how far behind the winner it is ("close" =
too close to call). It writes `runs/NAME/final_check.csv` and copies the winner to
`checkpoints/final.pt`.

---

<a id="export_policy"></a>
## `scripts/export_policy.py`: package a controller for the real exo

```bash
python scripts/export_policy.py --run runs/mk1 --height 1.78 --mass 72
```

| Option | Default | What it does |
|---|---|---|
| `--run PATH` | required | The run to export |
| `--ckpt FILE` | `best.pt` | Which saved controller (`final.pt` after `final_check.py`) |
| `--height M`, `--mass KG` | standard person | The real wearer's size (sets the gravity help) |

It writes `runs/NAME/export/policy.onnx` (the network, checked against PyTorch during export) and
`deploy_config.json` (settings and motor signs). Running it needs `onnxruntime`, not torch.

---

<a id="exo_info"></a>
## `scripts/exo_info.py`: check the exo model

```bash
python scripts/exo_info.py
python scripts/exo_info.py --render exo_fit.png
```

| Option | Default | What it does |
|---|---|---|
| `--spec PATH` | `configs/exo_mk1_fa900.yaml` | Exo description |
| `--height M`, `--mass KG` | `1.75`, `75` | The person to fit it on |
| `--render FILE` | | Save a picture of the person wearing the exo |

It prints the exo's masses, how well its joints line up with the person's, and the motor signs.

---

<a id="run_hardware"></a>
## `deploy/run_hardware.py`: run the controller on the exo

```bash
python -m deploy.run_hardware --export runs/mk1/export --sim             # practice run against the simulator
python -m deploy.run_hardware --export runs/mk1/export --torque-scale 0.3  # real exo, first tests
```

| Option | Default | What it does |
|---|---|---|
| `--export PATH` | required | Output folder of `export_policy.py` |
| `--sim` | off | Use the simulator instead of the real exo |
| `--duration S` | `10` | Seconds to run |
| `--torque-scale F` | `1.0` | Run at this fraction of the trained torque (start low on a person) |
| `--ramp S` | `2` | Torque fades in over the first S seconds and out over the last S |
| `--task NAME` | `squat` | Task for `--sim` |

It stops at once (torque off) if the sensor readings are more than 30 ms old, the loop misses its
deadline 5 ticks in a row, a joint goes past its limit or too fast, or a torque is too high.

Before using it on the real exo, read [hardware.md](hardware.md).

---

<a id="tests"></a>
## Tests

```bash
python -m pytest                            # everything, in parallel on all CPU cores
python -m pytest tests/test_exo.py          # one file
python -m pytest -n 0 tests/test_exo.py     # without parallel workers (faster for a single file)
```

The same tests run automatically on every pull request.

Some tests are marked as **expected to fail** (`xfail`, shown as `x`). They pin down known problems
listed in [todo.md](todo.md). When a problem gets fixed, its test starts passing and pytest reports
it, so you can remove the mark.
