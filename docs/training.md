# Training

- [Recommended way to train](#recommended)
- [Run several simulations at once](#parallel)
- [Warm start](#warm-start)
- [Training on a remote machine (and Docker)](#remote)
- [Common settings](#settings)
- [Old benchmark](#benchmark)

All settings live in `configs/default.yaml`, each with a comment. Change one for a single run with
`--set KEY=VALUE`.

---

<a id="recommended"></a>
## Recommended way to train

Two steps: first a quick warm start, then reinforcement learning.

```bash
python scripts/pretrain_bc.py --name bc --steps 80000
python scripts/train.py --name ws --config runs/bc/config.yaml --init-from runs/bc/checkpoints/bc.pt
```

Long runs can be split up: use `--max-minutes` to stop, and `--resume` to continue.

---

<a id="parallel"></a>
## Run several simulations at once

The virtual person is slow to simulate, so by default training runs **8 simulations in parallel**
and evaluates in **5 background processes** (one per task) while training continues. On a 16-core
machine that's about 570 steps/s, roughly 30 minutes per million steps, 4× faster than one
simulation.

| Setting | Default | |
|---|---|---|
| `train.num_envs` | `8` | Simulations in parallel. More than 8 didn't help on 16 cores (learning becomes the bottleneck) |
| `train.updates_per_step` | `0.25` | Learning per collected step |
| `train.eval_async` | `true` | Evaluate in the background (`false`: training pauses for each evaluation) |
| `train.eval_workers` | `5` | Background evaluation processes |
| `train.eval_every` | `50000` | Steps between evaluations |

**On a smaller machine** (fewer than ~14 cores), lower them, e.g. `--set train.num_envs=4 --set
train.eval_workers=2`. Training prints a warning if they add up to more than your CPU cores.

---

<a id="warm-start"></a>
## Warm start

Starting reinforcement learning from a random controller is slow. A warm start gives it a sensible
starting point first:

1. **Teacher.** The simulator knows how much torque the person needs, so a "teacher" supplies a
   share of it (`warmstart.teacher_fraction`, default 30%).
2. **Copy.** A controller learns to imitate the teacher, but sees only the sensors the real exo has
   (behavior cloning).
3. **Reinforcement learning** continues from that copy.

```bash
python scripts/pretrain_bc.py --name bc
python scripts/train.py --name ws --config runs/bc/config.yaml --init-from runs/bc/checkpoints/bc.pt --init-buffer runs/bc/checkpoints/bc_buffer.npz
```

To keep the untrained parts of the learner from wrecking the starting controller, `train.py` with
`--init-from` does two things:

- For the first `agent.actor_freeze_steps` steps, the controller itself is frozen. Only its
  value estimates learn.
- After that, a pull toward the starting controller (`agent.bc_weight`) fades out over
  `agent.bc_decay_steps` down to `agent.bc_weight_min`.

Keep `agent.bc_weight_min=0.5`. With 0, all three long test runs collapsed once the pull reached 0.

`--init-from` also works for fine-tuning: after changing a setting such as reward weights, continue
from an old run's `best.pt` instead of starting over. The network size and observation settings
must stay the same.

> **Known issue:** on the current virtual person, the teacher doesn't yet lower squat effort. See
> [todo.md](todo.md).

---

<a id="remote"></a>
## Training on a remote machine

Long runs can go on a lab server or cloud machine (Linux, 8–16 CPU cores, no GPU needed), so your
laptop can be off. After cloning the repository there:

```bash
bash scripts/remote_train.sh --name ws --minutes 120 --seeds "0 1 2" --detach
tail -f runs/ws.log                                   # follow progress; you can log out
scp -r user@SERVER:exo-RL-mujoco/runs/ws_s* runs/     # later, from your laptop
```

For each seed it runs the warm start, then reinforcement learning for `--minutes`, then
`evaluate.py`. It sets up Python by itself the first time. Stop the cloud machine when it's done.

The settings of our reported runs are saved in `configs/remote/reported.set`, so you can repeat them:

```bash
bash scripts/remote_train.sh --name rep --set-file configs/remote/reported.set --detach
```

**Docker** gives everyone the same environment (no window, CPU only). You don't need it if your
Python setup works:

```bash
docker build -t exo-rl .
docker run --rm exo-rl                                         # run the tests
docker run --rm -v "$PWD/runs:/app/runs" exo-rl python scripts/train.py --name mk1 --max-minutes 60
```

**Several runs on one machine:** pass `--threads N`. Keep `runs × (threads + envs)` close to the
number of cores. For example, use `--threads 4` for three runs with 8 simulations each on 32
cores. Without it, each run assumes it has the whole machine and they slow each other down.

---

<a id="best"></a>
## How `best.pt` is chosen

During training, the controller is tested on the same 5 randomized people per task each time
(different sizes, cooperation `beta`, delays, sensor noise), with the exo off and on. Each task
gets a score:

- **+** how much less the person pays: hip + knee muscle effort plus helper forces, weighted as in
  the reward
- **−** how much whole-body effort went *up*, if it did (moving work to the ankles doesn't count)
- **−** 100 × the fraction of episodes where the person fell or lost the motion

The score and its parts are in `eval.csv` (`score_pct`, `cost_reduction_pct`,
`effort_reduction_pct`, `effort_all_reduction_pct`).

- **`best.pt`** has the best score **averaged over the last 3 evaluations** (`train.best_smooth`),
  so a checkpoint has to be good over a stretch of training, not once by luck.
- **`checkpoints/top/`** keeps the 5 best (`train.keep_top`).

5 people per task is a quick check, and the same 5 every time. **After training, pick the final
controller on many new people:**

```bash
python scripts/final_check.py --run runs/mk1     # tests checkpoints/top/ -> checkpoints/final.pt
```

---

<a id="settings"></a>
## Common settings

Use them with `--set`, e.g. `--set train.num_envs=8`.

**Training**

| Setting | What it does |
|---|---|
| `train.total_steps=1000000` | How long to train |
| `train.num_envs=8` | Simulations in parallel |
| `train.updates_per_step=0.25` | Learning per collected step |
| `train.eval_every=50000` | How often to evaluate |
| `train.eval_async=true` | Evaluate in the background while training continues |
| `train.best_metric=worst` | Choose `best.pt` by the worst task, so one task can't get worse unnoticed |
| `train.eval_randomized=false` | Evaluate on the standard person only (the easiest case) |
| `agent.algo=ddpg` | DDPG instead of TD3 |
| `agent.hidden=[128,128]` | A smaller, faster network |

**Tasks and the person**

| Setting | What it does |
|---|---|
| `"tasks.names=[squat, high_knees]"` | Which tasks to train on |
| `tasks.circuit_order=ace` | Chained tasks follow the ACE course order |
| `tasks.data_dir=data/motions` | Use recorded motions (see [simulation.md](simulation.md#motions)) |
| `randomization.enabled=false` | The same standard person every episode |

**Exo and reward**

| Setting | What it does |
|---|---|
| `exo.max_torque=[60,60,60,60]` | Motor torque limits in Nm (hip_l, knee_l, hip_r, knee_r) |
| `exo.alpha=0.5` | Add simple gravity help underneath the controller |
| `exo.direction=[flexion_only,both,flexion_only,both]` | One-way actuators (e.g. cables) |
| `exo_hardware.enabled=false` | Simulate without the exo |
| `reward.w_effort=3.0` | How much the reward cares about muscle effort |
| `reward.effort_groups=null` | Count all 80 muscles as effort instead of only hip + knee |
| `warmstart.teacher_fraction=0.3` | Teacher strength in `pretrain_bc.py` |

---

<a id="benchmark"></a>
## Old benchmark

> These numbers were measured with an earlier, much simpler virtual person (a torque-driven
> stick figure, since removed). Its simulation was about 5× faster than today's, so the speeds
> and effort results below don't carry over. They still show which settings tend to help.

8-thread laptop CPU, no GPU, 4 ACE tasks.

**Speed** (steps per second while learning):

| Simulations | `updates_per_step=1.0` | `updates_per_step=0.25` |
|---|---|---|
| 1 | 70 | 200 |
| 4 | 93 | **294** |
| 8 | 60 | 226 |

**Results after 30 minutes**, compared with not wearing the exo (positive = the exo helps):

| Run | squat | high_knees | quick_steps | backward_walk |
|---|---|---|---|---|
| A. from scratch, 1 simulation | −16.9% | −10.2% | −10.6% | −14.7% |
| B. from scratch, 4 simulations | +2.3% | −6.3% | −22.5% | −10.1% |
| C. warm start (3 min) + B | **+13.3%** | **−1.9%** | −21.1% | **−4.6%** |

What we learned (one seed each, so small differences may be noise):

- Parallel simulations with less learning per step collect much more experience and did better.
- The warm start gave most of the gain within 3 minutes.
