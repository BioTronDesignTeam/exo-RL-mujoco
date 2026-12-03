# exo-rl

We train a controller for our hip-and-knee exoskeleton (MkI FA900) so that it **makes the wearer's
muscles work less**.

The controller learns in simulation. A virtual person wears a model of the exo and performs the
ACE course: squats, high knees, quick steps and backward walking. The controller is trained with
reinforcement learning and rewarded when the person's muscles work less. The same control code
then runs on the real exo.

---

## How it works

```
 reference motion          virtual person                 exo controller (what we train)
 (e.g. a squat)    ──▶   follows the motion      ◀──    reads the exo's sensors,
                         with its muscles                 decides hip/knee torques
                              │
                              ▼
                  reward: did the muscles work less?  ──▶  the controller improves
```

- **Virtual person:** MyoLeg, a leg model with 80 muscles, in the MuJoCo physics simulator.
- **Exo:** built from our CAD (URDF) export, with real masses and motors at the hips and knees.
- **Controller:** a small neural network trained with TD3, a reinforcement learning algorithm.
- **Hardware:** the controller is exported and runs in a real-time loop on the exo.

---

## Setup

You need Python 3.10 or newer.

```bash
python -m venv venv
venv\Scripts\activate            # Windows (on macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
python -m pytest                 # checks that everything works (takes a few minutes)
```

---

## Quick start

```bash
python scripts/view.py --task squat                    # watch the person + exo (exo switched off)
python scripts/train.py --name mk1 --max-minutes 60    # train for 60 minutes
python scripts/evaluate.py --run runs/mk1              # how much effort did the exo save?
python scripts/view.py --run runs/mk1 --task circuit   # watch the trained controller
```

Training results are saved in `runs/mk1/`. To continue training later, add `--resume`.

---

## Project layout

```
configs/      settings (default.yaml) and the exo description (exo_mk1_fa900.yaml)
assets/       the exo's 3D model (URDF + meshes)
data/         recorded motions
exo_rl/       the main code
  sim/          virtual person, exo model, reference motions
  envs/         the training environment and reward
  control/      exo control code, shared with the real hardware
  agents/       the learning algorithm (TD3)
scripts/      commands you run (train, view, evaluate, export...)
deploy/       code that runs on the real exo
tests/        automated tests
docs/         detailed documentation
```

---

## More documentation

| Read this | For |
|---|---|
| [docs/commands.md](docs/commands.md) | Every script and its options |
| [docs/training.md](docs/training.md) | Training faster, warm start, training on a remote machine, common settings |
| [docs/simulation.md](docs/simulation.md) | The virtual person, the tasks, using recorded motions, the exo model |
| [docs/hardware.md](docs/hardware.md) | Running the controller on the real exo |
| [docs/todo.md](docs/todo.md) | Open tasks you can pick up |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How the code fits together, before you change it |

---

## Known issues

- **Exo help doesn't always reduce muscle effort yet.** On high knees, any exo torque currently
  makes the muscles work harder. This is being investigated (see [docs/todo.md](docs/todo.md)).
- **One task switch fails:** going from backward walk straight into high knees.
