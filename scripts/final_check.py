"""Pick the final controller: test the run's best checkpoints on many NEW random people.

    python scripts/final_check.py --run runs/mk1                  # checkpoints/top/, 20 people
    python scripts/final_check.py --run runs/mk1 --people 40      # more people: surer, slower
    python scripts/final_check.py --run runs/mk1 --ckpts best.pt latest.pt

Why: during training, best.pt is chosen on the same 5 people per task every time, so it can win
partly by luck or by suiting those 5. Here every candidate is tested on the same fresh people
(randomized size, cooperation beta, delays, noise; seeds the training evaluation never uses),
each compared with that person with the exo switched off, and scored like during training
(exo_rl/evaluation.py: cost reduction - whole-body increase - 100 x fail rate).

Candidates: checkpoints/top/ (the train.keep_top best of the run), or --ckpts (names in
checkpoints/ or paths). Ranked by the mean score over tasks; the worst task is shown too.
"behind by" compares each candidate with the winner person by person; a gap smaller than its
+- (about 95% confidence) is too close to call.

Writes runs/<name>/final_check.csv (per candidate and task) and copies the winner to
checkpoints/final.pt. Export it with: scripts/export_policy.py --run runs/<name> --ckpt final.pt
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exo_rl.evaluation import BASELINE_KEYS, add_scores, run_episode  # noqa: E402
from exo_rl.utils import load_config  # noqa: E402

SEED0 = 50000                 # fresh people: training evaluates seeds 1000+, evaluate.py 2000+/3000+

_cfg, _env, _agents = None, None, {}     # per worker process


def _init(cfg):
    global _cfg, _env
    import torch

    from exo_rl.envs.exo_env import ExoAssistEnv
    torch.set_num_threads(1)
    _cfg, _env = cfg, ExoAssistEnv(cfg, seed=0)


def _episode(job):
    """One person (seed) on one task, exo off (ckpt None) or with a checkpoint's controller."""
    ckpt, task, seed = job
    if ckpt is None:
        return job, run_episode(_env, None, task, "off", seed, nominal=False)
    if ckpt not in _agents:
        from exo_rl.agents.td3 import TD3Agent
        _agents[ckpt] = TD3Agent.load(ckpt)
    agent = _agents[ckpt]
    return job, run_episode(_env, lambda o: agent.act(o, 0.0), task, "policy", seed, nominal=False)


def candidates(run: str, names: list[str] | None) -> list[str]:
    ckpt_dir = os.path.join(run, "checkpoints")
    if names:
        paths = [n if os.path.exists(n) else os.path.join(ckpt_dir, n) for n in names]
    else:
        step = lambda p: int(re.search(r"step_(\d+)", p).group(1))  # noqa: E731
        paths = sorted(glob.glob(os.path.join(ckpt_dir, "top", "step_*.pt")), key=step)
        if not paths:                         # runs from before checkpoints/top/ existed
            paths = [os.path.join(ckpt_dir, n) for n in ("best.pt", "latest.pt")]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"[final] not found: {', '.join(missing)}")
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpts", nargs="+", default=None, help="checkpoint names in checkpoints/ or paths")
    ap.add_argument("--people", type=int, default=20, help="random people per task")
    ap.add_argument("--workers", type=int, default=0, help="processes (0 = one per CPU core)")
    args = ap.parse_args()

    cfg = load_config(os.path.join(args.run, "config.yaml"))
    tasks = list(cfg["tasks"]["names"])
    ckpts = candidates(args.run, args.ckpts)
    seeds = [SEED0 + i for i in range(args.people)]
    jobs = [(c, t, s) for c in [None] + ckpts for t in tasks for s in seeds]
    workers = args.workers or os.cpu_count() or 1
    print(f"[final] {len(ckpts)} candidates x {len(tasks)} tasks x {args.people} people "
          f"(+ exo off) = {len(jobs)} episodes on {workers} processes")

    done = {}
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(cfg,)) as pool:
        for i, (job, res) in enumerate(pool.map(_episode, jobs, chunksize=1)):
            done[job] = res
            if (i + 1) % max(1, len(jobs) // 10) == 0:
                print(f"[final] {i + 1}/{len(jobs)} episodes")

    # Score per candidate, task and person (each person compared with themselves, exo off).
    score = {}                                       # (ckpt, task) -> array over people
    rows = []
    for c in ckpts:
        for t in tasks:
            per_person = []
            for s in seeds:
                off = {k: done[(None, t, s)][k] for k in BASELINE_KEYS}
                ep = {**done[(c, t, s)], "fail_rate": float(done[(c, t, s)]["failed"])}
                per_person.append(add_scores(ep, off, cfg["reward"]))
            score[(c, t)] = np.array([p["score_pct"] for p in per_person])
            mean = {k: float(np.mean([p[k] for p in per_person]))
                    for k in ("score_pct", "cost_reduction_pct", "effort_reduction_pct",
                              "effort_all_reduction_pct", "fail_rate")}
            rows.append({"ckpt": os.path.relpath(c, args.run), "task": t, "people": args.people,
                         **{k: round(v, 3) for k, v in mean.items()}})

    overall = {c: np.mean([score[(c, t)] for t in tasks], axis=0) for c in ckpts}    # per person
    ranked = sorted(ckpts, key=lambda c: -overall[c].mean())
    win = ranked[0]
    w = max(len(os.path.basename(c)) for c in ckpts) + 2
    print(f"\n{'candidate':{w}s}{'score':>8s}{'worst task':>22s}{'behind by':>17s}")
    for c in ranked:
        worst = min(tasks, key=lambda t: score[(c, t)].mean())
        diff = overall[win] - overall[c]                                              # paired, per person
        ci = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else float("nan")
        behind = "winner" if c == win else f"{diff.mean():.1f} +- {ci:.1f}" + (" (close)" if diff.mean() <= ci else "")
        print(f"{os.path.basename(c):{w}s}{overall[c].mean():+8.1f}"
              f"{worst:>13s} {score[(c, worst)].mean():+7.1f}{behind:>17s}")
    print("\nper task (score):  " + "  ".join(f"{t} {score[(win, t)].mean():+.1f}" for t in tasks))

    out_csv = os.path.join(args.run, "final_check.csv")
    with open(out_csv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    final = os.path.join(args.run, "checkpoints", "final.pt")
    if os.path.abspath(win) != os.path.abspath(final):
        shutil.copyfile(win, final)
    print(f"\n[final] winner {os.path.relpath(win, args.run)} -> {os.path.relpath(final, args.run)}; "
          f"details in {out_csv}")
    print(f"Export: python scripts/export_policy.py --run {args.run} --ckpt final.pt")


if __name__ == "__main__":
    main()
