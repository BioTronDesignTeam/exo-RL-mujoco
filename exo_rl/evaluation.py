"""Evaluation: human effort with vs. without the exo, per task.

The headline metric is effort reduction (%) relative to exo-off, mirroring how ACE scores
the Athletic Test. Tracking error, peak torque, and smoothness are reported alongside.
Evaluation uses fixed seeds so runs are comparable. With nominal=True it uses the nominal pilot
(beta 1, no delay, no noise: the easiest case). With nominal=False each seed draws a randomized
pilot (body, strength, beta, latency, noise...); the draws don't depend on whether the exo is
mounted, so the same seed gives the same pilot for exo on, exo off, and no exo. Training
evaluates on randomized pilots by default (train.eval_randomized).

Checkpoint score per task (score_pct), what best.pt is chosen by:
    reduction of the person's cost (w_effort * effort + w_helpers * helpers, as in the reward)
    - how much whole-body effort went UP (if it did; shifting work to the ankles doesn't pay)
    - 100 * fail rate
"""
from __future__ import annotations

import copy
import os
import shutil
from typing import Callable, NamedTuple

import numpy as np

from .envs.exo_env import ExoAssistEnv


def run_episode(env: ExoAssistEnv, policy, task: str, mode: str, seed: int, record: bool = False,
                nominal: bool = True):
    obs, _ = env.reset(seed=seed, options={"exo_mode": mode, "task": task, "nominal": nominal})
    effort, effort_all, err, dtau, peak, ret = [], [], [], [], 0.0, 0.0
    trace, groups, reserve, helpers = [], [], [], []
    while True:
        a = policy(obs) if (policy is not None and mode == "policy") else np.zeros(4)
        obs, r, term, trunc, info = env.step(a)
        ret += r
        t = info["reward_terms"]
        effort.append(t["effort"])
        effort_all.append(t["effort_all"])
        helpers.append(t["helpers"])
        err.append(np.degrees(np.sqrt(np.mean((info["q"] - info["q_ref"]) ** 2))))
        dtau.append(np.sqrt(t["smooth"]))
        peak = max(peak, float(np.max(np.abs(info["tau_exo_cmd"]))))
        groups.append(info["muscle_groups"])
        reserve.append(float(np.mean(info["hip_reserve_abs"])))
        if record:
            trace.append({k: info[k] for k in ("q", "q_ref", "tau_human", "tau_exo_cmd", "phase", "task")})
        if term or trunc:
            break
    out = {
        "return": ret, "steps": env.steps, "failed": bool(term),
        "effort": float(np.mean(effort)), "effort_all": float(np.mean(effort_all)), "tracking_rms_deg": float(np.mean(err)),
        "peak_exo_torque": peak, "smoothness": float(np.mean(dtau)),
        "helpers": float(np.mean(helpers)),          # non-muscle help (reward term), body-weight units
    }
    for g in groups[0]:                                  # mean activation per muscle group
        out[f"act_{g}"] = float(np.mean([x[g] for x in groups]))
    out["hip_reserve_nm"] = float(np.mean(reserve))      # mean |hip reserve torque| per joint, Nm
    return (out, trace) if record else out


def no_exo_effort(cfg: dict, tasks, episodes: int = 3, seed0: int = 1000, nominal: bool = True,
                  details: bool = False) -> dict:
    """Effort of the pilot NOT wearing the exo (the ACE comparison); {} if no CAD exo is mounted.
    details=True returns, per task, the mean of every episode metric (incl. act_<group>) instead."""
    if not (cfg.get("exo_hardware") or {}).get("enabled"):
        return {}
    cfg0 = copy.deepcopy(cfg)
    cfg0["exo_hardware"]["enabled"] = False
    env0 = ExoAssistEnv(cfg0, seed=0)
    out = {}
    for t in tasks:
        eps = [run_episode(env0, None, t, "off", seed0 + i, nominal=nominal) for i in range(episodes)]
        out[t] = ({k: float(np.mean([e[k] for e in eps])) for k in eps[0]} if details
                  else float(np.mean([e["effort"] for e in eps])))
    return out


BASELINE_KEYS = ("effort", "effort_all", "helpers")     # exo-off metrics the score compares against


def reduction_pct(x: float, off: float) -> float:
    return 100.0 * (1.0 - x / max(off, 1e-9))


def person_cost(m: dict, reward_cfg: dict) -> float:
    """What the person pays, weighted as in the reward: muscle effort + helper forces."""
    return float(reward_cfg["w_effort"]) * m["effort"] + float(reward_cfg.get("w_helpers", 0.0)) * m["helpers"]


def add_scores(agg: dict, b: dict, reward_cfg: dict) -> dict:
    """Add the reductions vs exo off (baseline b) and the checkpoint score (score_pct) to agg,
    the mean of a task's episodes (with fail_rate)."""
    agg["effort_off"] = b["effort"]
    agg["effort_reduction_pct"] = reduction_pct(agg["effort"], b["effort"])
    agg["effort_all_reduction_pct"] = reduction_pct(agg["effort_all"], b["effort_all"])
    agg["cost_reduction_pct"] = reduction_pct(person_cost(agg, reward_cfg), person_cost(b, reward_cfg))
    agg["score_pct"] = (agg["cost_reduction_pct"] - max(0.0, -agg["effort_all_reduction_pct"])
                        - 100.0 * agg["fail_rate"])
    return agg


def evaluate(env: ExoAssistEnv, policy, tasks, episodes: int = 3, seed0: int = 1000, baseline=None,
             nominal: bool = True):
    """Returns (per-task results, baseline). Baseline = exo off per task ({metric: value} for
    BASELINE_KEYS), cached if given; it must come from the same seeds and `nominal`."""
    if baseline is None:
        baseline = {}
        for t in tasks:
            eps = [run_episode(env, None, t, "off", seed0 + i, nominal=nominal) for i in range(episodes)]
            baseline[t] = {k: float(np.mean([e[k] for e in eps])) for k in BASELINE_KEYS}
    rcfg = env.cfg["reward"]
    results = {}
    for t in tasks:
        eps = [run_episode(env, policy, t, "policy", seed0 + i, nominal=nominal) for i in range(episodes)]
        agg = {k: float(np.mean([e[k] for e in eps])) for k in eps[0] if k != "failed"}
        agg["fail_rate"] = float(np.mean([e["failed"] for e in eps]))
        results[t] = add_scores(agg, baseline[t], rcfg)
    return results, baseline


def eval_score(results: dict, metric: str = "mean") -> float:
    """Checkpoint-selection score from evaluate() results (score_pct per task, see the top).
    mean:  mean over tasks (default)
    worst: the worst task counts (a regression on one task can't hide)"""
    per_task = [v["score_pct"] for v in results.values()]
    return float(min(per_task)) if metric == "worst" else float(np.mean(per_task))


def evaluate_checkpoint(cfg: dict, path: str, tasks, episodes: int, baseline=None, nominal: bool = True):
    """evaluate() for a saved checkpoint; runs in a background process (train.eval_async)."""
    import torch

    from .agents.td3 import TD3Agent
    torch.set_num_threads(1)
    agent = TD3Agent.load(path)
    return evaluate(ExoAssistEnv(cfg, seed=0), lambda o: agent.act(o, 0.0), tasks, episodes,
                    baseline=baseline, nominal=nominal)


class FinishedEval(NamedTuple):
    step: int                          # env step whose weights were evaluated
    results: dict                      # evaluate() output, per task
    save_to: Callable[[str], None]     # save_to(path): write exactly those weights to path (repeatable)


class PeriodicEval:
    """Training-time evaluation, inline or in background processes (async_=True, one task per
    process up to `workers`, so an evaluation takes about as long as one task).
    The exo-off baseline is measured once and reused (self.baseline). Pilots are randomized
    (fixed seeds, same pilots every time) unless train.eval_randomized is false.
    Async: the evaluated weights are saved to a pending file, copied to best.pt / top/ if they win.
    If an evaluation is still running when the next is due, the newest one waits in a queue of
    one (an older queued one is dropped)."""

    def __init__(self, cfg, eval_env, tasks, episodes, ckpt_dir, async_=False, workers=1):
        self.cfg, self.env, self.tasks, self.episodes, self.dir = cfg, eval_env, tasks, episodes, ckpt_dir
        self.baseline, self.pending, self.queued, self.pool = None, None, None, None
        self.nominal = not bool(cfg["train"].get("eval_randomized", True))
        if async_:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor
            self.pool = ProcessPoolExecutor(max(1, min(int(workers), len(tasks))),
                                            mp_context=multiprocessing.get_context("spawn"))

    def run(self, agent, step) -> list[FinishedEval]:
        """Evaluate the agent's current weights. Inline: returns the result now. Async: starts
        (or queues) the evaluation and returns []; collect results with poll()."""
        if self.pool is None:
            res, self.baseline = evaluate(self.env, lambda o: agent.act(o, noise=0.0), self.tasks,
                                          self.episodes, baseline=self.baseline, nominal=self.nominal)
            return [FinishedEval(step, res, lambda path: agent.save(path, step))]   # used before the next update
        path = os.path.join(self.dir, f"eval_pending_{step}.pt")
        agent.save(path, step)
        if self.pending is None:
            self._submit(step, path)
        else:
            if self.queued is not None:
                print(f"[eval ] step {self.queued[0]}: dropped (evaluation falling behind; raise eval_every)")
                os.remove(self.queued[1])
            self.queued = (step, path)
        return []

    def _submit(self, step, path):
        futs = [self.pool.submit(evaluate_checkpoint, self.cfg, path, [t], self.episodes,
                                 {t: self.baseline[t]} if self.baseline else None, self.nominal)
                for t in self.tasks]                     # one job per task: they run in parallel
        self.pending = (step, path, futs)

    def poll(self, wait=False) -> list[FinishedEval]:
        """Finished async evaluations (none in inline mode); wait=True blocks until all are done."""
        out = []
        while self.pending is not None and (wait or all(f.done() for f in self.pending[2])):
            step, path, futs = self.pending
            self.pending = None
            res, base = {}, {}
            for f in futs:
                r, b = f.result()
                res.update(r)
                base.update(b)
            self.baseline = self.baseline or base
            out.append(FinishedEval(step, res, lambda dst, src=path: shutil.copyfile(src, dst)))
            if self.queued is not None:
                self._submit(*self.queued)
                self.queued = None
        return out

    def discard(self, finished: list[FinishedEval]):
        """Delete the pending files of finished async results (winners were copied already)."""
        for ev in finished:
            p = os.path.join(self.dir, f"eval_pending_{ev.step}.pt")
            if os.path.exists(p):
                os.remove(p)

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)
        for item in (self.pending, self.queued):
            if item is not None:
                try:
                    os.remove(item[1])
                except OSError:                    # still being read by the worker
                    pass
        self.pending = self.queued = None
