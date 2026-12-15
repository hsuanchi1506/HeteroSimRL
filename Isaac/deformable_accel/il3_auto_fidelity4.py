"""Change the VBD iteration count (and optionally the substep count) during PPO training, from the training success
rate or the policy's action standard deviation (2026-12-02).

il3_auto_fidelity4.py (12/03, README "第十二輪"): il3_auto_fidelity3.py plus rule ``early``: move up when the
25-iteration mean training success >= IL3_AF_UP (as prprd), or when at least IL3_AF_WINDOW iterations have been
spent at the current level and the 25-iteration mean gained < IL3_AF_DELTA over the last IL3_AF_WINDOW iterations
(as plateau, but counted from the last switch, with no IL3_AF_MIN_IT). il3_auto_fidelity3.py is left as it was.

il3_auto_fidelity3.py (12/02 21:15, README "第十一輪 修改"): il3_auto_fidelity2.py with rule ``std`` replaced by
``stdpeak``: move up when the mean action std falls below IL3_AF_STD_PEAK_FRAC (0.8) x its highest value since the
last switch (or since the start); the highest value restarts from the current std at every switch. Reason: in the
eleventh round the std rose during training (1.00 -> 1.5-2.4), so ``std`` (< 0.5 x start) never fired.
Everything else unchanged; il3_auto_fidelity2.py is left as it was.

Chained like the other wrappers, before il3_listidx.py:

    env IL3_AF_LADDER=2,3,5,10 IL3_AF_RULE=plateau IL3_KE_VALUE=150.0 IL3_KD_VALUE=3.0 IL3_KD_SHAPES=finger_pad \
      ~/envs/isaaclab_main/bin/python ~/cloth/il3_shape_contact_nv.py il3_auto_fidelity2.py il3_listidx.py \
      --probe OUT.json train --rl_library rsl_rl --task Isaac-Lift-Soft-Franka ...

Hooks (rsl_rl 5.x, nothing in site-packages is edited):
  - ``OnPolicyRunner.learn``: before the first iteration, set the lowest ladder level.
  - ``rsl_rl.utils.logger.Logger.log`` (called once per iteration by ``learn`` after the PPO update, before the
    checkpoint save): read ``Metrics/success_rate`` from ``self.ep_extras`` (the same per-step values the log line
    averages; read before the original ``log`` clears them), then decide whether to move up one level. A switch takes
    effect from the next iteration's rollout. The same call carries ``action_std`` (the runner passes
    ``self.alg.get_policy().output_std``, the std of the policy's Gaussian; its mean over action dimensions is the
    "Mean action std" of the log line); rule ``std`` uses that mean.
  - start value of the std: in ``learn`` before the first iteration, from the policy's distribution parameter
    (``distribution.std_param`` or ``exp(distribution.log_std_param)``, clamped to ``std_range`` as rsl_rl does), mean
    over action dimensions; if that cannot be read, the first logged value.
Switching: ``backend.num_substeps = k; backend.solver_dt = backend.dt / k; vbd.iterations = n;
backend.invalidate_graph()`` (checked with il3_switch_test.py).

Environment variables:
  IL3_AF_LADDER    VBD iterations per level, low to high, e.g. ``2,3,5,10`` (required)
  IL3_AF_SUBSTEPS  substeps per level, same length (default: the run's substep count at every level)
  IL3_AF_RULE      ``prprd`` | ``plateau`` | ``both`` | ``std`` | ``stdpeak`` | ``early`` (default plateau)
  IL3_AF_UP        prprd: move up when the 25-iteration mean training success >= this (default 0.9)
  IL3_AF_DELTA     plateau: move up when the 25-iteration mean gained < this over the last WINDOW iterations (0.05)
  IL3_AF_WINDOW    plateau window in iterations (default 100)
  IL3_AF_MIN_IT    plateau: not before this iteration (default 0)
  IL3_AF_STD_FRAC  std: move up when the mean action std < this x its value at the start of training (default 0.5)
  IL3_AF_STD_PEAK_FRAC  stdpeak: move up when the mean action std < this x its highest value since the last switch (0.8)
  IL3_AF_HOLD      at least this many iterations between switches (and after the start) (default 50)
  IL3_AF_OUT       summary JSON path (default: ``<--probe path without .json>_af.json``)
Output: one stdout line per switch ``IL3_AF_SWITCH {...}`` and a JSON summary (iterations and wall-clock seconds per
level, every switch, per-iteration success/level/action std/time), rewritten at every switch, every 50 iterations and at the end.
"""

import json
import os
import runpy
import sys
import time

import torch

import rsl_rl.runners.on_policy_runner as opr
import rsl_rl.utils.logger as rlog

MEAN_N = 25
LADDER = [int(x) for x in os.environ["IL3_AF_LADDER"].split(",")]
SUBSTEPS = [int(x) for x in os.environ["IL3_AF_SUBSTEPS"].split(",")] if os.environ.get("IL3_AF_SUBSTEPS") else None
RULE = os.environ.get("IL3_AF_RULE", "plateau")
UP = float(os.environ.get("IL3_AF_UP", 0.9))
DELTA = float(os.environ.get("IL3_AF_DELTA", 0.05))
WINDOW = int(os.environ.get("IL3_AF_WINDOW", 100))
MIN_IT = int(os.environ.get("IL3_AF_MIN_IT", 0))
HOLD = int(os.environ.get("IL3_AF_HOLD", 50))
STD_FRAC = float(os.environ.get("IL3_AF_STD_FRAC", 0.5))
PEAK_FRAC = float(os.environ.get("IL3_AF_STD_PEAK_FRAC", 0.8))
assert RULE in ("prprd", "plateau", "both", "std", "stdpeak", "early"), RULE
assert SUBSTEPS is None or len(SUBSTEPS) == len(LADDER), "IL3_AF_SUBSTEPS must have as many entries as IL3_AF_LADDER"

S = dict(level=0, last_switch_it=None, succ=[], means=[], switches=[], iters=[], t_level=None, out=None, std0=None,
         std0_src=None, std=None, std_peak=None)


def backend():
    try:
        from isaaclab.sim import SimulationContext

        be = SimulationContext.instance().backend_manager.backend
        if be is not None:
            return be
    except Exception:  # noqa: BLE001
        pass
    from isaaclab_newton.physics.newton_manager import NewtonManager

    return NewtonManager.backend


def find_vbd(obj, depth=0, seen=None):
    """The SolverVBD instance inside the (coupled) solver (same search as il3_switch_test.py)."""
    seen = seen if seen is not None else set()
    if obj is None or id(obj) in seen or depth > 4:
        return None
    seen.add(id(obj))
    if type(obj).__name__ == "SolverVBD":
        return obj
    if isinstance(obj, dict):
        items = list(obj.values())
    elif isinstance(obj, (list, tuple)):
        items = list(obj)
    elif hasattr(obj, "__dict__"):
        items = [v for k, v in vars(obj).items() if not k.startswith("__")]
    else:
        items = []
    for v in items:
        if isinstance(v, (int, float, str, bytes, torch.Tensor)):
            continue
        r = find_vbd(v, depth + 1, seen)
        if r is not None:
            return r
    return None


def apply_level(lv):
    be, vbd = S["be"], S["vbd"]
    k = SUBSTEPS[lv] if SUBSTEPS else S["substeps0"]
    be.num_substeps = k
    be.solver_dt = be.dt / k
    vbd.iterations = LADDER[lv]
    be.invalidate_graph()
    S["level"] = lv


def level_name(lv):
    return dict(level=lv, vbd_iterations=LADDER[lv], substeps=SUBSTEPS[lv] if SUBSTEPS else S["substeps0"])


def write_summary(final=False):
    if not S["out"]:
        return
    now = time.time()
    per = {}
    for r in S["iters"]:
        p = per.setdefault(r["level"], dict(**level_name(r["level"]), iterations=0, iteration_seconds=0.0,
                                            collect_seconds=0.0))
        p["iterations"] += 1
        p["iteration_seconds"] += r["collect_s"] + r["learn_s"]
        p["collect_seconds"] += r["collect_s"]
    for lv, w in S["wall"].items():
        per.setdefault(lv, dict(**level_name(lv), iterations=0, iteration_seconds=0.0, collect_seconds=0.0))
        per[lv]["wall_seconds"] = w + (now - S["t_level"] if lv == S["level"] and S["t_level"] else 0.0)
    for p in per.values():
        n = max(p["iterations"], 1)
        p["mean_iteration_seconds"] = p["iteration_seconds"] / n
        p["mean_collect_seconds"] = p["collect_seconds"] / n
    rec = dict(final=final, rule=RULE, ladder=LADDER, substeps=SUBSTEPS or [S.get("substeps0")] * len(LADDER),
               up=UP, delta=DELTA, window=WINDOW, min_it=MIN_IT, hold=HOLD, mean_over=MEAN_N, std_frac=STD_FRAC, std_peak_frac=PEAK_FRAC,
               action_std_start=S["std0"], action_std_start_source=S["std0_src"],
               vbd_iterations_task_default=S.get("vbd0"), substeps_task=S.get("substeps0"),
               final_level=S["level"], per_level=[per[k] for k in sorted(per)], switches=S["switches"],
               iterations=S["iters"])
    tmp = S["out"] + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(tmp, S["out"])


def decide(it):
    """Reason to move up one level after iteration ``it``, or None."""
    if S["level"] >= len(LADDER) - 1:
        return None
    since = it - (S["last_switch_it"] if S["last_switch_it"] is not None else S["start_it"] - 1)
    if since < HOLD:
        return None
    if RULE == "std":
        sd, s0 = S["std"], S["std0"]
        if sd is not None and s0 is not None and sd < STD_FRAC * s0:
            return f"std: mean action std {sd:.4f} < {STD_FRAC} x start {s0:.4f}"
        return None
    if RULE == "stdpeak":
        sd, pk = S["std"], S["std_peak"]
        if sd is not None and pk is not None and sd < PEAK_FRAC * pk:
            return f"stdpeak: mean action std {sd:.4f} < {PEAK_FRAC} x highest since last switch {pk:.4f}"
        return None
    if len(S["means"]) < MEAN_N:
        return None
    m = S["means"][-1][1]
    if RULE == "early" and m is not None:
        if m >= UP:
            return f"early/prprd: mean{MEAN_N} {m:.3f} >= {UP}"
        if since >= WINDOW:
            past = [v for i, v in S["means"] if i == it - WINDOW]
            if past and past[0] is not None and m - past[0] < DELTA:
                return f"early/no gain: mean{MEAN_N} {past[0]:.3f} -> {m:.3f} over {WINDOW} it at this level (< {DELTA})"
        return None
    if RULE in ("prprd", "both") and m is not None and m >= UP:
        return f"prprd: mean{MEAN_N} {m:.3f} >= {UP}"
    if RULE in ("plateau", "both") and it >= MIN_IT and m is not None:
        past = [v for i, v in S["means"] if i == it - WINDOW]
        if past and past[0] is not None and m - past[0] < DELTA:
            return f"plateau: mean{MEAN_N} {past[0]:.3f} -> {m:.3f} over {WINDOW} it (< {DELTA})"
    return None


def success_from(ep_extras):
    vals = []
    for ep in ep_extras:
        v = ep.get("Metrics/success_rate") if isinstance(ep, dict) else None
        if v is None:
            continue
        v = v if isinstance(v, torch.Tensor) else torch.tensor([float(v)])
        vals.append(v.detach().float().reshape(-1).cpu())
    return float(torch.cat(vals).mean()) if vals else None


def mean_std(x):
    try:
        return float(x.detach().float().mean()) if isinstance(x, torch.Tensor) else None
    except Exception:  # noqa: BLE001
        return None


def start_std(runner):
    """Mean over action dimensions of the policy's std parameter (as GaussianDistribution.update computes it)."""
    try:
        d = runner.alg.get_policy().distribution
        if hasattr(d, "std_param"):
            return mean_std(d.std_param.clamp(d.std_range[0], d.std_range[1]))
        if hasattr(d, "log_std_param"):
            return mean_std(torch.exp(d.log_std_param.clamp(d.log_std_range[0], d.log_std_range[1])))
    except Exception:  # noqa: BLE001
        pass
    return None


_learn = opr.OnPolicyRunner.learn


def learn(self, *a, **kw):
    be = backend()
    vbd = find_vbd(be.solver)
    assert vbd is not None, f"IL3_AF: no SolverVBD under {type(be.solver).__name__}"
    S.update(be=be, vbd=vbd, substeps0=int(be.num_substeps), vbd0=int(vbd.iterations),
             start_it=int(self.current_learning_iteration), wall={0: 0.0})
    S["std0"] = start_std(self)
    S["std0_src"] = "policy std parameter before the first iteration" if S["std0"] is not None else None
    apply_level(0)
    S["t_level"] = time.time()
    print("IL3_AF_START " + json.dumps(dict(rule=RULE, ladder=LADDER, substeps=SUBSTEPS or S["substeps0"], up=UP,
                                            delta=DELTA, window=WINDOW, min_it=MIN_IT, hold=HOLD,
                                            std_frac=STD_FRAC, action_std_start=S["std0"],
                                            task_vbd_iterations=S["vbd0"], task_substeps=S["substeps0"],
                                            solver=type(be.solver).__name__, out=S["out"])), flush=True)
    try:
        return _learn(self, *a, **kw)
    finally:
        write_summary(final=True)


opr.OnPolicyRunner.learn = learn
_log = rlog.Logger.log


def log(self, it, start_it, total_it, collect_time, learn_time, *a, **kw):
    succ = success_from(self.ep_extras) if self.writer is not None else None
    sd = mean_std(kw["action_std"] if "action_std" in kw else (a[2] if len(a) > 2 else None))
    r = _log(self, it, start_it, total_it, collect_time, learn_time, *a, **kw)
    if "be" not in S:
        return r
    S["std"] = sd
    if S["std0"] is None and sd is not None:
        S["std0"], S["std0_src"] = sd, f"first logged value (iteration {it})"
    for v in (S["std0"] if S["std_peak"] is None else None, sd):
        if v is not None:
            S["std_peak"] = v if S["std_peak"] is None else max(S["std_peak"], v)
    S["succ"].append(succ)
    known = [v for v in S["succ"][-MEAN_N:] if v is not None]
    S["means"].append((it, sum(known) / len(known) if known else None))
    S["iters"].append(dict(it=it, level=S["level"], success=succ, mean25=S["means"][-1][1],
                           action_std=sd, collect_s=round(collect_time, 4), learn_s=round(learn_time, 4)))
    reason = decide(it)
    if reason:
        old = S["level"]
        now = time.time()
        S["wall"][old] = S["wall"].get(old, 0.0) + now - S["t_level"]
        apply_level(old + 1)
        S["t_level"] = now
        S["wall"].setdefault(S["level"], 0.0)
        S["last_switch_it"] = it
        sw = dict(iteration=it, **{"from": level_name(old), "to": level_name(S["level"])}, reason=reason,
                  train_success=succ, train_success_mean25=S["means"][-1][1], action_std=sd,
                  action_std_start=S["std0"], action_std_peak_before_switch=S["std_peak"])
        S["std_peak"] = sd
        S["switches"].append(sw)
        print("IL3_AF_SWITCH " + json.dumps(sw), flush=True)
        write_summary()
    elif it % 50 == 0:
        write_summary()
    return r


rlog.Logger.log = log

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    rest = sys.argv[1:]
    if os.environ.get("IL3_AF_OUT"):
        S["out"] = os.environ["IL3_AF_OUT"]
    elif "--probe" in rest:
        p = rest[rest.index("--probe") + 1]
        S["out"] = (p[:-5] if p.endswith(".json") else p) + "_af.json"
    if S["out"]:
        os.makedirs(os.path.dirname(os.path.abspath(S["out"])), exist_ok=True)
    script = os.path.join(here, rest[0])
    sys.argv = [script] + rest[1:]
    runpy.run_path(script, run_name="__main__")
