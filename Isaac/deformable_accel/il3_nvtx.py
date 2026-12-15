"""NVTX ranges around the parts of one PPO iteration, for an nsys capture (2026-12-15, README "NVTX 再錄一次").

Only adds torch.cuda.nvtx push/pop ranges (and one nvtx mark per model change). Nothing else changes: every wrapped
method is called with the same arguments and its result is returned unchanged. Isaac Lab, Newton and rsl_rl files are
not edited. The ranges are installed when OnPolicyRunner.__init__ runs, so they wrap whatever the other chain modules
(nan_probe.py, il3_auto_fidelity4.py, ...) have already put on those classes.

    python il3_shape_contact_nv.py il3_nvtx.py il3_auto_fidelity4.py ... il3_listidx.py --probe x.json train ...

Range names (inside env.step, the decimation loop body is split into its four calls):
    env.step                      ManagerBasedRLEnv.step (whole)
    physics/apply_action          ActionManager.apply_action          (decimation loop)
    physics/write_data_to_sim     InteractiveScene.write_data_to_sim  (decimation loop)
    physics/sim.step              SimulationContext.step              (decimation loop)
    physics/scene.update          InteractiveScene.update             (decimation loop)
    newton/forward, newton/notify_model_changes   inside physics/sim.step
    action/process_action, termination, reward, reset/_reset_idx, event/apply, command, observation
outside env.step:
    rl/vecenv.step (RslRlVecEnvWrapper.step), ppo/act, ppo/process_env_step, logger/process_env_step,
    logger/log, runner/save, ppo/compute_returns, ppo/update
Marks: "model_change <flag> <- file:line function" each time NewtonManager.add_model_change is called; the first 20
distinct (flag, caller) pairs are also printed as "IL3_NVTX model_change ...".
"""

import functools
import os
import runpy
import sys

import torch

_nvtx = torch.cuda.nvtx
_done = []
_seen = set()


def _wrap(cls, name, label):
    raw = cls.__dict__.get(name)
    if raw is None:  # inherited: wrap the attribute found through the class
        raw = getattr(cls, name)
    kind = type(raw) if isinstance(raw, (classmethod, staticmethod)) else None
    f = raw.__func__ if kind else raw
    if getattr(f, "_il3_nvtx", False):
        return

    @functools.wraps(f)
    def g(*a, **k):
        _nvtx.range_push(label)
        try:
            return f(*a, **k)
        finally:
            _nvtx.range_pop()

    g._il3_nvtx = True
    setattr(cls, name, kind(g) if kind else g)
    _done.append(f"{cls.__name__}.{name}")


def _mark_model_change(cls):
    f = cls.add_model_change

    @functools.wraps(f)
    def g(self, change, *a, **k):
        fr = sys._getframe(1)
        where = f"{os.path.basename(fr.f_code.co_filename)}:{fr.f_lineno} {fr.f_code.co_name}"
        _nvtx.mark(f"model_change {change!r} <- {where}")
        if len(_seen) < 20 and (repr(change), where) not in _seen:
            _seen.add((repr(change), where))
            print(f"IL3_NVTX model_change {change!r} <- {where}", flush=True)
        return f(self, change, *a, **k)

    cls.add_model_change = g
    _done.append(f"{cls.__name__}.add_model_change (mark)")


def install():
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import (ActionManager, CommandManager, EventManager, ObservationManager, RewardManager,
                                   TerminationManager)
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext
    from isaaclab_newton.physics.newton_backend import NewtonBackend
    from isaaclab_newton.physics.newton_manager import NewtonManager
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.algorithms import PPO
    from rsl_rl.runners import OnPolicyRunner
    from rsl_rl.utils.logger import Logger

    for cls, name, label in [
        (ManagerBasedRLEnv, "step", "env.step"),
        (ActionManager, "apply_action", "physics/apply_action"),
        (InteractiveScene, "write_data_to_sim", "physics/write_data_to_sim"),
        (SimulationContext, "step", "physics/sim.step"),
        (InteractiveScene, "update", "physics/scene.update"),
        (NewtonBackend, "forward", "newton/forward"),
        (NewtonBackend, "notify_model_changes", "newton/notify_model_changes"),
        (ActionManager, "process_action", "action/process_action"),
        (TerminationManager, "compute", "termination"),
        (RewardManager, "compute", "reward"),
        (ManagerBasedRLEnv, "_reset_idx", "reset/_reset_idx"),
        (EventManager, "apply", "event/apply"),
        (CommandManager, "compute", "command"),
        (ObservationManager, "compute", "observation"),
        (RslRlVecEnvWrapper, "step", "rl/vecenv.step"),
        (PPO, "act", "ppo/act"),
        (PPO, "process_env_step", "ppo/process_env_step"),
        (Logger, "process_env_step", "logger/process_env_step"),
        (Logger, "log", "logger/log"),
        (OnPolicyRunner, "save", "runner/save"),
        (PPO, "compute_returns", "ppo/compute_returns"),
        (PPO, "update", "ppo/update"),
    ]:
        _wrap(cls, name, label)
    _mark_model_change(NewtonManager)
    print(f"IL3_NVTX ranges on {len(_done)}: {', '.join(_done)}", flush=True)


import rsl_rl.runners.on_policy_runner as _opr  # noqa: E402

_init = _opr.OnPolicyRunner.__init__


def _init_with_ranges(self, *a, **k):
    if not _done:
        install()
    return _init(self, *a, **k)


_opr.OnPolicyRunner.__init__ = _init_with_ranges

if __name__ == "__main__":
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), sys.argv[1])
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")
