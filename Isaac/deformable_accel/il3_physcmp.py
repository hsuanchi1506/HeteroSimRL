"""Diagnosis only (2026-12-15, README "patch 有沒有改到物理"): run the cable env with a fixed action sequence instead of
training, and save every policy step's body poses (state body_q) and particle positions (state particle_q) of the
whole scene, so two runs can be compared step by step. Load after il3_grav_patch.py in the chain; IL3_GRAV_MODE picks
original or patch. Also counts the notifications and, per notification, how many re-projected view attributes were
replaced by a new array object (instead of an in-place copy).

    PHYSCMP_OUT=x.npz PHYSCMP_STEPS=300 python il3_shape_contact_nv.py il3_grav_patch.py il3_physcmp.py ... train ...

Actions: a[t, j] = 0.5 * sin(2 pi t / 40 + j), the same for every env (a fixed, smooth sequence; no policy).
"""

import math
import os
import runpy
import sys

import numpy as np

OUT = os.environ.get("PHYSCMP_OUT", "physcmp.npz")
STEPS = int(os.environ.get("PHYSCMP_STEPS", "300"))
ST = {"calls": 0, "flags": {}, "replaced": 0, "inplace_or_same": 0}


def _wrap_notify():
    from newton import ModelFlags
    from newton._src.solvers.coupled.solver_coupled import SolverCoupled

    inner = SolverCoupled.notify_model_changed
    MP = int(ModelFlags.MODEL_PROPERTIES)

    def ids(self):
        out = {}
        for name, entry in self._entries.items():
            for a in self._attribute_projections:
                if not self._attribute_matches_model_flags(a, MP) or entry.attribute_projections.get(a.frequency) is None:
                    continue
                try:
                    out[(name, a.name)] = id(self._view_attribute_value(entry.view, a.name))
                except Exception:  # noqa: BLE001
                    pass
        return out

    def notify(self, flags):
        b = ids(self)
        r = inner(self, flags)
        a = ids(self)
        ST["calls"] += 1
        ST["flags"][int(flags)] = ST["flags"].get(int(flags), 0) + 1
        n = sum(1 for k in b if a.get(k) != b[k])
        ST["replaced"] += n
        ST["inplace_or_same"] += len(b) - n
        return r

    SolverCoupled.notify_model_changed = notify


def _learn(self, *a, **k):
    import torch
    from isaaclab_newton.physics.newton_manager import NewtonManager as NM

    _wrap_notify()
    env = self.env
    n, na = env.num_envs, env.num_actions
    dev = env.device
    bq, pq, rew, done = [], [], [], []
    with torch.inference_mode():
        for t in range(STEPS):
            act = torch.tensor([0.5 * math.sin(2 * math.pi * t / 40 + j) for j in range(na)], device=dev).repeat(n, 1)
            _, r, d, _ = env.step(act)
            s = NM.backend.state_0
            bq.append(s.body_q.numpy().copy() if s.body_q is not None else np.zeros((0, 7)))
            pq.append(s.particle_q.numpy().copy() if s.particle_q is not None else np.zeros((0, 3)))
            rew.append(r.cpu().numpy())
            done.append(d.cpu().numpy())
    np.savez_compressed(OUT, body_q=np.stack(bq), particle_q=np.stack(pq), rew=np.stack(rew), done=np.stack(done))
    print(f"IL3_PHYSCMP saved {OUT} steps {STEPS} body_q {np.stack(bq).shape} particle_q {np.stack(pq).shape} "
          f"resets {int(np.stack(done).sum())} notify calls {ST['calls']} flags {ST['flags']} "
          f"replaced {ST['replaced']} inplace_or_same {ST['inplace_or_same']}", flush=True)
    os._exit(0)


import rsl_rl.runners.on_policy_runner as _opr  # noqa: E402

_opr.OnPolicyRunner.learn = _learn

if __name__ == "__main__":
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), sys.argv[1])
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")
