"""Cheaper gravity model-change handling for the lift tasks (2026-12-15, README "model change 實驗").

The official task event ``variable_gravity`` (randomize_physics_scene_gravity, mode reset) registers
ModelFlags.MODEL_PROPERTIES on every reset; SolverCoupled then re-projects every ONCE/WORLD attribute of every entry
(about 10.7 ms per step on the CPU). Nothing here edits Isaac Lab or Newton files; functions are swapped at runtime in
this process only, and only when asked:

    IL3_GRAV_MODE=skip   do not register MODEL_PROPERTIES from the gravity event when its parameters have not changed
                         for more than one episode (every env has then been written with the same value already)
    IL3_GRAV_MODE=patch  when the only change registered since the last notification is MODEL_PROPERTIES from the
                         gravity event, SolverCoupled.notify_model_changed re-projects only the attribute "gravity"
                         (same Newton projection call, narrowed include); all other cases use the original function
    IL3_GRAV_CHECK=1     diagnosis: after each notification print, per entry, whether the gravity the sub-solvers use
                         equals the task-written model.gravity, and the time of the call

    python il3_shape_contact_nv.py il3_grav_patch.py il3_auto_fidelity4.py ... il3_listidx.py --probe x.json train ...
"""

import os
import runpy
import sys
import time

MODE = os.environ.get("IL3_GRAV_MODE", "")
CHECK = os.environ.get("IL3_GRAV_CHECK", "") == "1"
ST = {"in_grav": False, "suppress": False, "other": False, "key": None, "last_change": 0, "skipped": 0,
      "registered": 0, "fast": 0, "full": 0, "calls": 0, "found": False}


def install():
    from newton import ModelFlags
    from isaaclab_newton.envs.mdp import events as nev
    from isaaclab_newton.physics.newton_manager import NewtonManager
    from newton._src.solvers.coupled.solver_coupled import SolverCoupled

    MP = int(ModelFlags.MODEL_PROPERTIES)
    ev_call = nev.randomize_physics_scene_gravity.__call__

    def ev_call2(self, env, env_ids, gravity_distribution_params, operation, *a, **k):
        key = (repr(gravity_distribution_params), operation, repr(a), repr(k))
        step = int(env.common_step_counter)
        if key != ST["key"]:
            ST["key"], ST["last_change"] = key, step
        ST["suppress"] = MODE == "skip" and step > ST["last_change"] + int(env.max_episode_length) + 1
        ST["in_grav"] = True
        try:
            return ev_call(self, env, env_ids, gravity_distribution_params, operation, *a, **k)
        finally:
            ST["in_grav"] = ST["suppress"] = False

    nev.randomize_physics_scene_gravity.__call__ = ev_call2

    add = NewtonManager.add_model_change

    def add2(self, change, *a, **k):
        if int(change) == MP and ST["in_grav"]:
            if ST["suppress"]:
                ST["skipped"] += 1
                return None
            ST["registered"] += 1
        else:
            ST["other"] = True
        return add(self, change, *a, **k)

    NewtonManager.add_model_change = add2

    notify = SolverCoupled.notify_model_changed

    def notify_fast(self, flags):
        flags_i = int(flags)
        if MODE != "patch" or flags_i != MP or ST["other"]:
            ST["full"] += 1
            ST["other"] = False
            return notify(self, flags)
        ST["fast"] += 1
        # Same as the original, except the projection is narrowed to the attribute "gravity"; MODEL_PROPERTIES alone
        # triggers none of the body / joint / shape follow-ups in _refresh_model_view_overrides.
        for entry in self._entries.values():
            self._project_compact_attributes(
                entry.view, entry.attribute_projections, exclude=set(),
                include=lambda attribute: attribute.name == "gravity" and self._attribute_matches_model_flags(attribute, flags_i),
                source_model=True, update_existing=True, free_root_joints=entry.free_root_joints)
        for entry in self._entries.values():
            entry.solver.notify_model_changed(flags)
        if flags_i & self._gravity_acceleration_refresh_flags():
            self._refresh_gravity_accelerations()
        return None

    SolverCoupled.notify_model_changed = notify_fast

    if CHECK:
        import numpy as np
        import warp as wp
        Freq = None

        def notify_chk(self, flags):
            nonlocal Freq
            wp.synchronize()
            t0 = time.perf_counter()
            out = notify_fast(self, flags)
            wp.synchronize()
            dt = (time.perf_counter() - t0) * 1e3
            ST["calls"] += 1
            m = self.model.gravity.numpy()
            parts = []
            for name, entry in self._entries.items():
                if not ST["found"]:
                    Freq = self.model.AttributeFrequency
                    names = [a.name for a in self._attribute_projections if a.frequency in (Freq.ONCE, Freq.WORLD)]
                    print(f"IL3_GRAV_CHECK entry {name}: solver {type(entry.solver).__name__}; ONCE/WORLD attributes "
                          f"re-projected on MODEL_PROPERTIES: {names}", flush=True)
                    print(f"IL3_GRAV_CHECK entry {name}: solver attrs with grav: "
                          f"{[k for k in vars(entry.solver) if 'grav' in k.lower()]}", flush=True)
                v = entry.view.gravity
                v = v.numpy() if v is not None else None
                same = v is not None and v.shape == m.shape and bool(np.array_equal(v, m))
                extra = ""
                mj = getattr(entry.solver, "mjw_model", None)
                if mj is not None and getattr(getattr(mj, "opt", None), "gravity", None) is not None:
                    g = mj.opt.gravity.numpy().reshape(-1, 3)
                    extra = f" mujoco opt.gravity rows {g.shape[0]} equal-to-model-worlds {bool(np.array_equal(g, m[: g.shape[0]]))}"
                bga = entry.body_gravity_acceleration
                pga = entry.particle_gravity_acceleration
                acc = ""
                if bga is not None:
                    acc += f" body_acc_z_sum {float(bga.numpy()[:, 2].sum()):.6f}"
                if pga is not None:
                    acc += f" particle_acc_z_sum {float(pga.numpy()[:, 2].sum()):.6f}"
                parts.append(f"{name}: view==model {same}{extra}{acc}")
            ST["found"] = True
            zs = np.unique(np.round(m[:, 2], 6))
            print(f"IL3_GRAV_CHECK call {ST['calls']} flags {int(flags)} {dt:.2f} ms | model gravity z unique "
                  f"{zs[:4].tolist()}{'...' if len(zs) > 4 else ''} | " + " | ".join(parts)
                  + f" | fast {ST['fast']} full {ST['full']} skipped {ST['skipped']} registered {ST['registered']}",
                  flush=True)
            return out

        SolverCoupled.notify_model_changed = notify_chk
    print(f"IL3_GRAV_PATCH mode={MODE or 'off'} check={CHECK}", flush=True)


def report():
    return dict((k, ST[k]) for k in ("fast", "full", "skipped", "registered"))


if MODE or CHECK:
    _done = []
    import rsl_rl.runners.on_policy_runner as _opr
    _init = _opr.OnPolicyRunner.__init__

    def _init2(self, *a, **k):
        if not _done:
            install()
            _done.append(1)
        return _init(self, *a, **k)

    _opr.OnPolicyRunner.__init__ = _init2
    import rsl_rl.utils.logger as _rl
    _log = _rl.Logger.log

    def _log2(self, it, *a, **k):
        print(f"IL3_GRAV_PATCH it {it} {report()}", flush=True)
        return _log(self, it, *a, **k)

    _rl.Logger.log = _log2

if __name__ == "__main__":
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), sys.argv[1])
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")
