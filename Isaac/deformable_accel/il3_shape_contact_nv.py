"""il3_shape_contact.py for the new Isaac Lab main / Newton 1.9.0.dev0 venv (``~/envs/isaaclab_main``), 2026-11-17.

Same environment variables and the same effect as il3_shape_contact.py (which the 1.6.1 queues keep using unchanged):
``IL3_KE_VALUE`` / ``IL3_KD_VALUE`` replace ``shape_material_ke`` / ``shape_material_kd`` of every shape whose label
matches ``IL3_KD_SHAPES`` (regex, default ``.*``), right after the environment is made. Mass-scaled finger pads:
``IL3_KE_VALUE=150 IL3_KD_VALUE=3 IL3_KD_SHAPES=finger_pad`` (task pads: 10,000 / 200 from ``mjc:solref``).

What changed in Isaac Lab main: ``NewtonManager`` is an instance (``SimulationContext.instance().backend_manager``)
whose ``backend`` holds ``model`` and the Newton ``solver``; ``NewtonManager.get_model()`` and ``NewtonManager._solver``
are gone. The Newton solver is ``SolverCoupledProxy``; its ``_entries`` (``SolverEntry``) each have a ``view``
(``ModelView``: reads through to the parent model unless an attribute is overridden, copy-on-write) and a ``solver``.
VBD reads ``model.shape_material_ke`` / ``kd`` of its view at every contact setup (``solver_vbd.py``), so changing the
parent arrays in place reaches it unless the view overrides them; any overriding array is changed too (arrays are
deduplicated by pointer). The step's CUDA graph keeps the same arrays, so in-place values apply.

Prints ``IL3_KD`` before/after per distinct array pair, and ``IL3_KD_CHECK`` with the current values at env step 1 and
100 (to see that nothing rewrites them). Falls back to the 1.6.1 access path if the new one is missing.

    IL3_KE_VALUE=150 IL3_KD_VALUE=3 IL3_KD_SHAPES=finger_pad python il3_shape_contact_nv.py il3_listidx.py train ...
"""

import os
import re
import runpy
import sys

VALUE = os.environ.get("IL3_KD_VALUE")
KE_VALUE = os.environ.get("IL3_KE_VALUE")
PATTERN = os.environ.get("IL3_KD_SHAPES", ".*")
CHECK_STEPS = (1, 100)
SEL = []  # (name, model-like, index tensor) of every distinct array pair changed


def targets():
    """(name, model-like) of the root model and every coupled entry's view and solver model."""
    try:
        from isaaclab.sim import SimulationContext

        be = SimulationContext.instance().backend_manager.backend
        root, sol, path = be.model, be.solver, "backend"
    except Exception as e:  # noqa: BLE001  (1.6.1 layout)
        from isaaclab_newton.physics.newton_manager import NewtonManager

        root, sol, path = NewtonManager.get_model(), NewtonManager._solver, f"NewtonManager ({repr(e)[:80]})"
    out = [("model", root)]
    for name, e in (getattr(sol, "_entries", {}) or {}).items():
        for kind, m in (("view", getattr(e, "view", None)), ("solver.model", getattr(getattr(e, "solver", None), "model", None))):
            if m is not None:
                out.append((f"{name}.{kind}", m))
    return out, f"{path}, solver {type(sol).__name__}"


def values(m, idx):
    import warp as wp

    ke, kd = wp.to_torch(m.shape_material_ke), wp.to_torch(m.shape_material_kd)
    return sorted({round(float(v), 4) for v in ke[idx].tolist()}), sorted({round(float(v), 4) for v in kd[idx].tolist()})


def apply():
    import torch
    import warp as wp

    rx = re.compile(PATTERN)
    tg, how = targets()
    seen = {}
    for name, m in tg:
        key = (m.shape_material_ke.ptr, m.shape_material_kd.ptr)
        if key in seen:
            print(f"IL3_KD {name} ({type(m).__name__}) shares the arrays of {seen[key]}", flush=True)
            continue
        seen[key] = name
        labels = list(m.shape_label)
        idx = [j for j, lab in enumerate(labels) if lab and rx.search(lab)]
        if not idx:
            print(f"IL3_KD {name} ({type(m).__name__}) no shape matches {PATTERN!r} of {len(labels)}", flush=True)
            continue
        kd, ke = wp.to_torch(m.shape_material_kd), wp.to_torch(m.shape_material_ke)
        t = torch.tensor(idx, device=kd.device)
        before = values(m, t)
        if VALUE is not None:
            kd[t] = float(VALUE)
        if KE_VALUE is not None:
            ke[t] = float(KE_VALUE)
        SEL.append((name, m, t))
        names = sorted({labels[j].split("/")[-1] for j in idx})[:12]
        print(f"IL3_KD {name} ({type(m).__name__}) shapes {len(idx)}/{len(labels)} ke,kd {before} -> {values(m, t)}; "
              f"names {names}; via {how}", flush=True)


def check(n):
    print(f"IL3_KD_CHECK step {n}: " + "; ".join(f"{name} ke,kd {values(m, t)}" for name, m, t in SEL), flush=True)


if VALUE is not None or KE_VALUE is not None:
    import gymnasium as gym

    _orig_make = gym.make

    def make(*a, **kw):
        gym.make = _orig_make
        env = _orig_make(*a, **kw)
        apply()
        u = env.unwrapped
        step0, count = u.step, [0]

        def step(action):
            r = step0(action)
            count[0] += 1
            if count[0] in CHECK_STEPS:
                try:
                    check(count[0])
                except Exception as e:  # noqa: BLE001
                    print(f"IL3_KD_CHECK failed: {e!r}"[:200], flush=True)
            return r

        u.step = step
        return env

    gym.make = make

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    script = os.path.join(here, sys.argv[1])
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")
