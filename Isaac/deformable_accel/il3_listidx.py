"""Run ``isaaclab train`` (or nan_probe.py) with command-line overrides that go into list items (2026-10-28).

Isaac Lab 3.0's ``isaaclab_tasks.utils.hydra._setattr`` walks an override path with getattr only, so
``env.sim.physics.solver_cfg.proxies.0.mass_scale=10.0`` fails (``'list' object has no attribute '0'``). This wrapper
replaces that helper, in this process only, with one that also indexes lists by a number in the path. Nothing else
changes; Isaac Lab's files are not edited.

    python il3_listidx.py train --rl_library rsl_rl --task ... env.sim.physics.solver_cfg.proxies.0.mass_scale=10.0
    python il3_listidx.py --probe x.json train ...      # the same through nan_probe.py (same folder)
"""

import os
import runpy
import sys
from collections.abc import Mapping

import isaaclab_tasks.utils.hydra as hydra_utils


def _setattr(obj, path: str, val):
    *parts, leaf = path.split(".")
    for p in parts:
        if isinstance(obj, (list, tuple)) and p.isdigit():
            obj = obj[int(p)]
        else:
            obj = obj[p] if isinstance(obj, Mapping) else getattr(obj, p)
    if isinstance(obj, list) and leaf.isdigit():
        obj[int(leaf)] = val
    elif isinstance(obj, dict):
        obj[leaf] = val
    else:
        setattr(obj, leaf, val)


hydra_utils._setattr = _setattr

if os.environ.get("IL3_ARM_GRAVCOMP"):
    # 2026-11-02: diagnosis only, gravity compensation on the robot under Newton (il3_arm_gravcomp.py)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import il3_arm_gravcomp  # noqa: E402,F401

if os.environ.get("IL3_UPRIGHT_DEG") or os.environ.get("IL3_SHAPE_MAX_CM"):
    # 2026-11-04: success also needs the deformable upright (il3_upright.py); 11/05: or its shape (IL3_SHAPE_MAX_CM)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import il3_upright  # noqa: E402,F401

if os.environ.get("IL3_CABLE_GRASP_SEG"):
    # 2026-11-06: cable reaching reward toward one chosen segment (il3_cable.py)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import il3_cable  # noqa: E402,F401

if __name__ == "__main__":
    if os.environ.get("IL3_GATHER_LINEAR") or os.environ.get("IL3_FULLSURF_SHAPES") or os.environ.get("IL3_FULLSURF_AUTO") or os.environ.get("IL3_FULLSURF_REPORT"):
        # 2026-10-28: experimental contact changes for training runs (il3_fast_contacts.py), only when asked for
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import il3_fast_contacts

        il3_fast_contacts.apply()
    if sys.argv[1] == "--probe":
        probe = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nan_probe.py")
        sys.argv = [probe, "--probe_out", sys.argv[2]] + sys.argv[3:]
        runpy.run_path(probe, run_name="__main__")
    else:
        sys.argv = ["isaaclab"] + sys.argv[1:]
        from isaaclab.__main__ import main

        sys.exit(main())
