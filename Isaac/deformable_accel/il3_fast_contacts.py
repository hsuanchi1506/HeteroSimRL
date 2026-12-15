"""Experimental changes to Newton's cloth contact handling (2026-10-28), applied in this
process only and only when asked for through environment variables; Newton's files are not edited.

  IL3_GATHER_LINEAR=1      VBD's per-particle contact gather walks the contact list once (il3_gather_linear.py)
                           instead of picking the smallest unconsumed contact each time (O(k^2) link reads).
  IL3_FULLSURF_SHAPES=re   with enable_rigid_soft_full_surface_contact=True, only shapes whose label matches the
                           regular expression get triangle/edge (full-surface) contacts; the others keep per-point
                           contacts. The task turns full-surface contact on for the fingers (thin features passing
                           between cloth points); on 10/28 with random actions all of its contacts were with the two
                           supports and the table.
  IL3_FULLSURF_AUTO=1      the same choice made without names: shapes thinner than the soft mesh's median edge keep
                           triangle/edge contacts (il3_auto_shapes.py, 2026-11-03); IL3_FULLSURF_REPORT=path logs it

Call apply() after the simulation app is up and before the environment is created.
"""

from __future__ import annotations

import os
import re

import numpy as np


def apply() -> dict:
    done = {}
    if os.environ.get("IL3_GATHER_LINEAR") == "1":
        from newton._src.solvers.vbd import solver_vbd

        import il3_gather_linear

        solver_vbd.gather_particle_body_contact_force_and_hessian = (
            il3_gather_linear.gather_particle_body_contact_force_and_hessian_linear
        )
        done["gather_linear"] = True
    pat = os.environ.get("IL3_FULLSURF_SHAPES")
    if pat:
        from newton._src.sim import collide

        orig = collide._full_surface_capable_shape_mask
        rx = re.compile(pat)
        log = done.setdefault("fullsurf_shapes", [])

        def mask(model):
            m = orig(model)
            labels = getattr(model, "shape_label", None) or getattr(model, "shape_key", None)
            if labels is None or len(labels) != len(m):
                log.append(f"no labels ({None if labels is None else len(labels)} vs {len(m)}): mask unchanged")
                return m
            keep = np.array([bool(rx.search(str(s))) for s in labels])
            out = m & keep
            names = sorted({re.sub(r"env_\d+", "env_*", str(s)) for s, k in zip(labels, out) if k})
            log.append(f"{int(m.sum())} capable -> {int(out.sum())} kept: {names[:12]}")
            print("IL3_FAST_CONTACTS full-surface shapes:", log[-1], flush=True)
            return out

        collide._full_surface_capable_shape_mask = mask
        done["fullsurf_regex"] = pat
    elif os.environ.get("IL3_FULLSURF_AUTO") == "1" or os.environ.get("IL3_FULLSURF_REPORT"):
        # 2026-11-03: the shapes are chosen without names, by size against the soft mesh (il3_auto_shapes.py)
        from newton._src.sim import collide

        import il3_auto_shapes

        collide._full_surface_capable_shape_mask = il3_auto_shapes.mask_hook(collide._full_surface_capable_shape_mask)
        done["fullsurf_auto"] = os.environ.get("IL3_FULLSURF_AUTO") == "1"
    print("IL3_FAST_CONTACTS applied:", {k: v for k, v in done.items() if k != "fullsurf_shapes"}, flush=True)
    return done
