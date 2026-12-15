"""12/07: contact knobs for timing tests (applied before CUDA-graph capture).
- IL3_FULLSURF=0: force Newton CollisionPipeline(enable_rigid_soft_full_surface_contact=False) (the official soft and cloth
  tasks set True on the rigid->soft proxy: hand, fingers and, for cloth, the two supports; True adds edge and triangle
  contacts besides per-vertex contacts so thin rigid features cannot pass between soft vertices). Changes the physics.
- IL3_FULLSURF_EXCLUDE=<substring[,substring]>: keep full-surface contact on, but no edge/face contacts against shapes whose
  label contains one of the substrings (e.g. "Support": the cloth's two support boxes keep per-vertex contacts only;
  hand and fingers keep edge/face contacts). Prints IL3_FULLSURF_EXCLUDE with the excluded shape labels.
- IL3_FULLSURF_NO_STATIC=1 (12/15, default off): on top of the above, no edge/face contacts against static shapes
  (model.shape_body == -1: the table / ground brought in by include_static_shapes); they keep per-vertex contacts. Moving
  bodies (hand, fingers, the cloth supports, which are kinematic bodies) are unchanged. Prints the excluded shape labels.
- IL3_VBD_ITERS=<int>: set SolverVBD.iterations right after construction (for per-iteration cost tables).
- IL3_VBD_WORKERS=<int>: replace Newton's _particle_contact_scatter_worker_count (grid of the body-particle contact scatter).
Chain:  il3_shape_contact_nv.py il3_contact_knobs.py il3_bench.py ...
"""
import os
import runpy
import sys

from newton._src.sim import collide
from newton._src.solvers.vbd import solver_vbd as sv

FS = os.environ.get("IL3_FULLSURF", "")
WORK = os.environ.get("IL3_VBD_WORKERS", "")

if FS == "0":
    _ci = collide.CollisionPipeline.__init__

    def ci(self, *a, **k):
        if k.get("enable_rigid_soft_full_surface_contact"):
            print("IL3_FULLSURF: full-surface soft contact forced off", flush=True)
        k["enable_rigid_soft_full_surface_contact"] = False
        _ci(self, *a, **k)

    collide.CollisionPipeline.__init__ = ci

EXC = [x for x in os.environ.get("IL3_FULLSURF_EXCLUDE", "").split(",") if x]
KEEP = [x for x in os.environ.get("IL3_FULLSURF_KEEP", "").split(",") if x]  # 12/07 18:10: exclude every capable shape except these
if EXC or KEEP:
    import numpy as np

    _mask = collide._full_surface_capable_shape_mask

    def mask(model):
        m = _mask(model)
        labels = list(getattr(model, "shape_label", []) or [])
        if KEEP:
            ex = np.array([not any(e in str(l) for e in KEEP) for l in labels] + [True] * (len(m) - len(labels)), dtype=bool)[: len(m)]
        else:
            ex = np.array([any(e in str(l) for e in EXC) for l in labels] + [False] * (len(m) - len(labels)), dtype=bool)[: len(m)]
        kept = sorted({str(labels[i]).split("/")[-1] for i in np.nonzero(~ex[: len(labels)] & m[: len(labels)])[0]})
        print(f"IL3_FULLSURF kept full-surface shapes: {kept[:20]}", flush=True)
        names = sorted({str(labels[i]).split("/")[-1] for i in np.nonzero(ex & m)[0]})[:20]
        print(f"IL3_FULLSURF_EXCLUDE {EXC or ('keep', KEEP)}: {int((ex & m).sum())} of {int(m.sum())} capable shapes excluded; e.g. {names[:6]}", flush=True)
        return m & ~ex

    collide._full_surface_capable_shape_mask = mask

NOSTATIC = os.environ.get("IL3_FULLSURF_NO_STATIC", "") == "1"  # 12/15: table point contact (see docstring)
if NOSTATIC:
    import numpy as np

    _mask_ns = collide._full_surface_capable_shape_mask

    def mask_ns(model):
        m = np.asarray(_mask_ns(model), dtype=bool)
        body = model.shape_body.numpy()[: len(m)]
        static = np.zeros(len(m), dtype=bool)
        static[: len(body)] = body < 0
        labels = list(getattr(model, "shape_label", []) or [])
        ex = static & m
        names = sorted({str(labels[i]) for i in np.nonzero(ex)[0] if i < len(labels)})
        kept = sorted({str(labels[i]).split("/")[-1] for i in np.nonzero(m & ~static)[0] if i < len(labels)})
        print(f"IL3_FULLSURF_NO_STATIC: {int(ex.sum())} of {int(m.sum())} capable shapes excluded (shape_body -1): {names[:20]}", flush=True)
        print(f"IL3_FULLSURF_NO_STATIC kept full-surface shapes: {kept[:30]}", flush=True)
        return m & ~static

    collide._full_surface_capable_shape_mask = mask_ns

ITERS = os.environ.get("IL3_VBD_ITERS", "")
if ITERS:
    _vi = sv.SolverVBD.__init__

    def vi(self, *a, **k):
        _vi(self, *a, **k)
        self.iterations = int(ITERS)
        print(f"IL3_VBD_ITERS {ITERS}", flush=True)

    sv.SolverVBD.__init__ = vi

if WORK:
    def wc(soft_contact_max, particle_count, device):
        return max(1, min(soft_contact_max, int(WORK)))

    sv._particle_contact_scatter_worker_count = wc
    print(f"IL3_VBD_WORKERS {WORK}", flush=True)

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    rest = sys.argv[1:]
    script = os.path.join(here, rest[0])
    sys.argv = [script] + rest[1:]
    runpy.run_path(script, run_name="__main__")
