"""Count how often the screwing leg's thread touches a fixture cylinder (2026-10-20), official vs 24-sided prisms.

Signed distance of each thread vertex to the nearest cylinder (r 16 mm, length 27 mm; negative inside); an env-frame
"touches" when the closest vertex is within 2 mm of the surface or inside. Every 3rd frame, every 5th thread vertex.

    python touch_count.py ~/runs/p2p_video/sink/orig.npz ~/runs/p2p_video/sink/prism.npz
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sink_depth import CYL_L, CYL_R, CYL_XY, CYL_Z, quat_mats  # noqa: E402


def signed(pts):
    best = np.full(pts.shape[:-1], np.inf)
    for x, y in CYL_XY:
        r = np.hypot(pts[..., 0] - x, pts[..., 1] - y) - CYL_R
        h = np.abs(pts[..., 2] - CYL_Z) - CYL_L / 2
        out = np.hypot(np.maximum(r, 0), np.maximum(h, 0))
        ins = np.minimum(np.maximum(r, h), 0)
        best = np.minimum(best, out + ins)
    return best


for path in (sys.argv[1:] if __name__ == "__main__" else []):
    z = np.load(path)
    meta = json.loads(bytes(z["meta"]).decode())
    k = meta["task_names"].index("screwing")
    obj, hole = f"object_{k}", f"hole_{k}"
    v0 = 0
    for m in meta["meshes"]:
        if m["asset"] == obj and m["nv"] > 10000:
            thread = z["mesh_verts"][v0:v0 + m["nv"]][::5].astype(np.float64)
        v0 += m["nv"]
    envs = [e for row in meta["tiles"] for e, t in row if t == "screwing"]
    rows = [meta["assets"][obj]["rows_env"].index(e) for e in envs]
    fr = np.arange(0, len(z["time"]), 3)
    Ro = quat_mats(z[f"quat__{obj}"][fr][:, rows, 0].astype(np.float64))
    Rh = quat_mats(z[f"quat__{hole}"][fr][:, rows, 0].astype(np.float64))
    R = np.einsum("feji,fejk->feik", Rh, Ro)
    p = np.einsum("feji,fej->fei", Rh, z[f"pos__{obj}"][fr][:, rows, 0] - z[f"pos__{hole}"][fr][:, rows, 0])
    d = np.stack([signed(np.einsum("eij,vj->evi", R[f], thread) + p[f][:, None]).min(1) for f in range(len(fr))]) * 1000
    touch = d < 2.0
    first = [int(np.argmax(touch[:, i])) for i in range(len(envs)) if touch[:, i].any()]
    after = [float(-d[f:, i].min()) for f, i in zip(first, [i for i in range(len(envs)) if touch[:, i].any()])]
    print(f"{path}: cylinders_as_mesh={meta.get('cylinders_as_mesh')}")
    print(f"  envs whose thread touches a cylinder (within 2 mm or inside) at some point: {touch.any(0).sum()} / {len(envs)}")
    print(f"  env-frames touching: {touch.mean() * 100:.1f}%")
    print(f"  deepest after first touch, per touching env (mm): median {np.median(after):.1f}, "
          f"max {max(after):.1f}, envs deeper than 10 mm: {sum(a > 10 for a in after)}")
