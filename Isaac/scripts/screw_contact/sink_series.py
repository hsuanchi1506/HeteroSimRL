"""Time series for the meeting page (2026-10-21): share of the 64 screwing envs whose thread is inside a fixture
cylinder by more than 1 mm, official cylinders vs 24-sided prisms; plus, per env, the first touch and the deepest
point in both recordings (to pick an env for the side-by-side video). Every frame (30 fps), every 5th thread vertex.

    ~/envs/render/bin/python sink_series.py ~/runs/p2p_video/sink/orig.npz ~/runs/p2p_video/sink/prism.npz out.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sink_depth import quat_mats  # noqa: E402
from touch_count import signed  # noqa: E402


def depths(path):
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
    Ro = quat_mats(z[f"quat__{obj}"][:, rows, 0].astype(np.float64))
    Rh = quat_mats(z[f"quat__{hole}"][:, rows, 0].astype(np.float64))
    R = np.einsum("feji,fejk->feik", Rh, Ro)
    p = np.einsum("feji,fej->fei", Rh, z[f"pos__{obj}"][:, rows, 0] - z[f"pos__{hole}"][:, rows, 0])
    d = np.stack([signed(np.einsum("eij,vj->evi", R[f], thread) + p[f][:, None]).min(1) for f in range(len(R))]) * 1000
    return envs, z["time"], d  # d: [frames, envs] signed distance in mm (negative inside)


envs, t, d0 = depths(sys.argv[1])
envs1, t1, d1 = depths(sys.argv[2])
assert envs == envs1
out = dict(time=[round(float(x), 3) for x in t], n_envs=len(envs),
           inside_orig=[int(x) for x in (d0 < -1).sum(1)], inside_prism=[int(x) for x in (d1 < -1).sum(1)],
           touch_orig=[int(x) for x in (d0 < 2).sum(1)], touch_prism=[int(x) for x in (d1 < 2).sum(1)])
json.dump(out, open(sys.argv[3], "w"))
print("inside >1 mm, share of env-frames: orig %.1f%%, prism %.1f%%" % ((d0 < -1).mean() * 100, (d1 < -1).mean() * 100))
for i, e in enumerate(envs):
    if (d0[:, i] < -10).any():
        f0 = int(np.argmax(d0[:, i] < 2))
        g0 = int(np.argmax(d1[:, i] < 2)) if (d1[:, i] < 2).any() else -1
        print(f"env {e:3d}: orig first touch {t[f0]:5.2f}s min {d0[:, i].min():6.1f} mm | prism first touch "
              f"{t1[g0] if g0 >= 0 else float('nan'):5.2f}s min {d1[:, i].min():6.1f} mm | first 2 s: orig "
              f"{d0[:60, i].min():6.1f} prism {d1[:60, i].min():6.1f}")
