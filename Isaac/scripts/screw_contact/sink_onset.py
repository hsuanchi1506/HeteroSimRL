"""How the thread enters a cylinder (2026-10-20): depth (mm) frame by frame (30 fps) around the first touch, and the
leg's speed just before, for every env that sinks deeper than 10 mm. Official scene recording.

    python sink_onset.py ~/runs/p2p_video/sink/orig.npz
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sink_depth import quat_mats  # noqa: E402
from touch_count import signed  # noqa: E402,F401  (prints nothing when imported with no argv)

path = sys.argv[1]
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
T = len(z["time"])
Ro = quat_mats(z[f"quat__{obj}"][:, rows, 0].astype(np.float64))
Rh = quat_mats(z[f"quat__{hole}"][:, rows, 0].astype(np.float64))
R = np.einsum("feji,fejk->feik", Rh, Ro)
p = np.einsum("feji,fej->fei", Rh, z[f"pos__{obj}"][:, rows, 0] - z[f"pos__{hole}"][:, rows, 0])
d = np.stack([signed(np.einsum("eij,vj->evi", R[f], thread) + p[f][:, None]).min(1) for f in range(T)]) * 1000
dt = float(z["time"][1] - z["time"][0])
jumps = []
for i, e in enumerate(envs):
    if d[:, i].min() > -10:
        continue
    f0 = int(np.argmax(d[:, i] < 2.0))
    v = np.linalg.norm(p[f0, i] - p[max(f0 - 1, 0), i]) / dt
    seq = " ".join(f"{x:5.1f}" for x in d[max(f0 - 1, 0):f0 + 6, i])
    deep = int(np.argmax(d[f0:, i] < -10))
    jumps.append(deep)
    print(f"env {e:3d}: first touch t={z['time'][f0]:5.2f}s, leg speed before {v:4.2f} m/s, frames to >10 mm: {deep}, "
          f"signed distance (mm, + outside): {seq}")
print("frames (1/30 s) from first touch to deeper than 10 mm:", sorted(jumps))
