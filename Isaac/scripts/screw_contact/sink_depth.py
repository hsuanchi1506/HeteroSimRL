"""How deep the screwing leg's thread sits inside the fixture's 3 inactive-hole cylinders (2026-10-20).

Reads pose recordings of record_video_p2p.py (official scene vs --cylinders_as_mesh). Depth of a thread vertex
inside a cylinder = distance to the cylinder's nearest surface (radius 16 mm, length 27 mm, URDF hole_inact_*);
0 when outside. Every 3rd frame, every 5th thread vertex (of 26,740).

    ~/envs/render/bin/python sink_depth.py ~/runs/p2p_video/sink/orig.npz ~/runs/p2p_video/sink/prism.npz
"""
import json
import sys

import numpy as np

CYL_R, CYL_L, CYL_Z = 0.016, 0.027, 0.002
CYL_XY = np.array([(0.05625, 0.05687), (-0.05625, -0.05687), (0.05625, -0.05687)])


def quat_mats(q):  # [..., 4] w x y z -> [..., 3, 3]
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def analyse(path):
    z = np.load(path)
    meta = json.loads(bytes(z["meta"]).decode())
    k = meta["task_names"].index("screwing")
    obj, hole = f"object_{k}", f"hole_{k}"
    v0, thread = 0, None
    for m in meta["meshes"]:
        if m["asset"] == obj and m["nv"] > 10000:
            thread = z["mesh_verts"][v0:v0 + m["nv"]]
        v0 += m["nv"]
    pts0 = thread[::5].astype(np.float64)
    envs = [e for row in meta["tiles"] for e, t in row if t == "screwing"]
    rows = [meta["assets"][obj]["rows_env"].index(e) for e in envs]
    frames = np.arange(0, len(z["time"]), 3)
    po, qo = z[f"pos__{obj}"][frames][:, rows, 0], z[f"quat__{obj}"][frames][:, rows, 0]
    ph, qh = z[f"pos__{hole}"][frames][:, rows, 0], z[f"quat__{hole}"][frames][:, rows, 0]
    Ro, Rh = quat_mats(qo.astype(np.float64)), quat_mats(qh.astype(np.float64))
    R = np.einsum("feji,fejk->feik", Rh, Ro)  # leg in fixture frame: Rh^T Ro
    p = np.einsum("feji,fej->fei", Rh, po - ph)
    depth = np.zeros(R.shape[:2])
    nin = np.zeros(R.shape[:2], dtype=int)
    for f in range(R.shape[0]):
        pts = np.einsum("eij,vj->evi", R[f], pts0) + p[f][:, None]  # [envs, verts, 3]
        dz = CYL_L / 2 - np.abs(pts[..., 2] - CYL_Z)
        for x, y in CYL_XY:
            dr = CYL_R - np.hypot(pts[..., 0] - x, pts[..., 1] - y)
            d = np.where((dr > 0) & (dz > 0), np.minimum(dr, dz), 0.0)
            depth[f] = np.maximum(depth[f], d.max(1))
            nin[f] = np.maximum(nin[f], (d > 0).sum(1))
    mm = depth * 1000
    t = z["time"][frames]
    print(f"{path}: cylinders_as_mesh={meta.get('cylinders_as_mesh')}, {len(envs)} screwing envs x {len(frames)} frames "
          f"({t[-1]:.1f} s)")
    for thr in (1, 5, 10):
        print(f"  deeper than {thr:2d} mm: {np.mean(mm > thr) * 100:5.1f}% of env-frames, "
              f"{np.mean((mm > thr).any(0)) * 100:5.1f}% of envs at some point")
    print(f"  max depth {mm.max():.1f} mm; envs with max > 5 mm: "
          f"{[(envs[i], round(float(mm[:, i].max()), 1)) for i in np.argsort(-mm.max(0))[:8] if mm[:, i].max() > 5]}")
    print(f"  depth when inside (> 0.5 mm): median {np.median(mm[mm > 0.5]) if (mm > 0.5).any() else 0:.1f} mm")
    return mm


if __name__ == "__main__":
    for path in sys.argv[1:]:
        analyse(path)
