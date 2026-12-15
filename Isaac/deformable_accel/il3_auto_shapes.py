"""Automatic choice of which rigid shapes keep Newton's full-surface (triangle/edge) soft contacts (2026-11-03).

Rule v1 was a hand-typed name
filter (IL3_FULLSURF_SHAPES=finger|hand). Full-surface contact exists so a rigid feature cannot pass between the soft
mesh's points (the task's own comment, and on 11/01 a 5x5 cloth with point contacts only let the fingers through).
A shape can only do that when it is thinner than the gaps between points, so the rule needs no names:

  keep triangle/edge contacts for shape s  <=>  thinnest(s) < median edge length of the soft mesh's triangles

thinnest(s) is the smallest extent of the shape (box: 2 x smallest half extent; sphere, capsule, cylinder, cone:
2 x radius; ellipsoid: 2 x smallest semi-axis; mesh: smallest side of its scaled vertex bounding box; infinite plane:
infinite). Shapes that cannot do full-surface at all (Newton's own capability mask) are left as they are.

  IL3_FULLSURF_AUTO=1       apply the rule (il3_fast_contacts.py)
  IL3_FULLSURF_REPORT=path  also write every shape of world 0 with its numbers to path (JSON) and print a summary;
                            with IL3_FULLSURF_REPORT_EXIT=1 the process stops right after (model only, no training)
"""

from __future__ import annotations

import json
import os
import re

import numpy as np


def _geo():
    from newton._src.geometry.types import GeoType

    return GeoType


def thinnest(model, i, stype, scale) -> float:
    G = _geo()
    t, sc = int(stype[i]), np.asarray(scale[i], dtype=float)
    if t == int(G.BOX) or t == int(G.ELLIPSOID):
        return float(2.0 * sc.min())
    if t in (int(G.SPHERE), int(G.CAPSULE), int(G.CYLINDER), int(G.CONE)):
        return float(2.0 * sc[0])
    if t == int(G.PLANE):
        return float("inf") if sc[0] == 0.0 and sc[1] == 0.0 else float(2.0 * min(sc[0], sc[1]))
    if t in (int(G.MESH), int(G.CONVEX_MESH)):
        src = model.shape_source[i] if i < len(model.shape_source) else None
        v = getattr(src, "vertices", None)
        if v is None:
            return float("nan")
        v = np.asarray(v, dtype=float).reshape(-1, 3) * sc
        return float((v.max(0) - v.min(0)).min())
    return float("nan")


def soft_edges(model, world=0) -> np.ndarray:
    tri = model.tri_indices.numpy() if getattr(model, "tri_indices", None) is not None else np.zeros((0, 3), int)
    if tri.size == 0:
        return np.zeros(0)
    q = model.particle_q.numpy()
    pw = model.particle_world.numpy()
    tri = tri[pw[tri[:, 0]] == world]
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    return np.linalg.norm(q[e[:, 0]] - q[e[:, 1]], axis=1)


def decide(model, capable: np.ndarray) -> tuple[np.ndarray, dict]:
    G = _geo()
    stype = model.shape_type.numpy()
    scale = model.shape_scale.numpy()
    body = model.shape_body.numpy()
    sworld = model.shape_world.numpy()
    inv_m = model.body_inv_mass.numpy() if getattr(model, "body_inv_mass", None) is not None else None
    labels = list(getattr(model, "shape_label", None) or getattr(model, "shape_key", None) or [])
    L = soft_edges(model)
    thr = float(np.median(L)) if L.size else 0.0
    thin = np.array([thinnest(model, i, stype, scale) for i in range(len(stype))])
    keep = capable & (thin < thr)
    rows = []
    for i in np.where(sworld <= 0)[0]:  # world 0 and global shapes
        b = int(body[i])
        rows.append(dict(
            shape=re.sub(r"/World/envs/env_\d+/", "", str(labels[i])) if i < len(labels) else f"shape{i}",
            type=G(int(stype[i])).name, thinnest_m=round(float(thin[i]), 4), capable=bool(capable[i]),
            keep=bool(keep[i]), body=b, static=bool(b < 0 or (inv_m is not None and inv_m[b] == 0.0)),
            world=int(sworld[i])))
    info = dict(edge_median_m=round(thr, 4), edge_min_m=round(float(L.min()), 4) if L.size else None,
                edge_max_m=round(float(L.max()), 4) if L.size else None, n_soft_edges_world0=int(L.size),
                capable_total=int(capable.sum()), kept_total=int(keep.sum()), shapes_world0=rows)
    return keep, info


def mask_hook(orig):
    def mask(model):
        m = orig(model)
        keep, info = decide(model, m)
        kept = sorted({r["shape"].split("/")[-1] for r in info["shapes_world0"] if r["keep"]})
        print(f"IL3_FULLSURF_AUTO: soft edge median {info['edge_median_m']} m; {info['capable_total']} capable -> "
              f"{info['kept_total']} kept; world 0 kept: {kept}", flush=True)
        path = os.environ.get("IL3_FULLSURF_REPORT")
        if path:
            with open(path, "w") as f:
                json.dump(info, f, indent=1)
            for r in info["shapes_world0"]:
                if r["capable"]:
                    print(f"IL3_FULLSURF_AUTO   {'KEEP' if r['keep'] else 'drop'} {r['thinnest_m']:>8} m "
                          f"{r['type']:<11} static={r['static']!s:<5} {r['shape'][-70:]}", flush=True)
            if os.environ.get("IL3_FULLSURF_REPORT_EXIT") == "1":
                os._exit(0)
        return keep if os.environ.get("IL3_FULLSURF_AUTO") == "1" else m

    return mask
