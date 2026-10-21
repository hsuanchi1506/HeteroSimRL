"""Collision-shape changes in the Play2Perfect part URDFs, to find and remove expensive contact pairs (2026-10-15).

The screwing step is slow because of one narrowphase kernel (``convexCoreTrimeshNphase``): the fixture's three
``<cylinder>`` collisions (``hole_inact_0/1/2_c``, stand-ins for the table corners that are not screwed) against
the leg's threaded SDF mesh. ``patch_problem_specs`` makes ``HeteroP2PEnv`` load copies of the object (held part)
and hole (fixture) URDFs with

* ``drop``: every ``<collision>`` element whose text contains a pattern removed (``object:PAT`` / ``hole:PAT``);
* ``cylinders_as_mesh``: every ``<cylinder>`` collision replaced by a closed polygonal prism of the same size, which
  the URDF importer turns into a convex hull (``UrdfConverterCfg.collider_type`` default), so PhysX treats it
  as a convex mesh instead of an exact cylinder.

The copies have absolute mesh paths; the source assets stay untouched. Physics changes (less so for the prisms),
so a change is only usable for training after the official policies keep their success with it.
"""

from __future__ import annotations

import dataclasses
import math
import re
import tempfile
from pathlib import Path

import hetero_p2p.p2p_env as p2p_env_module

_COLLISION = re.compile(r"<collision\b.*?</collision>", re.S)
_CYLINDER = re.compile(r'<cylinder\s+radius="([^"]+)"\s+length="([^"]+)"\s*/>')


def write_prism_obj(path: Path, radius: float, length: float, sides: int) -> None:
    """Closed prism along z, centred at the origin (as a URDF cylinder), vertices on the cylinder's surface."""
    h = length / 2
    ring = [(radius * math.cos(2 * math.pi * k / sides), radius * math.sin(2 * math.pi * k / sides)) for k in range(sides)]
    lines = [f"v {x:.6f} {y:.6f} {-h:.6f}" for x, y in ring] + [f"v {x:.6f} {y:.6f} {h:.6f}" for x, y in ring]
    for k in range(sides):  # OBJ indices start at 1; bottom ring 1..n, top ring n+1..2n
        a, b = k + 1, (k + 1) % sides + 1
        lines += [f"f {a} {b} {b + sides}", f"f {a} {b + sides} {a + sides}"]
    lines += [f"f 1 {k + 1} {k}" for k in range(2, sides)]  # bottom, facing -z
    lines += [f"f {sides + 1} {sides + k} {sides + k + 1}" for k in range(2, sides)]  # top, facing +z
    path.write_text("\n".join(lines) + "\n")


def patch_urdf(path: str, drop=(), cylinders_as_mesh: bool = False, sides: int = 24, label: str = "") -> str:
    """Path of a patched copy of the URDF, or ``path`` itself when nothing matches."""
    src = Path(path)
    text = src.read_text(encoding="utf-8")
    out_dir = None
    changes = []

    def edit(m):
        nonlocal out_dir
        el = m.group(0)
        if any(pat in el for pat in drop):
            changes.append("dropped " + re.sub(r"\s+", " ", el)[:100])
            return ""
        c = _CYLINDER.search(el) if cylinders_as_mesh else None
        if c is None:
            return el
        r, length = float(c.group(1)), float(c.group(2))
        name = re.search(r'name="([^"]+)"', el)
        stem = re.sub(r"\W", "_", name.group(1) if name else f"cylinder_{len(changes)}") + "_prism"
        out_dir = out_dir or Path(tempfile.mkdtemp(prefix="p2p_urdf_"))
        obj = out_dir / f"{stem}.obj"  # one file per collision: the importer names prims after the mesh stem
        write_prism_obj(obj, r, length, sides)
        changes.append(f"cylinder r={r} l={length} -> {sides}-sided prism {obj.name}")
        return el[:c.start()] + f'<mesh filename="{obj}" scale="1 1 1"/>' + el[c.end():]

    new = _COLLISION.sub(edit, text)
    if not changes:
        return path
    new = re.sub(r'filename="([^"]+)"', lambda m: f'filename="{(src.parent / m.group(1)).resolve()}"', new)
    out_dir = out_dir or Path(tempfile.mkdtemp(prefix="p2p_urdf_"))
    dst = out_dir / src.name
    dst.write_text(new, encoding="utf-8")
    print(f"[URDF_PATCH] {label}: {src.name}: {changes}", flush=True)
    return str(dst)


def patch_problem_specs(drop_args=(), cylinders_as_mesh: bool = False, sides: int = 24) -> None:
    """Make ``HeteroP2PEnv`` load patched object / hole URDFs. ``drop_args``: ``object:PAT`` or ``hole:PAT``."""
    pats = {"object": [], "hole": []}
    for a in drop_args:
        kind, pat = a.split(":", 1)
        pats[kind].append(pat)
    if not (pats["object"] or pats["hole"] or cylinders_as_mesh):
        return
    load = p2p_env_module.load_problem_specs

    def patched(task_names, goal_mode, repo_root):
        specs = []
        for s in load(task_names, goal_mode, repo_root):
            s = dataclasses.replace(
                s,
                object_urdf=patch_urdf(s.object_urdf, pats["object"], cylinders_as_mesh, sides, f"{s.name} object"),
                receptive_urdf=patch_urdf(s.receptive_urdf, pats["hole"], cylinders_as_mesh, sides, f"{s.name} hole"))
            specs.append(s)
        return specs

    p2p_env_module.load_problem_specs = patched
