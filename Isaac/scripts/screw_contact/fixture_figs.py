"""Pictures of the Play2Perfect screwing fixture (meeting page 2026-10-21; drawn 2026-10-20).

Everything drawn comes from files: the fixture / leg meshes and poses from a pose recording of the official scene
(``scripts/record_video_p2p.py``), the real table top from the FurnitureBench asset in play2perfect. MuJoCo only
draws (EGL), nothing is simulated. Colours: fixture tray wood, active threaded hole blue, the 3 inactive-hole
cylinders red, leg body grey, leg thread yellow.

    MUJOCO_GL=egl python fixture_figs.py diag|stills|video [RECORDING.npz] [OUT_DIR]

RECORDING defaults to ~/runs/p2p_video/p2p_hetero_ep10000.npz (``record_video_p2p.py --per_task 3 --seconds 20
--seed 0``, policy p2p_hetero ep10000; screwing envs 3, 7, 11), OUT_DIR to ~/runs/p2p_video/fixture; the table top
is read from $P2P_ROOT (default ~/play2perfect). ``stills`` and ``video`` use envs 7 and 11 of that recording
(7 drops the leg onto a cylinder at 10 s, 11 succeeds at 12.9 s); another recording needs other env ids.
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # Isaac/
from hetero_factory.video_utils import Writer, compose  # noqa: E402

REC = Path(sys.argv[2]) if len(sys.argv) > 2 else Path.home() / "runs/p2p_video/p2p_hetero_ep10000.npz"
TOP = (Path(os.environ.get("P2P_ROOT", Path.home() / "play2perfect"))
       / "assets/urdf/furniture_bench/square_table/square_table_top/square_table_top_canonical.obj")
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else Path.home() / "runs/p2p_video/fixture"
CYL_R, CYL_L = 0.016, 0.027
CYL_XY = [(0.05625, 0.05687), (-0.05625, -0.05687), (0.05625, -0.05687)]
CYL_Z = 0.002
COL = dict(tray=(0.80, 0.66, 0.48, 1), hole=(0.20, 0.50, 0.95, 1), cyl=(0.90, 0.15, 0.15, 1),
           body=(0.62, 0.62, 0.64, 1), thread=(1.0, 0.86, 0.0, 1), top=(0.80, 0.66, 0.48, 1))

z = np.load(REC)
meta = json.loads(bytes(z["meta"]).decode())
k = meta["task_names"].index("screwing")
OBJ, HOLE = f"object_{k}", f"hole_{k}"
ENVS = [e for row in meta["tiles"] for e, t in row if t == "screwing"]


def meshes():
    """[(asset, body, verts, faces, role)] for every recorded mesh."""
    out, v0, f0 = [], 0, 0
    for m in meta["meshes"]:
        v = z["mesh_verts"][v0:v0 + m["nv"]]
        f = z["mesh_faces"][f0:f0 + m["nf"]]
        v0, f0 = v0 + m["nv"], f0 + m["nf"]
        role = None
        if m["asset"] == HOLE:
            role = "cyl" if m["nv"] == 32 else ("hole" if m["nv"] > 1000 else "tray")
        elif m["asset"] == OBJ:
            role = "thread" if m["nv"] > 10000 else "body"
        out.append((m["asset"], m["body"], v, f, role, m["rgba"]))
    return out


def quat_mat(q):
    w, x, y, zq = q
    return np.array([[1 - 2 * (y * y + zq * zq), 2 * (x * y - zq * w), 2 * (x * zq + y * w)],
                     [2 * (x * y + zq * w), 1 - 2 * (x * x + zq * zq), 2 * (y * zq - x * w)],
                     [2 * (x * zq - y * w), 2 * (y * zq + x * w), 1 - 2 * (x * x + y * y)]])


def pose(asset, t, e, body=0):
    r = meta["assets"][asset]["rows_env"].index(e)
    return z[f"pos__{asset}"][t, r, body], z[f"quat__{asset}"][t, r, body]


def nums(a, fmt="%.6g"):
    return " ".join(np.char.mod(fmt, np.asarray(a).ravel()))


def flat(v, f):
    """One vertex per face corner, so MuJoCo shades every face flat."""
    return v[f.reshape(-1)], np.arange(f.size).reshape(-1, 3)


def read_obj(path):
    vs, fs = [], []
    for line in open(path):
        if line.startswith("v "):
            vs.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(p.split("/")[0]) - 1 for p in line.split()[1:]]
            fs += [[idx[0], idx[i], idx[i + 1]] for i in range(1, len(idx) - 1)]
    return np.array(vs), np.array(fs)


def prism(sides=24):
    h = CYL_L / 2
    ring = [(CYL_R * math.cos(2 * math.pi * i / sides), CYL_R * math.sin(2 * math.pi * i / sides)) for i in range(sides)]
    v = np.array([(x, y, -h) for x, y in ring] + [(x, y, h) for x, y in ring])
    f = []
    for i in range(sides):
        a, b = i, (i + 1) % sides
        f += [[a, b, b + sides], [a, b + sides, a + sides]]
    f += [[0, i, i - 1] for i in range(2, sides)] + [[sides, sides + i - 1, sides + i] for i in range(2, sides)]
    return v, np.array(f)


def model_xml(assets_xml, world_xml, w, h, ground_z):
    return f"""
<mujoco>
  <compiler inertiafromgeom="false"/>
  <default><geom contype="0" conaffinity="0"/></default>
  <visual><global offwidth="{w}" offheight="{h}"/><quality shadowsize="4096"/>
    <headlight ambient="0.38 0.38 0.38" diffuse="0.45 0.45 0.45" specular="0.1 0.1 0.1"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.95 0.96 0.98" rgb2="0.70 0.73 0.78" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.86 0.86 0.86" rgb2="0.80 0.80 0.80" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="40 40"/>
    {assets_xml}
  </asset>
  <worldbody>
    <light pos="0.4 -0.6 1.2" dir="-0.3 0.5 -1" castshadow="true" diffuse="0.5 0.5 0.5"/>
    <geom type="plane" size="2 2 0.1" pos="0 0 {ground_z}" material="grid"/>
    {world_xml}
  </worldbody>
</mujoco>"""


def camera(lookat, eye):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    e = np.asarray(eye, float)
    cam.distance = float(np.linalg.norm(e))
    fwd = -e / cam.distance
    cam.azimuth = math.degrees(math.atan2(fwd[1], fwd[0]))
    cam.elevation = math.degrees(math.asin(fwd[2]))
    cam.lookat[:] = lookat
    return cam


def render(xml, w, h, cam):
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    r = mujoco.Renderer(m, h, w)
    r.update_scene(d, camera=cam)
    img = r.render()
    r.close()
    return img


def leg_in_fixture(t, e):
    """Leg pose in the fixture frame at frame t of env e: (R, p)."""
    pf, qf = pose(HOLE, t, e)
    pl, ql = pose(OBJ, t, e)
    Rf, Rl = quat_mat(qf), quat_mat(ql)
    return Rf.T @ Rl, Rf.T @ (pl - pf)


def diag():
    ms = meshes()
    thread = [v for a, b, v, f, role, _ in ms if role == "thread"][0]
    T = len(z["time"])
    print("screwing envs", ENVS, "success any", [bool(z["success"][:, e].any()) for e in ENVS])
    for e in ENVS:
        dmin = []
        for t in range(0, T, 3):
            R, p = leg_in_fixture(t, e)
            pts = thread @ R.T + p
            dz = np.maximum(np.abs(pts[:, 2] - CYL_Z) - CYL_L / 2, 0)
            d = min(np.min(np.hypot(np.maximum(np.hypot(pts[:, 0] - x, pts[:, 1] - y) - CYL_R, 0), dz))
                    for x, y in CYL_XY)  # gap between the thread and the nearest cylinder (0: touching)
            dmin.append((t, d))
        ds = np.array([d for _, d in dmin])
        R, p = leg_in_fixture(0, e)
        print(f"env {e}: leg at t0 in fixture frame p={np.round(p, 3)}; thread-to-nearest-cylinder gap: "
              f"min {ds.min()*1000:.1f} mm, t0 {ds[0]*1000:.1f} mm, end {ds[-1]*1000:.1f} mm")
        print("   every 2 s:", [f"{d*1000:.0f}" for d in ds[::20]])
    sel = z["success"][:, ENVS]
    print("first success frame", [int(np.argmax(sel[:, i])) if sel[:, i].any() else None for i in range(len(ENVS))])


def scene_parts(leg_R, leg_p, which, ms):
    """Assets/world XML for the fixture (frame = world) plus the leg at (leg_R, leg_p)."""
    a_xml, w_xml, i = [], [], 0
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, leg_R.reshape(-1))
    leg_geoms = []
    for asset, body, v, f, role, _ in ms:
        if role is None:
            continue
        if role in ("tray", "hole", "cyl") and which != "sim":  # "real": real table top instead; "leg": leg only
            continue
        name = f"m{i}"
        i += 1
        if role in ("tray", "hole", "cyl"):
            vv, ff = (v, f) if role == "hole" else flat(v, f)
        else:
            vv, ff = v, f
        a_xml.append(f'<mesh name="{name}" vertex="{nums(vv)}" face="{nums(ff, "%d")}"/>')
        g = f'<geom type="mesh" mesh="{name}" rgba="{nums(COL[role], "%.3f")}"/>'
        (leg_geoms if role in ("body", "thread") else w_xml).append(g)
    if which == "real":
        tv, tf = read_obj(TOP)
        a_xml.append(f'<mesh name="top" vertex="{nums(tv)}" face="{nums(tf, "%d")}"/>')
        w_xml.append(f'<geom type="mesh" mesh="top" rgba="{nums(COL["top"], "%.3f")}"/>')
    w_xml.append(f'<body pos="{nums(leg_p)}" quat="{nums(quat)}">{"".join(leg_geoms)}</body>')
    return "".join(a_xml), "".join(w_xml)


def stills():
    OUT.mkdir(parents=True, exist_ok=True)
    ms = meshes()
    W, H = 900, 640
    look, eye = np.array([-0.005, 0.005, 0.0]), np.array([0.17, -0.24, 0.22])
    tv, _ = read_obj(TOP)
    print("real top bounds", np.round(tv.min(0), 4), np.round(tv.max(0), 4))
    succ = z["success"]
    e_ok = [e for e in ENVS if succ[:, e].any()][0]
    t_ok = int(np.argmax(succ[:, e_ok]))
    shots = [(e_ok, t_ok, "sim", "sim_goal"), (e_ok, t_ok, "real", "real_goal"), (7, 450, "sim", "sim_touch")]
    for e, t, which, name in shots:
        R, p = leg_in_fixture(t, e)
        a, wx = scene_parts(R, p, which, ms)
        ground = -0.0157 if which == "sim" else float(tv[:, 2].min())
        img = render(model_xml(a, wx, W, H, ground), W, H, camera(look, eye))
        Image.fromarray(img).save(OUT / f"{name}.png")
        print("wrote", OUT / f"{name}.png", "env", e, "frame", t, "t", float(z["time"][t]))
    # close-up of the touch: camera at the thread point nearest to a cylinder
    thread = [v for a, b, v, f, role, _ in ms if role == "thread"][0]
    R, p = leg_in_fixture(450, 7)
    pts = thread @ R.T + p
    gaps = [np.hypot(pts[:, 0] - x, pts[:, 1] - y) for x, y in CYL_XY]
    c = int(np.argmin([g.min() for g in gaps]))
    near = pts[np.argmin(gaps[c])]
    mid = (near + np.array([CYL_XY[c][0], CYL_XY[c][1], CYL_Z])) / 2
    out_dir = np.sign(np.array([CYL_XY[c][0], CYL_XY[c][1]]))  # look from outside the tray corner, slightly above
    zeye = np.array([0.05 * out_dir[0] - 0.04, 0.05 * out_dir[1] - 0.06, 0.07])
    a, wx = scene_parts(R, p, "sim", ms)
    img = render(model_xml(a, wx, W, H, -0.0157), W, H, camera(mid, zeye))
    Image.fromarray(img).save(OUT / "sim_touch_zoom.png")
    print("wrote", OUT / "sim_touch_zoom.png", "cylinder", c, "near", np.round(near, 3))
    # the leg alone, lying along x: grey body, yellow thread at one end
    a, wx = scene_parts(np.eye(3), np.array([0.0, 0.0, 0.0153]), "leg", ms)
    img = render(model_xml(a, wx, 800, 400, 0.0), 800, 400, camera([0.0, 0.0, 0.015], [0.03, -0.11, 0.06]))
    Image.fromarray(img).save(OUT / "leg.png")
    print("wrote", OUT / "leg.png")
    # cylinder (exact, as PhysX sees the URDF <cylinder>) vs the 24-sided prism of the 10/15 test, same size
    pv, pf = flat(*prism(24))
    a = f'<mesh name="prism" vertex="{nums(pv)}" face="{nums(pf, "%d")}"/>'
    wx = (f'<geom type="cylinder" size="{CYL_R} {CYL_L / 2}" pos="-0.022 0 {CYL_L / 2}" rgba="{nums(COL["cyl"], "%.3f")}"/>'
          f'<geom type="mesh" mesh="prism" pos="0.022 0 {CYL_L / 2}" rgba="{nums(COL["cyl"], "%.3f")}"/>')
    img = render(model_xml(a, wx, 800, 400, 0.0), 800, 400, camera([0, 0, 0.012], [0.0, -0.085, 0.05]))
    Image.fromarray(img).save(OUT / "cylinder_vs_prism.png")
    print("wrote", OUT / "cylinder_vs_prism.png")


def video(seconds=None):
    """The 3 screwing tiles of the recording, close up, recoloured; robot drawn as recorded."""
    OUT.mkdir(parents=True, exist_ok=True)
    ms = meshes()
    W, H = 480, 360
    a_xml, bodies, i = [], {}, 0
    for asset, body, v, f, role, rgba in ms:
        if asset not in ("robot", OBJ, HOLE):
            continue
        if v.shape[0] < 4 or np.ptp(v, axis=0).max() < 1e-6:
            continue
        name = f"m{i}"
        i += 1
        a_xml.append(f'<mesh name="{name}" vertex="{nums(v)}" face="{nums(f, "%d")}"/>')
        c = COL[role] if role else rgba
        bodies.setdefault((asset, body), []).append(f'<geom type="mesh" mesh="{name}" rgba="{nums(c, "%.3f")}"/>')
    keys = list(bodies)
    w_xml = "".join(f'<body name="b{j}" mocap="true">{"".join(bodies[key])}</body>' for j, key in enumerate(keys))
    m = mujoco.MjModel.from_xml_string(model_xml("".join(a_xml), w_xml, W, H, 0.0))
    d = mujoco.MjData(m)
    mocap = {key: int(m.body(f"b{j}").mocapid[0]) for j, key in enumerate(keys)}
    r = mujoco.Renderer(m, H, W)
    body_idx = {a: {b: j for j, b in enumerate(info["body_names"])} for a, info in meta["assets"].items()}
    T = len(z["time"]) if seconds is None else int(seconds / meta["dt"])
    vids = [7, 11]  # env 7 drops the leg next to a cylinder (from ~12 s); env 11 succeeds at 12.9 s
    tiles = [[(e, "screwing") for e in vids]]
    writer = Writer(OUT / "screw_closeup", 1.0 / meta["dt"])
    frames = np.zeros((meta["num_envs"], H, W, 3), np.uint8)
    for t in range(T):
        for e in vids:
            for (asset, body), mid in mocap.items():
                row = meta["assets"][asset]["rows_env"].index(e)
                bi = body_idx[asset][body]
                d.mocap_pos[mid] = z[f"pos__{asset}"][t, row, bi]
                d.mocap_quat[mid] = z[f"quat__{asset}"][t, row, bi]
            mujoco.mj_kinematics(m, d)
            pf, _ = pose(HOLE, t, e)
            cam = camera(pf + np.array([0.0, 0.0, 0.02]), [0.17, -0.22, 0.17])
            r.update_scene(d, camera=cam)
            frames[e] = r.render()
        prog = z["progress"][t] if "progress" in z.files else None
        mg = z["max_goals"][t] if "max_goals" in z.files else None
        notes = [f"goals {prog[e]}/{mg[e]}" if prog is not None else "" for e in range(meta["num_envs"])]
        writer.add(compose(frames, tiles, z["success"][t].tolist(), float(z["time"][t]), (W, H), len(vids), notes))
    writer.close()
    r.close()
    print("wrote", OUT / "screw_closeup.mp4", T, "frames")


if __name__ == "__main__":
    {"diag": diag, "stills": stills, "video": video}[sys.argv[1]]()
