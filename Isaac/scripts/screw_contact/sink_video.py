"""Side-by-side video for the meeting page (2026-10-21): the same screwing env, same seed and policy, official
cylinders (left) vs 24-sided prisms (right), first seconds after the reset drop. Colours as fixture_figs.py.

    MUJOCO_GL=egl ~/envs/render/bin/python sink_video.py ORIG.npz PRISM.npz ENV SECONDS OUT.mp4
"""
import json
import math
import os
import sys

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio.v2 as iio  # noqa: E402
import mujoco  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

COL = dict(tray=(0.80, 0.66, 0.48, 1), hole=(0.20, 0.50, 0.95, 1), cyl=(0.90, 0.15, 0.15, 1),
           body=(0.62, 0.62, 0.64, 1), thread=(1.0, 0.86, 0.0, 1))
W, H = 560, 420


def nums(a, fmt="%.6g"):
    return " ".join(np.char.mod(fmt, np.asarray(a).ravel()))


def build(path):
    z = np.load(path)
    meta = json.loads(bytes(z["meta"]).decode())
    k = meta["task_names"].index("screwing")
    obj, hole = f"object_{k}", f"hole_{k}"
    a_xml, bodies, v0, f0, i = [], {}, 0, 0, 0
    for m in meta["meshes"]:
        v = z["mesh_verts"][v0:v0 + m["nv"]]
        f = z["mesh_faces"][f0:f0 + m["nf"]]
        v0, f0 = v0 + m["nv"], f0 + m["nf"]
        if m["asset"] not in ("robot", obj, hole) or m["nf"] == 0 or np.ptp(v, axis=0).max() < 1e-6:
            continue
        role = None
        if m["asset"] == hole:
            role = "cyl" if m["nv"] == 32 else ("hole" if m["nv"] > 1000 else "tray")
        elif m["asset"] == obj:
            role = "thread" if m["nv"] > 10000 else "body"
        c = COL[role] if role else m["rgba"]
        a_xml.append(f'<mesh name="m{i}" vertex="{nums(v)}" face="{nums(f, "%d")}"/>')
        bodies.setdefault((m["asset"], m["body"]), []).append(f'<geom type="mesh" mesh="m{i}" rgba="{nums(c, "%.3f")}"/>')
        i += 1
    keys = list(bodies)
    xml = f"""<mujoco><compiler inertiafromgeom="false"/><default><geom contype="0" conaffinity="0"/></default>
<visual><global offwidth="{W}" offheight="{H}"/><quality shadowsize="4096"/>
<headlight ambient="0.38 0.38 0.38" diffuse="0.45 0.45 0.45" specular="0.1 0.1 0.1"/></visual>
<asset><texture type="skybox" builtin="gradient" rgb1="0.95 0.96 0.98" rgb2="0.70 0.73 0.78" width="256" height="256"/>
<texture name="grid" type="2d" builtin="checker" rgb1="0.86 0.86 0.86" rgb2="0.80 0.80 0.80" width="512" height="512"/>
<material name="grid" texture="grid" texrepeat="40 40"/>{"".join(a_xml)}</asset>
<worldbody><light pos="0.4 -0.6 1.2" dir="-0.3 0.5 -1" castshadow="true" diffuse="0.5 0.5 0.5"/>
<geom type="plane" size="2 2 0.1" pos="0 0 0" material="grid"/>
{"".join(f'<body name="b{j}" mocap="true">{"".join(bodies[key])}</body>' for j, key in enumerate(keys))}
</worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    mocap = {key: int(model.body(f"b{j}").mocapid[0]) for j, key in enumerate(keys)}
    bidx = {a: {b: j for j, b in enumerate(info["body_names"])} for a, info in meta["assets"].items()}
    env = int(sys.argv[3]); T = int(float(sys.argv[4]) / meta["dt"])
    pos = {a: np.asarray(z[f"pos__{a}"][:T, meta["assets"][a]["rows_env"].index(env)]) for a in ("robot", obj, hole)}
    quat = {a: np.asarray(z[f"quat__{a}"][:T, meta["assets"][a]["rows_env"].index(env)]) for a in ("robot", obj, hole)}
    times = np.asarray(z["time"][:T])
    return (pos, quat, times), meta, model, mocap, bidx, hole


def camera(lookat):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    e = np.array([0.16, -0.20, 0.15])
    cam.distance = float(np.linalg.norm(e))
    fwd = -e / cam.distance
    cam.azimuth = math.degrees(math.atan2(fwd[1], fwd[0]))
    cam.elevation = math.degrees(math.asin(fwd[2]))
    cam.lookat[:] = lookat
    return cam


def main():
    orig, prism, env, seconds, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
    sides = [build(orig), build(prism)]
    rends = [mujoco.Renderer(s[2], H, W) for s in sides]
    datas = [mujoco.MjData(s[2]) for s in sides]
    labels = ["official cylinders", "24-sided prisms (test only)"]
    z0, meta0 = sides[0][0], sides[0][1]
    T = len(z0[2])
    writer = iio.get_writer(out, fps=1.0 / meta0["dt"], codec="libx264", quality=7, macro_block_size=8)
    for t in range(T):
        tiles = []
        for (z, meta, model, mocap, bidx, hole), r, d, lab in zip(sides, rends, datas, labels):
            for (asset, body), mid in mocap.items():
                d.mocap_pos[mid] = z[0][asset][t, bidx[asset][body]]
                d.mocap_quat[mid] = z[1][asset][t, bidx[asset][body]]
            mujoco.mj_kinematics(model, d)
            r.update_scene(d, camera=camera(z[0][hole][t, 0] + np.array([0.0, 0.0, 0.02])))
            im = Image.fromarray(r.render())
            ImageDraw.Draw(im).text((10, 8), f"{lab}   t = {float(z[2][t]):4.2f} s", fill=(20, 20, 20))
            tiles.append(np.asarray(im))
        gap = np.full((H, 6, 3), 255, np.uint8)
        writer.append_data(np.concatenate([tiles[0], gap, tiles[1]], axis=1))
    writer.close()
    print("wrote", out, T, "frames")


if __name__ == "__main__":
    main()
