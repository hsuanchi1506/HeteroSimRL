"""Step time + cloth penetration of the Franka / Kuka-Allegro cloth-lift scenes under a scripted grasp (2026-12-11).

No policy, no training. Built on ~/cloth/il3_bench.py (same timing: CUDA sync before and after each env.step, median over
--steps after --warmup). Differences:
* registers our Kuka-Allegro cloth task (allegro_cloth_env_cfg.py, AC-Lift-Cloth-KukaAllegro);
* actions are a scripted grasp, not random: absolute end-effector pose by differential IK (Franka: the task's own `ik`
  action preset; Allegro: palm_link) + gripper / finger targets. Per episode (150 policy steps): move above the cloth,
  descend onto the cloth ridge, close, lift;
* contact settings (applied before the collision pipeline is built):
    AC_FULLSURF=0        full-surface rigid-soft contact off for every shape (per-vertex contact only);
    AC_KEEP=<regex>      full-surface contact kept only on shapes whose label matches (re.search); every other shape
                         falls back to per-vertex contact. Works for analytic shapes (as IL3_FULLSURF_KEEP) AND for
                         mesh / convex-mesh shapes (IL3_FULLSURF_KEEP cannot reach meshes: Newton 1.9 sends every
                         particle-colliding mesh to its own mesh path before the capable-shape mask is used). For meshes
                         the COLLIDE_PARTICLES flag is cleared only while CollisionPipeline.__init__ runs, so the
                         pipeline files them under per-vertex pairs; the flag is restored right after.
* penetration: every --pen_every steps (outside the timed region) the signed distance of every cloth particle to every
  collision shape of the robot (same sdf functions as Newton's soft-contact kernel; meshes by BVH query) is computed.
  inside = particle centre inside a robot shape (sdf < 0); touch = sdf < particle radius + 1 mm (contact happening).
* --probe: print bodies / shapes / layout and exit after a few steps (no timing).

    python ac_bench.py --task AC-Lift-Cloth-KukaAllegro --num_envs 2048 --warmup 170 --steps 300 --out X --headless \\
        env.curriculum.gravity=null

Add ``env.curriculum.gravity=null``: without it the gravity curriculum restarts at -0.0001 in every new process, so the
cloth is almost weightless while timed (2026-12-16 gravity audit); warm up past the first env reset (>= 168 steps).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import time

import gymnasium as gym
import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_rl.entrypoints.common import apply_env_overrides
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import allegro_cloth_env_cfg  # noqa: E402,F401

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--warmup", type=int, default=30)
parser.add_argument("--pen_every", type=int, default=5)
parser.add_argument("--probe", action="store_true")
parser.add_argument("--out", required=True)
parser.add_argument("--disable_fabric", action="store_true", default=False)
add_launcher_args(parser)
parser.set_defaults(device=None, visualizer=[])
args, hydra_args = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_args

FS0 = os.environ.get("AC_FULLSURF", "") == "0"
KEEP = os.environ.get("AC_KEEP", "")
ALLEGRO = "Allegro" in args.task
INFO = {}


def contact_patches():
    import warp as wp
    from newton import ShapeFlags
    from newton._src.geometry.types import GeoType
    from newton._src.sim import collide

    mesh_types = (int(GeoType.MESH), int(GeoType.CONVEX_MESH))
    _mask = collide._full_surface_capable_shape_mask

    def mask(model):
        m = _mask(model)
        if KEEP:
            labels = list(getattr(model, "shape_label", []) or [])
            keep = np.array([bool(re.search(KEEP, str(l))) for l in labels] + [False] * (len(m) - len(labels)))[: len(m)]
            m = m & keep
        return m

    collide._full_surface_capable_shape_mask = mask
    _ci = collide.CollisionPipeline.__init__

    def ci(self, model, *a, **k):
        if FS0:
            k["enable_rigid_soft_full_surface_contact"] = False
        on = bool(k.get("enable_rigid_soft_full_surface_contact"))
        saved = None
        labels = list(getattr(model, "shape_label", []) or [])
        stype = model.shape_type.numpy() if model.shape_count else np.zeros(0, int)
        flags = model.shape_flags.numpy() if model.shape_count else np.zeros(0, int)
        cp = (flags & int(ShapeFlags.COLLIDE_PARTICLES)) != 0
        is_mesh = np.isin(stype, mesh_types)
        if on and KEEP and model.shape_count:
            drop = np.array([is_mesh[i] and cp[i] and not re.search(KEEP, str(labels[i]) if i < len(labels) else "")
                             for i in range(model.shape_count)], dtype=bool)
            if drop.any():
                saved = flags.copy()
                nf = flags.copy()
                nf[drop] &= ~int(ShapeFlags.COLLIDE_PARTICLES)
                model.shape_flags.assign(wp.array(nf, dtype=model.shape_flags.dtype, device=model.shape_flags.device))
        try:
            _ci(self, model, *a, **k)
        finally:
            if saved is not None:
                model.shape_flags.assign(wp.array(saved, dtype=model.shape_flags.dtype, device=model.shape_flags.device))
        if not model.shape_count or not int(getattr(model, "particle_count", 0) or 0):
            return
        fs_analytic = (mask(model) & ~is_mesh & cp) if on else np.zeros(len(stype), bool)
        fs_mesh = (is_mesh & cp & np.array([not KEEP or bool(re.search(KEEP, str(labels[i]) if i < len(labels) else ""))
                                             for i in range(len(stype))])) if on else np.zeros(len(stype), bool)
        w = model.shape_world.numpy()
        w0 = (w == 0)
        short = lambda idx: sorted({str(labels[i]).split("/Robot/")[-1].split("/World/envs/env_0/")[-1] for i in idx})
        rec = dict(
            full_surface=on, keep=KEEP,
            particle_shapes_env0=int((cp & w0).sum()),
            fullsurf_analytic_env0=short(np.nonzero(fs_analytic & w0)[0]),
            fullsurf_mesh_env0=short(np.nonzero(fs_mesh & w0)[0]),
            n_particle_pairs=int(self.soft_rigid_contact_pairs.shape[0]),
            n_edge_pairs=int(self.soft_edge_rigid_pairs.shape[0]),
            n_face_pairs=int(self.soft_face_rigid_pairs.shape[0]),
            mesh_path=self._soft_mesh_contact_data is not None,
            soft_contact_max=int(getattr(self, "soft_contact_max", -1) or -1),
        )
        INFO.setdefault("pipelines", []).append(rec)
        print("AC_PIPELINE " + json.dumps(rec), flush=True)

    collide.CollisionPipeline.__init__ = ci

    # AC_VBD_ITERS=<int>: SolverVBD.iterations right after construction (as IL3_VBD_ITERS in il3_contact_knobs.py;
    # the Hydra path env.sim.physics.solver_cfg.entries.1... fails on the list in this Isaac Lab)
    from newton._src.solvers.vbd import solver_vbd as sv

    _vi = sv.SolverVBD.__init__

    def vi(self, *a, **k):
        _vi(self, *a, **k)
        if os.environ.get("AC_VBD_ITERS"):
            self.iterations = int(os.environ["AC_VBD_ITERS"])
        INFO.setdefault("vbd_iterations", []).append(int(self.iterations))
        print(f"AC_VBD_ITERS {self.iterations}", flush=True)

    sv.SolverVBD.__init__ = vi


contact_patches()


def gpu_mem_mib():
    import subprocess

    out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    mine, others = None, []
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    for line in out.splitlines():
        g, pid, mem = [s.strip() for s in line.split(",")]
        if int(pid) == os.getpid():
            mine = int(mem)
        elif g == uuid:
            others.append((int(pid), int(mem)))
    return mine, others


def make_pen_kernel():
    import warp as wp
    from newton._src.geometry.kernels import (
        mesh_query_point_sign, resolve_mesh_sign_method, sdf_box, sdf_capsule, sdf_cylinder, sdf_sphere)
    from newton._src.geometry.types import GeoType
    from newton._src.core.types import Axis

    SPH, BOX, CAP, CYL, MESH, CMESH = (int(GeoType.SPHERE), int(GeoType.BOX), int(GeoType.CAPSULE),
                                       int(GeoType.CYLINDER), int(GeoType.MESH), int(GeoType.CONVEX_MESH))
    AZ = int(Axis.Z)

    @wp.kernel
    def pen(pq: wp.array(dtype=wp.vec3), pworld: wp.array(dtype=int), body_q: wp.array(dtype=wp.transform),
            shape_transform: wp.array(dtype=wp.transform), shape_body: wp.array(dtype=int),
            shape_type: wp.array(dtype=int), shape_scale: wp.array(dtype=wp.vec3),
            shape_src: wp.array(dtype=wp.uint64), mesh_props: wp.array(dtype=wp.int32),
            table: wp.array2d(dtype=int), out: wp.array(dtype=float)):
        p, h = wp.tid()
        wi = pworld[p]
        if wi < 0:
            return
        s = table[wi, h]
        if s < 0:
            return
        X = shape_transform[s]
        b = shape_body[s]
        if b >= 0:
            X = wp.transform_multiply(body_q[b], X)
        x = wp.transform_point(wp.transform_inverse(X), pq[p])
        sc = shape_scale[s]
        t = shape_type[s]
        d = float(1.0e6)
        if t == SPH:
            d = sdf_sphere(x, sc[0])
        if t == BOX:
            d = sdf_box(x, sc[0], sc[1], sc[2])
        if t == CAP:
            d = sdf_capsule(x, sc[0], sc[1], AZ)
        if t == CYL:
            d = sdf_cylinder(x, sc[0], sc[1], AZ, -1.0, sc[2])
        if t == MESH or t == CMESH:
            ms = wp.min(wp.min(wp.abs(sc[0]), wp.abs(sc[1])), wp.abs(sc[2]))
            q = mesh_query_point_sign(shape_src[s], wp.cw_div(x, sc), 0.05 / ms, resolve_mesh_sign_method(mesh_props[s]))
            if q.result:
                cp = wp.cw_mul(wp.mesh_eval_position(shape_src[s], q.face, q.u, q.v), sc)
                d = wp.length(x - cp) * q.sign
        wp.atomic_min(out, p, d)

    return pen


class Pen:
    """Signed distance of every cloth particle to the robot's collision shapes (same world)."""

    def __init__(self, be, robot_re):
        import warp as wp
        from newton import ShapeFlags

        self.wp, self.be = wp, be
        m = be.model
        self.m = m
        labels = list(m.shape_label)
        flags = m.shape_flags.numpy()
        world = m.shape_world.numpy()
        body = m.shape_body.numpy()
        coll = (flags & int(ShapeFlags.COLLIDE_SHAPES)) != 0
        rx = re.compile(robot_re)
        nw = int(m.world_count)
        per = [[] for _ in range(nw)]
        for i, l in enumerate(labels):
            if coll[i] and body[i] >= 0 and world[i] >= 0 and l and rx.search(l):
                per[world[i]].append(i)
        H = max(len(x) for x in per)
        tab = -np.ones((nw, H), np.int32)
        for wi, x in enumerate(per):
            tab[wi, : len(x)] = x
        self.H, self.n_env0 = H, len(per[0])
        self.names_env0 = [labels[i].split("/Robot/")[-1] for i in per[0]]
        self.table = wp.array(tab, dtype=int, device=m.device)
        self.out = wp.zeros(int(m.particle_count), dtype=float, device=m.device)
        self.kernel = make_pen_kernel()
        self.pw = torch.as_tensor(m.particle_world.numpy()).to(torch.device(str(m.device)))
        self.radius = float(m.particle_radius.numpy().max())
        self.samples = []

    def measure(self, step):
        wp, m, st = self.wp, self.m, self.be.state_0
        self.out.fill_(1.0e6)
        wp.launch(self.kernel, dim=(int(m.particle_count), self.H),
                  inputs=[st.particle_q, m.particle_world, st.body_q, m.shape_transform, m.shape_body, m.shape_type,
                          m.shape_scale, m.shape_source_ptr, m._shape_mesh_properties, self.table, self.out],
                  device=m.device)
        d = wp.to_torch(self.out)
        inside = d < 0
        touch = d < self.radius + 1e-3
        nw = int(m.world_count)
        ins_env = torch.zeros(nw, device=d.device).index_add_(0, self.pw, inside.float())
        tou_env = torch.zeros(nw, device=d.device).index_add_(0, self.pw, touch.float())
        self.samples.append(dict(
            step=step,
            inside_per_env=float(ins_env.mean()), envs_with_inside=float((ins_env > 0).float().mean()),
            touch_per_env=float(tou_env.mean()), envs_touching=float((tou_env > 0).float().mean()),
            max_depth_mm=float(max(0.0, -float(d.min())) * 1000),
            p99_depth_mm_of_inside=float(torch.quantile(-d[inside], 0.99) * 1000) if int(inside.sum()) else 0.0,
        ))

    def summary(self):
        s = self.samples
        if not s:
            return {}
        k = lambda key: float(np.mean([x[key] for x in s]))
        return dict(pen_samples=len(s), robot_shapes_env0=self.n_env0,
                    inside_per_env_mean=k("inside_per_env"), envs_with_inside_mean=k("envs_with_inside"),
                    touch_per_env_mean=k("touch_per_env"), envs_touching_mean=k("envs_touching"),
                    max_depth_mm=float(max(x["max_depth_mm"] for x in s)),
                    inside_per_env_peak=float(max(x["inside_per_env"] for x in s)))


class Script:
    """Scripted grasp of the standing cloth sheet's top edge, in the robot root frame (root rotation is identity in both
    scenes). Phases by episode step: 0-39 hold above the cloth top, 40-69 descend, 70-89 close, 90-149 lift 0.2 m.
    The cloth reference (centre xy, top z) is taken at the first step after reset.
    Franka: the task's `ik` preset (panda_hand + 0.107 m = between the fingertips), hand straight down with the fingers
    closing along y (AC_FRANKA_QUAT, xyzw, default 1,0,0,0), grasp point 2 cm below the cloth top.
    Allegro: palm_link pose. The target orientation turns the hand so the palm->middle-fingertip direction points down
    (-z) and the thumb lies across the sheet (+-y, whichever needs less turning); the palm position puts the midpoint of
    the middle fingertip and the thumb tip AC_DEPTH (default 8 cm: the arm stops short of deeper targets, see README) below the cloth top, on the sheet."""

    def __init__(self, u):
        from isaaclab.utils import math as mu

        self.u = u
        self.robot = u.scene["robot"]
        self.arm = u.action_manager.get_term("arm_action")
        self.dim = u.action_manager.total_action_dim
        pos, quat = self.arm._compute_frame_pose()
        self.quat0 = quat.clone()
        self.off = torch.zeros(u.num_envs, 3, device=u.device)
        self.depth = float(os.environ.get("AC_DEPTH", "0.08" if ALLEGRO else "0.02"))
        self.above = float(os.environ.get("AC_ABOVE", "0.12"))
        if ALLEGRO:
            hand = u.action_manager.get_term("hand_action")
            jid = hand._joint_ids
            dj = self.robot.data.default_joint_pos
            dj = (dj.torch if hasattr(dj, "torch") else dj)[:, jid].clone()
            names = list(hand._joint_names)
            close = dj.clone()
            for c, nm in enumerate(names):
                if re.match(r"(index|middle|ring)_joint_[123]", nm):
                    close[:, c] += float(os.environ.get("AC_CLOSE_F", "0.5"))
                if re.match(r"thumb_joint_[23]", nm):
                    close[:, c] += float(os.environ.get("AC_CLOSE_T", "0.4"))
            self.open, self.close = dj, close
            bp = self.robot.data.body_pos_w
            bp = bp.torch if hasattr(bp, "torch") else bp
            bn = list(self.robot.body_names)
            palm, mid, th = (bp[:, bn.index(k)] for k in ("palm_link", "middle_biotac_tip", "thumb_biotac_tip"))
            f = torch.nn.functional.normalize(mid - palm, dim=-1)
            t_ = th - palm
            t_ = torch.nn.functional.normalize(t_ - (t_ * f).sum(-1, keepdim=True) * f, dim=-1)
            B0 = torch.stack([f, t_, torch.cross(f, t_, dim=-1)], dim=-1)  # columns
            sgn = torch.where(t_[:, 1:2] >= 0, 1.0, -1.0)
            fz = torch.tensor([0.0, 0.0, -1.0], device=u.device).expand_as(f)
            ty = torch.cat([torch.zeros_like(sgn), sgn, torch.zeros_like(sgn)], -1)
            B1 = torch.stack([fz, ty, torch.cross(fz, ty, dim=-1)], dim=-1)
            Rd = B1 @ B0.transpose(1, 2)
            R0 = mu.matrix_from_quat(quat)
            self.quat0 = mu.quat_from_matrix(Rd @ R0)
            # palm target = sheet point - rotated (grip midpoint - palm)
            self.off = (Rd @ (0.5 * (mid + th) - palm).unsqueeze(-1)).squeeze(-1)
            print(f"AC_SCRIPT palm {palm[0].tolist()} grip-mid offset after turn {self.off[0].tolist()} quat0 {quat[0].tolist()} "
                  f"target quat {self.quat0[0].tolist()} hand joints {names}", flush=True)
        else:
            # Franka: hand straight down, fingers closing along world y (across the sheet): 180 deg about x (xyzw)
            qf = [float(v) for v in os.environ.get("AC_FRANKA_QUAT", "1,0,0,0").split(",")]
            self.quat0 = torch.tensor(qf, device=u.device).expand(u.num_envs, 4).clone()
            print(f"AC_SCRIPT franka quat at reset {quat[0].tolist()} target quat {qf}", flush=True)
        self.c_ref = None

    def cloth(self, be):
        n = self.u.num_envs
        pq = self.be_pq(be).view(n, -1, 3)
        root = self.robot.data.root_pos_w
        root = root.torch if hasattr(root, "torch") else root
        c = pq.mean(1) - root
        top = pq[..., 2].max(1).values - root[:, 2]
        return c, top

    @staticmethod
    def be_pq(be):
        import warp as wp
        return wp.to_torch(be.state_0.particle_q)

    def act(self, be):
        u = self.u
        t = u.episode_length_buf.float()
        c, top = self.cloth(be)
        if self.c_ref is None:
            self.c_ref, self.top_ref = c.clone(), top.clone()
        early = t < 2  # the sheet stands still right after reset; later it moves with the hand
        self.c_ref = torch.where(early[:, None], c, self.c_ref)
        self.top_ref = torch.where(early, top, self.top_ref)
        grip = self.c_ref.clone()
        grip[:, 2] = self.top_ref - self.depth
        f_desc = ((t - 40) / 30).clamp(0, 1)
        f_lift = ((t - 90) / 30).clamp(0, 1)
        tgt = grip - self.off
        tgt[:, 2] += self.above * (1 - f_desc) + 0.2 * f_lift
        a = torch.zeros(u.num_envs, self.dim, device=u.device)
        a[:, :3] = tgt
        a[:, 3:7] = self.quat0
        g = ((t - 70) / 20).clamp(0, 1)
        if ALLEGRO:
            a[:, 7:] = self.open + (self.close - self.open) * g[:, None]
        else:
            a[:, 7] = torch.where(t >= 70, -1.0, 1.0)
        return a


def names_all(robot):
    return robot.joint_names


def main():
    torch.manual_seed(42)
    t0 = time.perf_counter()
    env_cfg, _ = resolve_task_config(args.task, "")
    apply_env_overrides(args, env_cfg)
    args.device = env_cfg.sim.device
    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        env = gym.make(args.task, cfg=env_cfg)
        cleanup.callback(env.close)
        env.reset()
        u = env.unwrapped
        from isaaclab.sim import SimulationContext

        be = SimulationContext.instance().backend_manager.backend
        build_s = time.perf_counter() - t0
        robot_re = r"/Robot/"
        pen = Pen(be, robot_re)
        sc = Script(u)
        m = be.model
        print(f"AC_INFO particles/env {int(m.particle_count) // u.num_envs} radius {pen.radius} robot collision shapes env0 "
              f"{pen.n_env0}: {pen.names_env0}", flush=True)
        if args.probe:
            from newton._src.geometry.types import GeoType
            labels = list(m.shape_label)
            sw = m.shape_world.numpy()
            st, ss, sf = m.shape_type.numpy(), m.shape_scale.numpy(), m.shape_flags.numpy()
            for i, l in enumerate(labels):
                if sw[i] in (0, -1):
                    print(f"AC_SHAPE {i} w{sw[i]} {GeoType(int(st[i])).name} scale {np.round(ss[i], 4).tolist()} flags {int(sf[i])} {l}")
            bl = list(m.body_label)
            bw = m.body_world.numpy()
            r = sc.robot
            bp = r.data.body_pos_w
            bp = (bp.torch if hasattr(bp, "torch") else bp)[0] - u.scene.env_origins[0]
            for j, nm in enumerate(r.body_names):
                print(f"AC_BODY {nm} pos {np.round(bp[j].tolist(), 3).tolist()}")
            print("AC_BODY_LABELS_ENV0 " + json.dumps([l for i, l in enumerate(bl) if bw[i] == 0]))
            pos, quat = sc.arm._compute_frame_pose()
            print(f"AC_EE pos {pos[0].tolist()} quat(xyzw) {quat[0].tolist()} joints {r.joint_names}")
            c, top = sc.cloth(be)
            print(f"AC_CLOTH centre {c[0].tolist()} top {float(top[0])}")
        step_ms, k_total = [], args.warmup + args.steps
        if args.probe:
            k_total = int(os.environ.get("AC_PROBE_STEPS", "150"))
        for k in range(k_total):
            with torch.inference_mode():
                act = sc.act(be)
            torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.inference_mode():
                env.step(act)
            torch.cuda.synchronize()
            if k >= args.warmup and not args.probe:
                step_ms.append((time.perf_counter() - t) * 1000)
            if k % args.pen_every == 0:
                pen.measure(k)
                if args.probe and k % 10 == 0:
                    pos, quat = sc.arm._compute_frame_pose()
                    c, top = sc.cloth(be)
                    print(f"AC_TRACE k {k} t {int(u.episode_length_buf[0])} ee {np.round(pos[0].tolist(), 3).tolist()} "
                          f"cloth {np.round(c[0].tolist(), 3).tolist()} top {float(top[0]):.3f} pen {json.dumps(pen.samples[-1])}",
                          flush=True)
        summary = dict(task=args.task, hydra_args=hydra_args, vbd_iterations=INFO.get("vbd_iterations"), env_keep=KEEP, env_fullsurf0=FS0, num_envs=int(u.num_envs),
                       physics_dt=float(u.physics_dt), decimation=int(u.cfg.decimation), build_s=round(build_s, 1),
                       step_ms_median=float(np.median(step_ms)) if step_ms else None,
                       step_ms_p90=float(np.percentile(step_ms, 90)) if step_ms else None,
                       gpu_mem_and_other_procs=gpu_mem_mib(), pipelines=INFO.get("pipelines"), **pen.summary())
        with open(args.out + ".json", "w") as f:
            json.dump(dict(summary, step_ms=step_ms, pen=pen.samples), f)
        print("AC_JSON " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
