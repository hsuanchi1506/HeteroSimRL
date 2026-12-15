"""Success rate of a trained cloth policy under a chosen physics setting (2026-10-31).

``isaaclab play`` with a checkpoint, unchanged, except that every episode that ends is counted: whether the task's own
success flag ended up true (the reward term that feeds ``Metrics/success_rate`` during training), which termination
term ended it, how long it was, and whether the robot or the cloth state was NaN at that point. After --steps policy
steps the counts go to --out (JSON) and the process stops. Physics settings go on the command line as for training
(``physics=physx``, ``env.sim.physics.num_substeps=8``, the full-surface override, IL3_* environment variables), so a
policy trained under one setting can be run under another.

The task ramps gravity from -0.0001 to -9.81 over the first 10,000 environment steps (curriculum term ``gravity``),
and play starts that count at 0, so pass ``env.curriculum.gravity=null``: the reset event then sets -9.81.

    python il3_eval.py --out x.json --steps 450 -- play --rl_library rsl_rl --task Isaac-Lift-Cloth-Franka \\
        --num_envs 2048 --checkpoint model_1499.pt env.curriculum.gravity=null env.sim.physics.num_substeps=8
"""

import argparse
import functools
import json
import os
import runpy
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import il3_listidx  # noqa: E402,F401  (list-index overrides)
import il3_upright  # noqa: E402  (kabsch_fit; with IL3_UPRIGHT_DEG set, success also needs the object upright)

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--steps", type=int, default=450, help="Policy steps to run (an episode is 150 steps).")
p.add_argument("--trace_steps", type=int, default=0,
               help="2026-11-01: for the first N policy steps, the mean over envs of |joint_vel| / joint_vel_limits per "
                    "joint and of |action| per action dimension (all envs start their first episode at step 0); "
                    "from the H1 runs also cloth height, cloth height span, end-effector-to-cloth distance.")
p.add_argument("--zero_action", action="store_true",
               help="2026-11-02: replace the policy's action with zeros. The arm action is relative (target = current "
                    "joint position + 0.03 x action), so zero holds each joint where it is, and a joint that moves is "
                    "pushed by something other than its drive (gravity). Gripper action 0 is the middle of its range.")
p.add_argument("--shape", default=None,
               help="2026-11-04: the shape of "
                    "the deformable in every episode, to this .npz. The task counts success when the COM (the mean of "
                    "the nodes) comes within 5 cm of the goal and does not look at the shape. Rest shape = "
                    "default_nodal_state_w (the mesh as spawned). Every policy step, right after the task's success "
                    "reward term runs (so on the same state it judged): the rotation that best fits the rest shape to "
                    "the nodes, both centered on the node mean (Kabsch); shape_rmse = RMS node distance after that fit; "
                    "goal_rmse = RMS node distance to the rest shape put with its mean on the goal and with that "
                    "rotation = sqrt(com_dist^2 + shape_rmse^2). Kept per episode: the values and the fitted shape at "
                    "the first step the task counts as success and at the last step, the minimum goal_rmse, and the "
                    "node nearest the end effector at the first success step; also the centered nodes in world axes "
                    "(z up) at the first success step, for pictures. 2026-11-04 later: tilt (il3_upright.py) at the "
                    "first success step and its minimum over the steps that meet the task's success condition; "
                    "16:10: also at the last step.")
p.add_argument("--cable_grasp", action="store_true",
               help="2026-11-06 (grasp different points of the cable): for Isaac-Lift-Cable-Franka, per episode the "
                    "policy step at which the task first counts success and the cable segment nearest the end effector "
                    "at that step (0 and 11 = the two ends, 6 = the segment the task sends to the goal); summary line "
                    "IL3_GRASP.")
args, rest = p.parse_known_args()
if rest and rest[0] == "--":
    rest = rest[1:]

if os.environ.get("IL3_GATHER_LINEAR") or os.environ.get("IL3_FULLSURF_SHAPES") or os.environ.get("IL3_FULLSURF_AUTO") or os.environ.get("IL3_FULLSURF_REPORT"):
    import il3_fast_contacts

    FAST = il3_fast_contacts.apply()
else:
    FAST = {}

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

S = dict(steps=0, episodes=0, success=0, robot_nan=0, cloth_nan=0, ep_len_sum=0, term=Counter(), step_s=[],
         jv_joint=Counter(), jv_step=Counter(), trace=[])
T = {"t": None, "succ": None}


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def success_term(env):
    if T["succ"] is None:
        from isaaclab_tasks.core.lift.mdp.rewards import _GoalDistanceReward

        for cfg in env.reward_manager._term_cfgs:
            if isinstance(cfg.func, _GoalDistanceReward):
                T["succ"] = cfg.func
                break
    return T["succ"]


# 2026-11-04 --shape: per-env buffers (on the GPU) and per-episode records (on the CPU), see the --shape help.
SH = {}
SH_VALS = ("f_step", "f_com", "f_rmse", "f_max", "min_goal", "last_com", "last_rmse", "last_max", "f_tilt",
           "min_tilt_at_goal", "last_tilt")
SH_INF = ("min_goal", "min_tilt_at_goal")


def shape_step(env, term, kw):
    from isaaclab.managers import SceneEntityCfg
    from isaaclab_tasks.core.lift.mdp.rewards import _deformable_com_goal_metrics

    asset_cfg = kw.get("asset_cfg") or SceneEntityCfg("deformable")
    a = env.scene[asset_cfg.name]
    x = _t(a.data.nodal_pos_w)
    r = _t(a.data.default_nodal_state_w)[..., :3]
    E, N = x.shape[0], x.shape[1]
    if not SH:
        nan = lambda: torch.full((E,), float("nan"), device=x.device)  # noqa: E731
        SH.update({k: nan() for k in SH_VALS})
        SH.update(snap=torch.zeros(E, dtype=torch.bool, device=x.device),
                  f_grasp=torch.full((E,), -1, dtype=torch.long, device=x.device),
                  f_shape=torch.full((E, N, 3), float("nan"), device=x.device),
                  f_world=torch.full((E, N, 3), float("nan"), device=x.device),
                  last_shape=torch.full((E, N, 3), float("nan"), device=x.device),
                  rest0=(r[0] - r[0].mean(0)).cpu(), rec={k: [] for k in SH_VALS + ("f_grasp", "task_success",
                                                                                     "f_shape", "f_world",
                                                                                     "last_shape")})
        for k in SH_INF:
            SH[k].fill_(float("inf"))
        SH["thr"] = float(kw["success_threshold"])
    com_dist, lifted = _deformable_com_goal_metrics(env, kw["minimal_height"], kw["command_name"],
                                               kw.get("robot_cfg") or SceneEntityCfg("robot"), asset_cfg)
    ok = torch.isfinite(x).all(dim=2).all(dim=1)
    x = torch.where(ok[:, None, None], x, r)
    fit, dev, rot = il3_upright.kabsch_fit(x, r)
    nan = torch.tensor(float("nan"), device=x.device)
    rmse = torch.where(ok, dev.square().mean(1).sqrt(), nan)
    mx = torch.where(ok, dev.max(1).values, nan)
    cd = torch.where(ok, com_dist, nan)
    goal = (cd.square() + rmse.square()).sqrt()
    SH["min_goal"] = torch.fmin(SH["min_goal"], goal)
    # 2026-11-04 (orientation): tilt as in il3_upright.py; the smallest tilt over the steps that meet the task's own
    # success condition, so success with "tilt < t" added is min_tilt_at_goal < t for any t
    tilt = torch.where(ok, torch.rad2deg(torch.arccos(rot[:, 2, 2].clamp(-1.0, 1.0))), nan)
    at_goal = ok & lifted & (com_dist < kw["success_threshold"])
    SH["min_tilt_at_goal"] = torch.where(at_goal, torch.fmin(SH["min_tilt_at_goal"], tilt), SH["min_tilt_at_goal"])
    SH["last_com"], SH["last_rmse"], SH["last_max"], SH["last_tilt"] = cd, rmse, mx, tilt
    SH["last_shape"] = fit
    new = term._succeeded & ~SH["snap"] & ok
    if new.any():
        ee = _t(env.scene["ee_frame"].data.target_pos_w)[:, 0, :]
        near = torch.linalg.norm(x - ee.unsqueeze(1), dim=2).argmin(dim=1)
        SH["f_step"] = torch.where(new, env.episode_length_buf.float(), SH["f_step"])
        SH["f_com"] = torch.where(new, cd, SH["f_com"])
        SH["f_rmse"] = torch.where(new, rmse, SH["f_rmse"])
        SH["f_max"] = torch.where(new, mx, SH["f_max"])
        SH["f_tilt"] = torch.where(new, tilt, SH["f_tilt"])
        SH["f_grasp"] = torch.where(new, near, SH["f_grasp"])
        SH["f_shape"][new] = fit[new]
        SH["f_world"][new] = (x - x.mean(1, keepdim=True))[new]  # centered, world axes (z up)
        SH["snap"] |= new


def shape_record(env, ids):
    if "snap" not in SH:
        return
    rec = SH["rec"]
    for k in SH_VALS + ("f_grasp",):
        rec[k].append(SH[k][ids].cpu())
    rec["task_success"].append(success_term(env)._succeeded[ids].cpu())
    rec["f_shape"].append(SH["f_shape"][ids].half().cpu())
    rec["f_world"].append(SH["f_world"][ids].half().cpu())
    rec["last_shape"].append(SH["last_shape"][ids].half().cpu())
    SH["snap"][ids] = False
    for k in SH_VALS:
        SH[k][ids] = float("inf") if k in SH_INF else float("nan")
    SH["f_grasp"][ids] = -1
    SH["f_shape"][ids] = float("nan")
    SH["f_world"][ids] = float("nan")


def shape_finish():
    """Write the .npz and return a short summary (lengths in cm)."""
    import numpy as np

    if "rec" not in SH or not SH["rec"]["task_success"]:
        return dict(error=SH.get("error"), note="no episode recorded")
    arr = {k: torch.cat(v).numpy() for k, v in SH["rec"].items()}
    arr["rest"] = SH["rest0"].numpy()
    np.savez_compressed(args.shape, **arr)
    ts = arr["task_success"].astype(bool)
    q = lambda v, p: float(np.nanpercentile(v, p) * 100) if np.isfinite(v).any() else None  # noqa: E731
    return dict(
        file=args.shape, episodes=int(ts.size), nodes=int(arr["rest"].shape[0]), task_success_rate=float(ts.mean()),
        goal_rmse_lt_5cm_rate=float((arr["min_goal"] < 0.05).mean()),
        success_with_tilt_lt_10_15_20_30_deg=[float((arr["min_tilt_at_goal"] < t).mean()) for t in (10, 15, 20, 30)],
        # 2026-11-04 16:10: the task's own condition met at some step (same as task_success_rate unless
        # IL3_UPRIGHT_DEG patched the success term), and at the last step of the episode: COM within the threshold
        # and tilt < t
        com_goal_reached_rate=float(np.isfinite(arr["min_tilt_at_goal"]).mean()),
        end_at_goal_with_tilt_lt_10_15_20_30_deg=[float(((arr["last_com"] < SH["thr"]) & (arr["last_tilt"] < t)).mean())
                                                   for t in (10, 15, 20, 30)],
        first_success_shape_rmse_cm_p10_p50_p90=[q(arr["f_rmse"][ts], p) for p in (10, 50, 90)],
        first_success_max_dev_cm_p50_p90=[q(arr["f_max"][ts], p) for p in (50, 90)],
        rest_extent_cm=(np.ptp(arr["rest"], axis=0) * 100).round(2).tolist(), error=SH.get("error"))


# 2026-11-06 --cable_grasp: per-env first success step and nearest segment (GPU), per-episode records (CPU)
CG = {}


def cable_grasp_step(env):
    succ = success_term(env)._succeeded
    if not CG:
        E = env.num_envs
        CG.update(snap=torch.zeros(E, dtype=torch.bool, device=succ.device),
                  step=torch.full((E,), -1, dtype=torch.long, device=succ.device),
                  seg=torch.full((E,), -1, dtype=torch.long, device=succ.device), rec_step=[], rec_seg=[])
    new = succ & ~CG["snap"]
    if new.any():
        seg = _t(env.scene["cable"].data.segment_pose_w)[..., :3]
        ee = _t(env.scene["ee_frame"].data.target_pos_w)[:, 0, :]
        near = torch.linalg.norm(seg - ee.unsqueeze(1), dim=2).argmin(dim=1)
        CG["step"] = torch.where(new, env.episode_length_buf.long(), CG["step"])
        CG["seg"] = torch.where(new, near, CG["seg"])
        CG["snap"] |= new


def cable_grasp_record(ids):
    if not CG:
        return
    CG["rec_step"].append(CG["step"][ids].cpu())
    CG["rec_seg"].append(CG["seg"][ids].cpu())
    CG["snap"][ids] = False
    CG["step"][ids] = -1
    CG["seg"][ids] = -1


def cable_grasp_finish():
    if not CG.get("rec_seg"):
        return dict(note="no episode recorded")
    st, sg = torch.cat(CG["rec_step"]), torch.cat(CG["rec_seg"])
    ok = sg >= 0
    q = st[ok].float().quantile(torch.tensor([0.1, 0.5, 0.9])).tolist() if ok.any() else None
    return dict(episodes=int(sg.numel()), success_rate=float(ok.float().mean()),
                first_success_step_p10_p50_p90=q,
                nearest_segment_at_first_success=torch.bincount(sg[ok], minlength=12).tolist())


def record(env, env_ids):
    ids = env_ids if isinstance(env_ids, torch.Tensor) else torch.arange(env.num_envs, device=env.device)[env_ids]
    if ids.numel() == 0:
        return
    if args.cable_grasp:
        cable_grasp_record(ids)
    tm = env.termination_manager
    dones = tm._term_dones[ids]
    for i, name in enumerate(tm._term_names):
        S["term"][name] += int(dones[:, i].sum())
    S["episodes"] += ids.numel()
    S["ep_len_sum"] += int(env.episode_length_buf[ids].sum())
    S["success"] += int(success_term(env)._succeeded[ids].sum())
    if args.shape:
        try:
            shape_record(env, ids)
        except Exception as e:  # noqa: BLE001
            SH["error"] = "record: " + repr(e)[:300]
    S["robot_nan"] += int(torch.isnan(_t(env.scene["robot"].data.joint_pos)[ids]).any(dim=1).sum())
    try:
        x = _t(env.scene["deformable"].data.nodal_pos_w)[ids]
        S["cloth_nan"] += int(torch.isnan(x.reshape(x.shape[0], -1)).any(dim=1).sum())
    except Exception as e:  # noqa: BLE001
        S["cloth_nan_error"] = repr(e)[:200]
    # 2026-11-01: for episodes ended by joint_vel_out_of_limit (|joint_vel| > the simulator's joint_vel_limits), which
    # joint was furthest over its limit and at which policy step of the episode (bins of 25).
    try:
        hit = ids[dones[:, tm._term_names.index("joint_vel_out_of_limit")]]
        if hit.numel():
            rob = env.scene["robot"]
            ratio = _t(rob.data.joint_vel)[hit].abs() / _t(rob.data.joint_vel_limits)[hit]
            for j in ratio.argmax(dim=1).tolist():
                S["jv_joint"][rob.joint_names[j]] += 1
            for n in env.episode_length_buf[hit].tolist():
                S["jv_step"][int(n) // 25 * 25] += 1
    except Exception as e:  # noqa: BLE001
        S["jv_error"] = repr(e)[:200]


def finish(env):
    n = max(S["episodes"], 1)
    log = {k: float(v) for k, v in env.extras.get("log", {}).items() if "urriculum" in k}
    ts = sorted(S["step_s"][10:]) or [0.0]
    out = dict(
        argv=rest, fast_contacts=FAST, num_envs=env.num_envs, steps=S["steps"], episodes=S["episodes"],
        success=S["success"], success_rate=S["success"] / n, robot_nan=S["robot_nan"], cloth_nan=S["cloth_nan"],
        mean_episode_length=S["ep_len_sum"] / n, terminations=dict(S["term"]),
        termination_share={k: v / n for k, v in S["term"].items()}, curriculum_log=log,
        step_s_median=ts[len(ts) // 2], gravity=str(getattr(env.cfg.sim, "gravity", None)),
        curriculum_terms=list(getattr(env.curriculum_manager, "active_terms", [])),
        cloth_nan_error=S.get("cloth_nan_error"), zero_action=args.zero_action,
        arm_gravcomp=os.environ.get("IL3_ARM_GRAVCOMP"),
    )
    out["trace"], out["trace_error"], out["trace_cloth_error"] = S["trace"], S.get("trace_error"), S.get("trace_cloth_error")
    out["trace_arm_error"] = S.get("trace_arm_error")
    out["step_s_all"] = S["step_s"]  # 11/16: wall time of every env.step, for per-phase timing (gap study)
    drive = {}
    for k in ("joint_stiffness", "joint_damping", "joint_armature", "joint_friction_coeff", "joint_effort_limits",
              "default_joint_pos"):
        try:
            drive[k] = _t(getattr(env.scene["robot"].data, k))[0].tolist()
        except Exception as e:  # noqa: BLE001
            drive[k] = repr(e)[:120]
    out["robot_env0"] = drive
    try:
        rob = env.scene["robot"]
        out.update(joint_names=list(rob.joint_names), joint_vel_limits_env0=_t(rob.data.joint_vel_limits)[0].tolist(),
                   joint_vel_end_joint=dict(S["jv_joint"]), joint_vel_end_step=dict(sorted(S["jv_step"].items())),
                   jv_error=S.get("jv_error"))
    except Exception as e:  # noqa: BLE001
        out["jv_error"] = repr(e)[:200]
    if args.shape:
        try:
            out["shape"] = shape_finish()
        except Exception as e:  # noqa: BLE001
            out["shape"] = dict(error="finish: " + repr(e)[:300], step_error=SH.get("error"))
        print("IL3_SHAPE", json.dumps(out["shape"]), flush=True)
    if args.cable_grasp:
        try:
            out["grasp"] = cable_grasp_finish()
        except Exception as e:  # noqa: BLE001
            out["grasp"] = dict(error=repr(e)[:300])
        print("IL3_GRASP", json.dumps(out["grasp"]), flush=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("IL3_EVAL", json.dumps({k: out[k] for k in ("episodes", "success_rate", "robot_nan", "cloth_nan",
                                                      "mean_episode_length", "step_s_median")}), flush=True)
    os._exit(0)


def patch_env_class():
    # Imported only when the environment is made, after the app is up: importing Isaac Lab's env modules (and so
    # pxr) before Kit starts breaks Kit's USD libraries under PhysX (undefined symbols in libusd_tf.so).
    from isaaclab.envs import manager_based_rl_env as rl_mod

    cls = rl_mod.ManagerBasedRLEnv
    orig_reset_idx, orig_step = cls._reset_idx, cls.step

    def _reset_idx(self, env_ids):
        if self.common_step_counter > 0:  # not the reset when the environment is created
            record(self, env_ids)
        return orig_reset_idx(self, env_ids)

    def step(self, action):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.time()
        if args.zero_action:
            action = torch.zeros_like(action)
        r = orig_step(self, action)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        S["step_s"].append(time.time() - t)
        if args.cable_grasp:
            cable_grasp_step(self)
        if S["steps"] < args.trace_steps:
            try:
                rob = self.scene["robot"]
                ratio = _t(rob.data.joint_vel).abs() / _t(rob.data.joint_vel_limits)
                S["trace"].append(dict(step=S["steps"], jv_ratio_mean=ratio.mean(0).tolist(),
                                       jv_ratio_p90=ratio.quantile(0.9, dim=0).tolist(),
                                       action_abs_mean=_t(action).abs().mean(0).tolist()))
            except Exception as e:  # noqa: BLE001
                S["trace_error"] = repr(e)[:200]
            # 2026-11-01 (H1): the cloth in the same step, to compare one policy across simulators. Heights are in the
            # env frame [m]; the task's lifting reward uses the cloth COM above 0.11 m, its reaching reward the
            # distance from the end effector to the nearest cloth node. 10th/50th/90th percentiles over envs.
            try:
                org = self.scene.env_origins
                nodes = _t(self.scene["deformable"].data.nodal_pos_w)
                nz = nodes[..., 2] - org[:, 2:3]
                com_z = _t(self.scene["deformable"].data.root_pos_w)[:, 2] - org[:, 2]
                ee = _t(self.scene["ee_frame"].data.target_pos_w)[..., 0, :]
                dist = torch.linalg.norm(nodes - ee.unsqueeze(1), dim=2).min(dim=1).values
                q = torch.tensor([0.1, 0.5, 0.9], device=com_z.device)
                S["trace"][-1].update(
                    cloth_com_z_q=com_z.nanquantile(q).tolist(),
                    cloth_span_z_q=(nz.max(1).values - nz.min(1).values).nanquantile(q).tolist(),
                    ee_cloth_dist_q=dist.nanquantile(q).tolist(),
                    ee_z_q=(ee[:, 2] - org[:, 2]).nanquantile(q).tolist(),
                    finger_pos_mean=_t(self.scene["robot"].data.joint_pos)[:, 7:].mean(0).tolist(),
                    lifted_frac=float((com_z > 0.11).float().mean()))
            except Exception as e:  # noqa: BLE001
                S["trace_cloth_error"] = repr(e)[:200]
            # 2026-11-02: arm joint positions minus the task's default pose [rad], mean over envs (gravity sag)
            try:
                rob = self.scene["robot"]
                dq = (_t(rob.data.joint_pos) - _t(rob.data.default_joint_pos))[:, :7]
                S["trace"][-1].update(arm_q_dev_mean=dq.mean(0).tolist())
            except Exception as e:  # noqa: BLE001
                S["trace_arm_error"] = repr(e)[:200]
        S["steps"] += 1
        if S["steps"] >= args.steps:
            finish(self)
        return r

    cls._reset_idx, cls.step = _reset_idx, step

    if args.shape:
        from isaaclab_tasks.core.lift.mdp.rewards import DeformableComGoalDistance

        orig_call = DeformableComGoalDistance.__call__

        # The managers check a term's parameters against inspect.signature(cls.__call__), which follows __wrapped__.
        @functools.wraps(orig_call)
        def call(self, env, *a, **kw):
            out = orig_call(self, env, *a, **kw)
            try:
                shape_step(env, self, kw)
            except Exception as e:  # noqa: BLE001
                SH["error"] = "step: " + repr(e)[:300]
            return out

        DeformableComGoalDistance.__call__ = call
    print("IL3_EVAL patched ManagerBasedRLEnv", FAST, flush=True)


orig_make = gym.make


def make(*a, **kw):
    if il3_upright.DEG is not None or il3_upright.SHAPE is not None:
        il3_upright.patch()  # before patch_env_class, so the --shape hook sees the upright success flag
    patch_env_class()
    gym.make = orig_make
    return orig_make(*a, **kw)


gym.make = make

sys.argv = ["isaaclab"] + rest
from isaaclab.__main__ import main  # noqa: E402

sys.exit(main())
