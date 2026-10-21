"""Pose recording of a DexToolBench rollout of SimToolReal's pretrained policy, for ``render_offline.py``
(2026-10-20, demo videos for meeting TODO5).

Same setup as the repo's ``dextoolbench/eval_isaacsim.py`` (1 env, no noise, deterministic policy, default table,
z offset 0.03, success tolerance 0.01, one episode). Isaac Sim's own renderer does not start on gputw1 (the RTX
viewport crashes on missing system GL libraries), so, as for Factory and Play2Perfect, the visible meshes of the
robot, table, tool and goal marker are read from the USD stage once (``hetero_factory.pose_record.export_meshes``)
and the body poses are written every ``--every`` policy steps; MuJoCo draws them afterwards. ``progress`` is the
goals reached so far, ``max_goals`` the trajectory's goals, the camera target the mean goal position.

    cd ~/simtoolreal && OMNI_KIT_ACCEPT_EULA=YES ~/envs/simtoolreal/bin/python \\
        ~/HeteroSimRL/Isaac/scripts/record_simtoolreal.py --object_category hammer --object_name claw_hammer \\
        --task_name swing_down --out ~/runs/simtoolreal/video/claw_hammer_swing_down
    MUJOCO_GL=egl ~/envs/render/bin/python ~/HeteroSimRL/Isaac/scripts/render_offline.py \\
        ~/runs/simtoolreal/video/claw_hammer_swing_down.npz --ground_z 0 --eye 0.1 -0.6 0.2 --tile 960 720
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from isaaclab.app import AppLauncher

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # Isaac/

CONTROL_HZ = 60.0
TABLE_URDF = "assets/urdf/table_narrow.urdf"  # eval_isaacsim.py --force_table_urdf (its default)
TOOL_RGBA = (0.20, 0.55, 0.95, 1.0)  # blue: the robot arm is orange
GOAL_RGBA = (0.20, 0.80, 0.30, 0.35)

parser = argparse.ArgumentParser()
parser.add_argument("--object_category", required=True)
parser.add_argument("--object_name", required=True)
parser.add_argument("--task_name", required=True)
parser.add_argument("--out", required=True, help="Output path without extension (.npz is added).")
parser.add_argument("--config_path", default="pretrained_policy/config.yaml")
parser.add_argument("--checkpoint_path", default="pretrained_policy/model.pth")
parser.add_argument("--z_offset", type=float, default=0.03)
parser.add_argument("--every", type=int, default=2, help="Record every this many policy steps (60 Hz).")
parser.add_argument("--max_seconds", type=float, default=90.0, help="Stop recording after this much sim time.")
parser.add_argument("--rl_device", default="cuda")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
_app = AppLauncher(args).app


def main() -> None:
    import gymnasium as gym
    import numpy as np
    import omni.usd
    import torch

    import isaaclab.sim as sim_utils
    import isaacsimenvs  # noqa: F401  registers gym envs
    from deployment.rl_player import RlPlayer
    from dextoolbench.objects import NAME_TO_OBJECT
    from hetero_factory.pose_record import ROBOT_RGBA, TABLE_RGBA, export_meshes
    from isaacsimenvs.tasks.simtoolreal.simtoolreal_env_cfg import SimToolRealEnvCfg

    repo = Path.cwd()
    obj = NAME_TO_OBJECT[args.object_name]
    traj_path = repo / "dextoolbench/trajectories" / args.object_category / args.object_name / f"{args.task_name}.json"
    traj = json.loads(traj_path.read_text())
    traj["start_pose"][2] += args.z_offset
    goals = traj["goals"]
    n_goals = len(goals)
    tmp = Path(tempfile.mkdtemp(prefix="dextoolbench_record_"))
    traj_file = tmp / "trajectory_isaac_format.json"
    traj_file.write_text(json.dumps({"pos": [[g[:3] for g in goals]],
                                     "quat_wxyz": [[[g[6], g[3], g[4], g[5]] for g in goals]]}))

    cfg = SimToolRealEnvCfg()  # the overrides below are eval_isaacsim.py's
    cfg.scene.num_envs = 1
    cfg.assets.object_urdf = str(obj.decomposed_urdf_path)
    cfg.assets.object_scale = tuple(obj.scale)
    cfg.assets.table_urdf = TABLE_URDF
    rs = cfg.reset
    rs.reset_position_noise_x = rs.reset_position_noise_y = rs.reset_position_noise_z = 0.0
    rs.reset_dof_pos_random_interval_arm = rs.reset_dof_pos_random_interval_fingers = 0.0
    rs.reset_dof_vel_random_interval = 0.0
    rs.table_reset_z, rs.table_reset_z_range = 0.38, 0.0
    rs.start_arm_higher = True
    sp = traj["start_pose"]
    rs.fixed_start_pose = (sp[0], sp[1], sp[2], sp[6], sp[3], sp[4], sp[5])
    rs.fixed_trajectory_file = str(traj_file)
    dr = cfg.domain_randomization
    dr.use_obs_delay = dr.use_action_delay = dr.use_object_state_delay_noise = False
    dr.object_scale_noise_multiplier_range = (1.0, 1.0)
    dr.joint_velocity_obs_noise_std = 0.0
    dr.force_scale = dr.torque_scale = 0.0
    dr.force_prob_range = dr.torque_prob_range = (0.0001, 0.0001)
    term = cfg.termination
    term.eval_success_tolerance = 0.01
    term.success_steps = 1
    term.max_consecutive_successes = n_goals

    env = gym.make("Isaacsimenvs-SimToolReal-Direct-v0", cfg=cfg)
    inner = env.unwrapped
    inner._replay_target_lab_order = None
    n_act = cfg.action_space
    player = RlPlayer(num_observations=inner.cfg.observation_space, num_actions=n_act,
                      config_path=args.config_path, checkpoint_path=args.checkpoint_path,
                      device=args.rl_device, num_envs=1)

    # --- meshes once (env 0's prims), in each body's frame ---
    stage = omni.usd.get_context().get_stage()
    assets = {"robot": inner.robot, "table": inner.table, "object": inner.object, "goal": inner.goal_viz}
    colours = {"robot": (ROBOT_RGBA, None), "table": (TABLE_RGBA, TABLE_RGBA), "object": (TOOL_RGBA, TOOL_RGBA),
               "goal": (GOAL_RGBA, GOAL_RGBA)}
    label = f"{args.object_name} {args.task_name}"
    meta = dict(num_envs=1, task_names=[label], assets={}, meshes=[], dt=args.every / CONTROL_HZ, scene="simtoolreal",
                tiles=[[[0, label]]], policy=str(Path(args.checkpoint_path).resolve()))
    mesh_arrays = []
    for name, asset in assets.items():
        root = sim_utils.find_matching_prim_paths(asset.cfg.prim_path.replace("env_.*", "env_0"))[0]
        meshes = export_meshes(stage, root, None, set(asset.body_names), *colours[name])
        meta["assets"][name] = dict(task=None, role=name, body_names=list(asset.body_names), rows_env=[0],
                                    source_prim=root)
        for body, v, f, rgba in meshes:
            meta["meshes"].append(dict(asset=name, body=body, rgba=rgba, nv=len(v), nf=len(f)))
            mesh_arrays.append((v, f))
        print(f"[record] {name}: {len(meshes)} meshes from {root}")
    origin = inner.scene.env_origins
    target = np.mean(np.asarray([g[:3] for g in goals], dtype=np.float32), axis=0) - origin[0].cpu().numpy()
    rec = {n: ([], []) for n in assets}
    success, progress, times = [], [], []

    def record(step: int, reached: int):
        for n, a in assets.items():
            rec[n][0].append((a.data.body_pos_w - origin.unsqueeze(1)).cpu().numpy().astype(np.float32))
            rec[n][1].append(a.data.body_quat_w.cpu().numpy().astype(np.float32))  # w, x, y, z
        success.append(np.array([reached >= n_goals]))
        progress.append(np.array([reached], dtype=np.int16))
        times.append(step / CONTROL_HZ)

    player.player.init_rnn()  # rollout loop as eval_isaacsim.py
    obs, _ = env.reset()
    obs, _, _, _, _ = env.step(torch.zeros((1, n_act), device=inner.device))
    step, done, reached = 0, False, 0
    record(step, reached)
    while not done and step < args.max_seconds * CONTROL_HZ:
        action = player.get_normalized_action(obs["policy"].to(args.rl_device), deterministic_actions=True)
        obs, _, terminated, truncated, _ = env.step(action.to(inner.device))
        done = bool(terminated[0].item() or truncated[0].item())
        src = inner._prev_episode_successes if done else inner._successes
        reached = max(reached, int(src[0].item()))
        step += 1
        if done:
            break  # the env has already reset: keep the last recorded frame as the end
        if step % args.every == 0:
            record(step, reached)
    if done:  # show the final count on the last frame
        success[-1], progress[-1] = np.array([reached >= n_goals]), np.array([reached], dtype=np.int16)

    T = len(times)
    arrays = dict(mesh_verts=np.concatenate([v for v, _ in mesh_arrays]),
                  mesh_faces=np.concatenate([f for _, f in mesh_arrays]),
                  cam_target=np.repeat(target[None, None], T, axis=0), success=np.stack(success),
                  time=np.asarray(times), progress=np.stack(progress),
                  max_goals=np.full((T, 1), n_goals, dtype=np.int16))
    for n in assets:
        arrays[f"pos__{n}"] = np.stack(rec[n][0])
        arrays[f"quat__{n}"] = np.stack(rec[n][1])
    meta.update(goals_reached=reached, n_goals=n_goals, episode_seconds=step / CONTROL_HZ, done=done)
    out = Path(args.out).with_suffix(".npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8), **arrays)
    print(f"[record] {label}: {reached}/{n_goals} goals, {step / CONTROL_HZ:.1f}s, done={done}, {T} frames -> {out}")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # Kit teardown hangs (as eval_isaacsim.py)


if __name__ == "__main__":
    main()
