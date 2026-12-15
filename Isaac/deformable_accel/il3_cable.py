"""Cable task: reaching reward toward one chosen segment (2026-11-06): grasp a different point of the cable
and bring a different part of it to the goal pose.

Isaac-Lift-Cable-Franka rewards the end effector for being near the nearest cable segment (``cable_ee_distance``), so the
policy picks where to grasp; il3_eval.py --cable_grasp found Isaac Lab's pretrained policy grasping segment 0 (an end)
and ours (8,192 envs) segments 6 and 4. With ``IL3_CABLE_GRASP_SEG=<k>`` the reaching reward uses the distance to
segment k instead (same tanh kernel and std); nothing else changes. Which segment goes to the goal is set by hydra
overrides (``env.commands.cable_pose.segment_index``, ``env.rewards.cable_goal_tracking.params.segment_index``,
``env.rewards.success_bonus.params.segment_index``). Imported by il3_listidx.py when the variable is set; Isaac Lab's
files are not edited.
"""

import os

SEG = int(os.environ["IL3_CABLE_GRASP_SEG"]) if os.environ.get("IL3_CABLE_GRASP_SEG") else None


def patch(cfg):
    import torch
    from isaaclab.managers import SceneEntityCfg

    def reach_segment(env, std, asset_cfg=SceneEntityCfg("cable"), ee_frame_cfg=SceneEntityCfg("ee_frame")):
        seg = env.scene[asset_cfg.name].data.segment_pose_w.torch[:, SEG, :3]
        ee = env.scene[ee_frame_cfg.name].data.target_pos_w.torch[..., 0, :]
        return 1.0 - torch.tanh(torch.linalg.norm(seg - ee, dim=1) / std)

    cfg.rewards.reaching_cable.func = reach_segment
    print(f"IL3_CABLE reaching reward toward segment {SEG}", flush=True)


if SEG is not None:
    import gymnasium as gym

    _orig_make = gym.make

    def make(*a, **kw):
        gym.make = _orig_make
        patch(kw["cfg"])
        return _orig_make(*a, **kw)

    gym.make = make
