"""Pre-training checks for AC-Lift-Cloth-KukaAllegro-Train (2026-12-11). No learning.

--mode script : preset ik (pass presets=ik); scripted grasp of the cloth's top edge, then carry it to the goal.
--mode random : default joint preset; Gaussian actions N(0, 1) (what a fresh PPO policy with init_std 1 does).
--mode zero   : default joint preset; zero actions (relative targets: hold still).
Per run: per-term reward sums per finished episode (weight x term x dt, as the reward manager adds them), episode
success (the task's own Metrics/success_rate flag), termination counts, NaN / Inf in observations and rewards,
fraction of steps with thumb+finger "contact", cloth COM height above its start. Writes --out JSON.

    python act_sanity.py --mode script --num_envs 32 --steps 300 --out X.json presets=ik env.curriculum.gravity=null

Add ``env.curriculum.gravity=null``: without it the gravity curriculum restarts at -0.0001 in every new process, so the
cloth is almost weightless for the first episodes (2026-12-16 gravity audit).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_rl.entrypoints.common import apply_env_overrides
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import act_env_cfg  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="AC-Lift-Cloth-KukaAllegro-Train")
parser.add_argument("--mode", choices=["script", "random", "zero"], required=True)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", required=True)
parser.add_argument("--disable_fabric", action="store_true", default=False)
add_launcher_args(parser)
parser.set_defaults(device=None, visualizer=[])
args, hydra_args = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_args


def T(x):
    return x.torch if hasattr(x, "torch") else x


class Script:
    """Palm pose by IK. Hand turned so palm->middle-tip points down and the thumb lies across the sheet (as ac_bench.py).
    Steps of each episode: 0-39 above the cloth (AC_ABOVE), 40-69 down until the middle-tip/thumb-tip midpoint is AC_DEPTH
    below the cloth top, 70-89 close fingers, 90-119 lift and carry: the grasp point moves so that the cloth COM (offset
    measured at step 90) goes to the goal, held to the end."""

    def __init__(self, u):
        from isaaclab.utils import math as mu

        self.u, self.robot = u, u.scene["robot"]
        self.arm = u.action_manager.get_term("arm_action")
        hand = u.action_manager.get_term("hand_action")
        self.dim = u.action_manager.total_action_dim
        self.depth = float(os.environ.get("AC_DEPTH", "0.04"))
        self.above = float(os.environ.get("AC_ABOVE", "0.12"))
        pos, quat = self.arm._compute_frame_pose()
        dj = T(self.robot.data.default_joint_pos)[:, hand._joint_ids].clone()
        close = dj.clone()
        for c, nm in enumerate(hand._joint_names):
            if re.match(r"(index|middle|ring)_joint_[123]", nm):
                close[:, c] += float(os.environ.get("AC_CLOSE_F", "0.6"))
            if re.match(r"thumb_joint_[23]", nm):
                close[:, c] += float(os.environ.get("AC_CLOSE_T", "0.5"))
        self.open, self.close = dj, close
        bp = T(self.robot.data.body_pos_w)
        bn = list(self.robot.body_names)
        palm, mid, th = (bp[:, bn.index(k)] for k in ("palm_link", "middle_biotac_tip", "thumb_biotac_tip"))
        f = torch.nn.functional.normalize(mid - palm, dim=-1)
        t_ = th - palm
        t_ = torch.nn.functional.normalize(t_ - (t_ * f).sum(-1, keepdim=True) * f, dim=-1)
        B0 = torch.stack([f, t_, torch.cross(f, t_, dim=-1)], dim=-1)
        sgn = torch.where(t_[:, 1:2] >= 0, 1.0, -1.0)
        fz = torch.tensor([0.0, 0.0, -1.0], device=u.device).expand_as(f)
        ty = torch.cat([torch.zeros_like(sgn), sgn, torch.zeros_like(sgn)], -1)
        B1 = torch.stack([fz, ty, torch.cross(fz, ty, dim=-1)], dim=-1)
        Rd = B1 @ B0.transpose(1, 2)
        self.quat0 = mu.quat_from_matrix(Rd @ mu.matrix_from_quat(quat))
        self.off = (Rd @ (0.5 * (mid + th) - palm).unsqueeze(-1)).squeeze(-1)
        self.c_ref = self.top_ref = self.com_off = None

    def act(self):
        u = self.u
        t = u.episode_length_buf.float()
        nodes = T(u.scene["deformable"].data.nodal_pos_w)
        root = T(self.robot.data.root_pos_w)
        c = nodes.mean(1) - root
        top = nodes[..., 2].max(1).values - root[:, 2]
        if self.c_ref is None:
            self.c_ref, self.top_ref, self.com_off = c.clone(), top.clone(), torch.zeros_like(c)
        early = t < 2
        self.c_ref = torch.where(early[:, None], c, self.c_ref)
        self.top_ref = torch.where(early, top, self.top_ref)
        grip = self.c_ref.clone()
        grip[:, 2] = self.top_ref - self.depth
        at90 = (t >= 89) & (t < 90.5)
        self.com_off = torch.where(at90[:, None], grip - c, self.com_off)
        goal = u.command_manager.get_command("deformable_pose")[:, :3]
        f_desc = ((t - 40) / 30).clamp(0, 1)
        f_lift = ((t - 90) / 30).clamp(0, 1)
        g_tgt = grip * (1 - f_lift[:, None]) + (goal + self.com_off) * f_lift[:, None]
        tgt = g_tgt - self.off
        tgt[:, 2] += self.above * (1 - f_desc)
        a = torch.zeros(u.num_envs, self.dim, device=u.device)
        a[:, :3] = tgt
        a[:, 3:7] = self.quat0
        g = ((t - 70) / 20).clamp(0, 1)
        a[:, 7:] = self.open + (self.close - self.open) * g[:, None]
        return a


def main():
    torch.manual_seed(args.seed)
    env_cfg, _ = resolve_task_config(args.task, "")
    apply_env_overrides(args, env_cfg)
    args.device = env_cfg.sim.device
    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        env = gym.make(args.task, cfg=env_cfg)
        cleanup.callback(env.close)
        obs, _ = env.reset()
        u = env.unwrapped
        rm, tm = u.reward_manager, u.termination_manager
        names = list(rm.active_terms)
        n = u.num_envs
        robot = u.scene["robot"]
        info = dict(body_names=list(robot.body_names), joint_names=list(robot.joint_names),
                    root_pos=T(robot.data.root_pos_w)[0].tolist(), root_quat=T(robot.data.root_quat_w)[0].tolist(),
                    env_origin=u.scene.env_origins[0].tolist(), action_dim=int(u.action_manager.total_action_dim),
                    obs_shapes={k: list(v.shape) for k, v in obs.items()}, reward_terms=names,
                    termination_terms=list(tm.active_terms),
                    soft_joint_pos_limits=[[round(float(a), 3) for a in r] for r in T(robot.data.soft_joint_pos_limits)[0]],
                    joint_pos0=[round(float(a), 3) for a in T(robot.data.joint_pos)[0]])
        nodes = T(u.scene["deformable"].data.nodal_pos_w)
        info["cloth_com0_minus_origin"] = (nodes.mean(1) - u.scene.env_origins)[0].tolist()
        info["cloth_top0_z"] = float(nodes[0, :, 2].max())
        hb = act_env_cfg.HAND_BODIES
        ids = [info["body_names"].index(b) for b in ("palm_link", "thumb_biotac_tip", "middle_biotac_tip")]
        info["palm_thumb_middle_pos0_minus_origin"] = [(T(robot.data.body_pos_w)[0, i] - u.scene.env_origins[0]).tolist() for i in ids]
        print("ACT_INFO " + json.dumps(info), flush=True)
        sc = Script(u) if args.mode == "script" else None
        ep_sum = torch.zeros(n, len(names), device=u.device)
        finished = defaultdict(list)
        succ, term_cnt = [], Counter()
        bad = Counter()
        contact_steps, rise_max = 0.0, torch.zeros(n, device=u.device)
        com_start = T(u.scene["deformable"].data.root_pos_w)[:, 2].clone()
        dt = u.step_dt
        for k in range(args.steps):
            with torch.inference_mode():
                if sc is not None:
                    a = sc.act()
                elif args.mode == "random":
                    a = torch.randn(n, u.action_manager.total_action_dim, device=u.device)
                else:
                    a = torch.zeros(n, u.action_manager.total_action_dim, device=u.device)
                obs, rew, term, trunc, extras = env.step(a)
                step_r = getattr(rm, "_step_reward", None)
                ep_sum += T(step_r) * dt
                for g, v in obs.items():
                    if not torch.isfinite(v).all():
                        bad[f"obs_{g}"] += 1
                if not torch.isfinite(rew).all():
                    bad["reward"] += 1
                if not torch.isfinite(T(step_r)).all():
                    bad["term_reward"] += 1
                gp = rm.get_term_cfg("good_finger_contact").params
                contact_steps += float(act_env_cfg.finger_contact(u, gp["threshold"], gp["thumb_cfg"], gp["finger_cfg"]).mean())
                jv = T(robot.data.joint_vel).abs().max(0).values
                jv_max = jv if k == 0 else torch.maximum(jv_max, jv)
                com = T(u.scene["deformable"].data.root_pos_w)[:, 2]
                rise_max = torch.maximum(rise_max, com - com_start)
                done = (term | trunc).nonzero().flatten()
                if done.numel():
                    for j, nm in enumerate(names):
                        finished[nm] += ep_sum[done, j].tolist()
                    ep_sum[done] = 0
                    log = extras.get("log", {})
                    if "Metrics/success_rate" in log:
                        succ.append((float(log["Metrics/success_rate"]), int(done.numel())))
                    for tn in tm.active_terms:
                        term_cnt[tn] += int(T(tm.get_term(tn))[done].sum())
                    com_start[done] = com[done]
        n_ep = sum(w for _, w in succ)
        out = dict(mode=args.mode, num_envs=n, steps=args.steps, info=info,
                   episodes=len(finished[names[0]]) if names else 0,
                   reward_per_episode_mean={nm: (sum(v) / len(v) if v else None) for nm, v in finished.items()},
                   total_per_episode_mean=(sum(sum(v) for v in finished.values()) / max(1, len(finished[names[0]]))),
                   success_rate=(sum(s * w for s, w in succ) / n_ep) if n_ep else None,
                   terminations=dict(term_cnt), nonfinite_steps=dict(bad),
                   contact_fraction_of_env_steps=contact_steps / args.steps,
                   joint_vel_max=[round(float(x), 3) for x in jv_max],
                   joint_vel_limits=[round(float(x), 3) for x in T(robot.data.joint_vel_limits)[0]],
                   soft_joint_vel_limits=[round(float(x), 3) for x in T(robot.data.soft_joint_vel_limits)[0]],
                   cloth_com_rise_max_mean_m=float(rise_max.mean()), cloth_com_rise_max_p90_m=float(rise_max.quantile(0.9)))
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
        print("ACT_SANITY " + json.dumps({k: v for k, v in out.items() if k != "info"}), flush=True)


if __name__ == "__main__":
    main()
