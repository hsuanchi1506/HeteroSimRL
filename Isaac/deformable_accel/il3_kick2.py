# il3_kick2.py (12/08 16:xx): copy of il3_kick.py for cloth/cable teacher debugging (round 27 runs il3_kick.py, left unchanged).
# Adds IL3_KICK_GZ (grasp height offset) and IL3_KICK_ZMIN (lowest target height, default 0.01; cable hit ee_below_table).
# il3_kick.py (12/08): kickstarting PPO from Isaac Lab's pick-and-lift state machine
# (scripts/environments/state_machine/lift_franka_soft.py, which covers Lift-Soft, Lift-Cloth and Lift-Cable).
#
# Chain module (put it before il3_listidx.py / il3_eval.py). It
#  1. adds an observation group "teacher" = the state machine's action converted into the RL action space
#     (7 relative joint targets / 0.03 from one damped-least-squares IK step toward the state machine's
#     end-effector target, times IL3_KICK_GAIN, the 7-vector scaled down so its largest entry is <= IL3_KICK_AMAX; gripper +1 open / close value mapped to
#     the joint-limits action). Actor and critic do not see this group (obs_groups stay actor/critic: policy).
#  2. adds lam_t * mean((actor mean - teacher action)^2) to the rsl_rl PPO loss; lam_t goes linearly from
#     IL3_KICK_L0 to 0 at PPO update IL3_KICK_END. With IL3_KICK_L0=0 nothing changes in training.
#  3. IL3_KICK_PLAY=1: every env.step uses the teacher action instead of the given one (to measure the
#     teacher itself with il3_eval.py; the checkpoint's actions are ignored).
# State machine: same states and the same 3 cm reach test as the official script, but wait times are short
# (IL3_KICK_WAIT="above,approach,grasp" in seconds, default 0.2,0.3,0.6) because the task episode is 5 s and
# the official waits add up to 6.7 s.
import inspect
import os
import re
import runpy
import sys

L0 = float(os.environ.get("IL3_KICK_L0", "0"))
END = int(os.environ.get("IL3_KICK_END", "200"))
GAIN = float(os.environ.get("IL3_KICK_GAIN", "4"))
PLAY = os.environ.get("IL3_KICK_PLAY") == "1"
AMAX = float(os.environ.get("IL3_KICK_AMAX", "1"))
ZMIN = float(os.environ.get("IL3_KICK_ZMIN", "0.01"))
LIFTCOM = os.environ.get("IL3_KICK_LIFTCOM", "1") == "1"
DEBUG = os.environ.get("IL3_KICK_DEBUG") == "1"
W_ABOVE, W_APP, W_GRASP = (float(x) for x in os.environ.get("IL3_KICK_WAIT", "0.2,0.3,0.6").split(","))
LAST = {"a": None}


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def _make_term_class():
    import torch
    from isaaclab.managers import ManagerTermBase

    class TeacherTerm(ManagerTermBase):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            n, d = env.num_envs, env.device
            self.state = torch.zeros(n, dtype=torch.long, device=d)
            self.wait = torch.zeros(n, device=d)
            self.dt = float(env.step_dt)
            self.is_cable = "cable" in env.scene.keys()
            name = type(env.cfg).__name__.lower()
            gz = -0.01 + (0.08 if "cloth" in name else 0.0)
            gz = float(os.environ.get("IL3_KICK_GZ", gz))
            self.grasp_off = torch.tensor([0.0, 0.0, gz], device=d)
            self.above_off = torch.tensor([0.0, 0.0, 0.1], device=d)
            ik_cfg = type(env.cfg)().actions.ik
            self.ik = ik_cfg.arm_action.class_type(ik_cfg.arm_action, env)
            rob = env.scene["robot"]
            fj = rob.find_joints("panda_finger_joint1")[0][0]
            lim = _t(rob.data.joint_pos_limits)[0, fj]
            lo, hi = float(lim[0]), float(lim[1])
            close = float(ik_cfg.gripper_action.close_command_expr["panda_finger_joint1"])
            self.grip_close = 2.0 * (close - lo) / (hi - lo) - 1.0
            self.quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=d).repeat(n, 1)
            print(f"IL3_KICK teacher term: cable={self.is_cable} grasp_z={gz} grip_close={self.grip_close:.3f} "
                  f"finger_limits=({lo},{hi}) gain={GAIN} amax={AMAX} waits=({W_ABOVE},{W_APP},{W_GRASP}) L0={L0} END={END} "
                  f"play={PLAY}", flush=True)

        def reset(self, env_ids=None):
            if env_ids is None:
                self.state[:] = 0
                self.wait[:] = 0.0
            else:
                self.state[env_ids] = 0
                self.wait[env_ids] = 0.0

        def __call__(self, env):
            sc = env.scene
            org = sc.env_origins
            p = _t(sc["ee_frame"].data.target_pos_w)[..., 0, :] - org
            if self.is_cable:
                idx = env.cfg.commands.cable_pose.segment_index
                obj = _t(sc["cable"].data.segment_pose_w)[:, idx, :3] - org
                cmd = "cable_pose"
            else:
                obj = _t(sc["deformable"].data.root_pos_w) - org + self.grasp_off
                cmd = "deformable_pose"
            goal = env.command_manager.get_command(cmd)[..., :3]
            obj = torch.cat([obj[:, :2], obj[:, 2:].clamp(min=ZMIN)], dim=-1)  # never aim below ZMIN (ee_below_table at 0)
            s = self.state
            # LIFT: aim the end effector so that the object point (COM / grasp segment, without the grasp offset) reaches
            # the goal: ee target = ee + (goal - object point)
            lift = p + (goal - (obj - self.grasp_off)) if LIFTCOM else goal
            tgt = torch.where((s <= 1)[:, None], obj + self.above_off, torch.where((s <= 3)[:, None], obj, lift))
            reached = (p - tgt).norm(dim=-1) < 0.03
            w = self.wait
            a1 = (s <= 1) & reached & (w >= W_ABOVE)
            a2 = (s == 2) & reached & (w >= W_APP)
            a3 = (s == 3) & (w >= W_GRASP)
            close = s >= 3
            new = torch.where(a1, 2, torch.where(a2, 3, torch.where(a3, 4, torch.clamp(s, min=1))))
            self.wait = torch.where(new != s, torch.zeros_like(w), w + self.dt)
            self.state = new
            # one damped-least-squares step of the task's own IK action toward tgt (pose in the robot root frame,
            # as the official script passes env-frame positions)
            ik = self.ik
            ee_pos, ee_quat = ik._compute_frame_pose()
            ik._ik_controller.set_command(torch.cat([tgt, self.quat], dim=-1), ee_pos, ee_quat)
            q = _t(ik._asset.data.joint_pos)[:, ik._joint_ids]
            qd = ik._ik_controller.compute(ee_pos, ee_quat, ik._compute_frame_jacobian(), q)
            arm = (qd - q) * (GAIN / 0.03)
            # scale the whole 7-vector (keeps the IK direction) so that its largest entry is at most AMAX
            arm = arm / (arm.abs().amax(dim=-1, keepdim=True) / AMAX).clamp(min=1.0)
            grip = torch.where(close, torch.full_like(w, self.grip_close), torch.ones_like(w))[:, None]
            out = torch.cat([arm, grip, torch.ones_like(grip)], dim=-1)
            LAST["a"] = out[:, :8]
            self.calls = getattr(self, "calls", 0) + 1
            if DEBUG and self.calls % 25 == 0:
                d = (p - tgt).norm(dim=-1)
                print(f"IL3_KICK_DBG call {self.calls} states {torch.bincount(self.state, minlength=5).tolist()} "
                      f"dist_mean {float(d.mean()):.3f} dist_p10_p50 {d.quantile(0.1).item():.3f},{d.median().item():.3f} "
                      f"arm_abs {float(arm.abs().mean()):.3f} ee0 {p[0].tolist()} tgt0 {tgt[0].tolist()} "
                      f"obj_z_mean {float(obj[:, 2].mean()):.3f} ik_ee0 {ee_pos[0].tolist()} ik_quat0 {ee_quat[0].tolist()} "
                      f"dq0 {(qd - q)[0].tolist()}", flush=True)
            return out

    return TeacherTerm


def _patch_env():
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg

    orig_init = ManagerBasedRLEnv.__init__

    def init(self, cfg, *a, **kw):
        g = ObservationGroupCfg()
        g.concatenate_terms = True
        g.enable_corruption = False
        g.sm = ObservationTermCfg(func=_make_term_class())
        cfg.observations.teacher = g
        print("IL3_KICK added observation group 'teacher'", flush=True)
        return orig_init(self, cfg, *a, **kw)

    ManagerBasedRLEnv.__init__ = init
    if PLAY:
        orig_step = ManagerBasedRLEnv.step

        def step(self, action):
            if LAST["a"] is not None:
                action = LAST["a"].clone()
            return orig_step(self, action)

        ManagerBasedRLEnv.step = step


def _kick_loss(algo, batch, n):
    import torch

    it = getattr(algo, "_kick_it", 0)
    lam = L0 * max(0.0, 1.0 - it / END)
    if lam <= 0.0 or "teacher" not in batch.observations.keys():
        return torch.zeros((), device=algo.device)
    mean = algo.actor.output_distribution_params[0][:n]
    a = batch.observations["teacher"][:n, : mean.shape[-1]]
    l = ((mean - a) ** 2).mean()
    algo._kick_sum = getattr(algo, "_kick_sum", 0.0) + float(l.detach())
    algo._kick_cnt = getattr(algo, "_kick_cnt", 0) + 1
    return lam * l


def _patch_ppo():
    import rsl_rl.algorithms.ppo as M

    src = inspect.getsource(M.PPO.update)
    lines = src.splitlines()
    ind = len(lines[0]) - len(lines[0].lstrip())
    src = "\n".join(l[ind:] for l in lines)
    pat = re.compile(r"^(\s*)loss = surrogate_loss \+ self\.value_loss_coef \* value_loss - self\.entropy_coef \* entropy\.mean\(\)\s*$", re.M)
    m = pat.search(src)
    assert m, "IL3_KICK: PPO loss line not found"
    src = src[: m.end()] + f"\n{m.group(1)}loss = loss + _il3_kick_loss(self, batch, original_batch_size)" + src[m.end():]
    M._il3_kick_loss = _kick_loss
    ns = {}
    exec(compile(src, "<il3_kick PPO.update>", "exec"), M.__dict__, ns)
    new_update = ns["update"]

    def update(self):
        out = new_update(self)
        it = getattr(self, "_kick_it", 0)
        if getattr(self, "_kick_cnt", 0):
            lam = L0 * max(0.0, 1.0 - it / END)
            out["kick_imitation"] = self._kick_sum / self._kick_cnt
            if it % 10 == 0:
                print(f"IL3_KICK update {it} lambda {lam:.4f} imitation_mse {self._kick_sum / self._kick_cnt:.4f}", flush=True)
        self._kick_sum, self._kick_cnt, self._kick_it = 0.0, 0, it + 1
        return out

    M.PPO.update = update
    print(f"IL3_KICK patched rsl_rl PPO.update (L0={L0}, END={END})", flush=True)


import gymnasium as _gym  # noqa: E402

_orig_make = _gym.make


def _make(*a, **kw):
    _patch_env()
    if L0 > 0:
        _patch_ppo()
    _gym.make = _orig_make
    return _orig_make(*a, **kw)


_gym.make = _make

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    rest = sys.argv[1:]
    script = os.path.join(here, rest[0])
    sys.argv = [script] + rest[1:]
    runpy.run_path(script, run_name="__main__")
