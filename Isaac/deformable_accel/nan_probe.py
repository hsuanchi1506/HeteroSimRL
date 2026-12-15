"""Run ``isaaclab train`` unchanged, but when rsl_rl's NaN check fires, first write what was NaN (2026-10-27).

The Newton cloth training stopped on NaN rewards three times (iterations 115 / 223 / 169). This wrapper patches
``rsl_rl.runners.on_policy_runner.check_nan`` (same check, same error) and, on the first NaN, writes a JSON with:
the envs with NaN reward, which reward terms are NaN, which observation groups are NaN, whether the robot state
(MJWarp) and the cloth state (VBD) of those envs are NaN, their joint velocities and cloth node speeds, and the
action of that step. The training itself is not changed.

    python nan_probe.py --probe_out ~/runs/isaaclab3/nan/x.json train --rl_library rsl_rl --task Isaac-Lift-Cloth-Franka ...
"""

import json
import os
import sys
import time

import torch

import rsl_rl.runners.on_policy_runner as opr

STATE = {}


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def _safe(rec, key, fn):
    try:
        rec[key] = fn()
    except Exception as exc:  # noqa: BLE001
        rec[key] = f"? {type(exc).__name__}: {exc}"[:300]


def dump(obs, rewards, dones):
    runner = STATE.get("runner")
    u = runner.env.unwrapped
    bad = torch.isnan(rewards).nonzero().flatten()
    rec = dict(time=time.strftime("%F %T"), iteration=getattr(runner, "current_learning_iteration", None),
               n_envs=int(rewards.numel()), n_bad_reward=int(bad.numel()), bad_envs=bad[:20].tolist())
    _safe(rec, "common_step_counter", lambda: int(u.common_step_counter))
    _safe(rec, "episode_step_of_bad", lambda: u.episode_length_buf[bad[:20]].tolist())
    rm = u.reward_manager
    _safe(rec, "nan_reward_terms", lambda: {n: int(torch.isnan(rm._step_reward[:, i]).sum())
                                            for i, n in enumerate(rm._term_names)})
    _safe(rec, "nan_obs_groups", lambda: {k: int(torch.isnan(v.reshape(v.shape[0], -1)).any(-1).sum())
                                          for k, v in obs.items()})
    _safe(rec, "nan_dones", lambda: int(torch.isnan(dones.float()).sum()))
    robot, cloth = u.scene["robot"].data, u.scene["deformable"].data
    jp, jv = (lambda: _t(robot.joint_pos)), (lambda: _t(robot.joint_vel))
    npos, nvel = (lambda: _t(cloth.nodal_pos_w)), (lambda: _t(cloth.nodal_vel_w))

    def nan_envs(x):
        x = x.reshape(x.shape[0], -1)
        return int(torch.isnan(x).any(-1).sum())

    _safe(rec, "robot_nan_envs", lambda: dict(joint_pos=nan_envs(jp()), joint_vel=nan_envs(jv())))
    _safe(rec, "cloth_nan_envs", lambda: dict(nodal_pos=nan_envs(npos()), nodal_vel=nan_envs(nvel())))
    _safe(rec, "robot_joint_vel_absmax_all_envs_top5",
          lambda: torch.nan_to_num(jv().abs(), nan=-1.0).amax(-1).topk(5).values.tolist())
    _safe(rec, "cloth_speed_max_all_envs_top5",
          lambda: torch.nan_to_num(nvel().norm(dim=-1), nan=-1.0).amax(-1).topk(5).values.tolist())
    per_env = []
    for e in bad[:5].tolist():
        d = dict(env=e)
        _safe(d, "reward_terms", lambda: {n: float(rm._step_reward[e, i]) for i, n in enumerate(rm._term_names)})
        _safe(d, "joint_pos", lambda: [round(float(v), 4) for v in jp()[e]])
        _safe(d, "joint_vel", lambda: [round(float(v), 3) for v in jv()[e]])
        _safe(d, "cloth_nan_nodes", lambda: int(torch.isnan(npos()[e]).any(-1).sum()))
        _safe(d, "cloth_z_min_max", lambda: [float(npos()[e][..., 2].nan_to_num(nan=0).min()),
                                              float(npos()[e][..., 2].nan_to_num(nan=0).max())])
        _safe(d, "cloth_speed_max", lambda: float(nvel()[e].norm(dim=-1).nan_to_num(nan=-1).max()))
        _safe(d, "action", lambda: [round(float(v), 3) for v in STATE["last_actions"][e]])
        per_env.append(d)
    rec["bad_env_details"] = per_env
    with open(STATE["out"], "w") as f:
        json.dump(rec, f, indent=1)
    print("NAN_PROBE " + json.dumps({k: rec[k] for k in ("iteration", "n_bad_reward", "nan_reward_terms",
                                                          "robot_nan_envs", "cloth_nan_envs")}), flush=True)


_check = opr.check_nan


def check_nan(obs, rewards, dones):
    if os.environ.get("NAN_PROBE_TEST"):  # self-test: dump once at the 50th step without a NaN, keep training
        STATE["calls"] = STATE.get("calls", 0) + 1
        if STATE["calls"] == 50:
            rewards = rewards.clone()
            rewards[:3] = float("nan")
            dump(obs, rewards, dones)
            return
    try:
        _check(obs, rewards, dones)
    except ValueError:
        try:
            dump(obs, rewards, dones)
        except Exception as exc:  # noqa: BLE001
            print(f"NAN_PROBE dump failed: {type(exc).__name__}: {exc}", flush=True)
        raise


opr.check_nan = check_nan

# v2 (02:10): the first dump showed the NaN env already reset in that step (episode step 0, clean state), because the
# env computes terminations, then rewards, then resets. So also hook RewardManager.compute: keep the last HIST steps of
# per-env max |joint velocity|, max cloth node speed and gripper height, and on the first NaN reward write the state
# before the reset (<probe_out>_pre.json): what is NaN, which termination terms fired, and that env's history.
import isaaclab.managers.reward_manager as rmm  # noqa: E402

HIST = 16
_compute = rmm.RewardManager.compute


def _record(env):
    robot, cloth = env.scene["robot"].data, env.scene["deformable"].data
    stats = dict(joint_vel_absmax=_t(robot.joint_vel).abs().amax(-1),
                 cloth_speed_max=_t(cloth.nodal_vel_w).norm(dim=-1).amax(-1),
                 ee_z=_t(env.scene["ee_frame"].data.target_pos_w)[:, 0, 2])
    h = STATE.setdefault("hist", {k: torch.zeros(HIST, v.shape[0], device=v.device) for k, v in stats.items()})
    k = STATE.get("hist_k", 0)
    for name, v in stats.items():
        h[name][k % HIST] = v
    STATE["hist_k"] = k + 1


def _dump_pre(env, rm, out):
    bad = torch.isnan(out).nonzero().flatten()
    runner = STATE.get("runner")
    rec = dict(time=time.strftime("%F %T"), iteration=getattr(runner, "current_learning_iteration", None),
               n_bad_reward=int(bad.numel()), bad_envs=bad[:20].tolist())
    _safe(rec, "common_step_counter", lambda: int(env.common_step_counter))
    _safe(rec, "nan_reward_terms", lambda: {n: int(torch.isnan(rm._step_reward[:, i]).sum())
                                            for i, n in enumerate(rm._term_names)})
    robot, cloth = env.scene["robot"].data, env.scene["deformable"].data
    k = STATE.get("hist_k", 0)
    order = [(k - HIST + i) % HIST for i in range(HIST)] if k >= HIST else list(range(k))
    details = []
    for e in bad[:5].tolist():
        d = dict(env=e)
        _safe(d, "episode_step", lambda: int(env.episode_length_buf[e]))
        _safe(d, "terminations", lambda: {n: bool(env.termination_manager.get_term(n)[e])
                                          for n in env.termination_manager.active_terms})
        _safe(d, "robot_nan", lambda: dict(joint_pos=int(torch.isnan(_t(robot.joint_pos)[e]).sum()),
                                           joint_vel=int(torch.isnan(_t(robot.joint_vel)[e]).sum())))
        _safe(d, "joint_pos", lambda: [round(float(v), 4) for v in _t(robot.joint_pos)[e]])
        _safe(d, "joint_vel", lambda: [round(float(v), 3) for v in _t(robot.joint_vel)[e]])
        _safe(d, "cloth_nan_nodes", lambda: int(torch.isnan(_t(cloth.nodal_pos_w)[e]).any(-1).sum()))
        _safe(d, "cloth_n_nodes", lambda: int(_t(cloth.nodal_pos_w)[e].shape[0]))
        _safe(d, "cloth_root_pos", lambda: [float(v) for v in _t(cloth.root_pos_w)[e]])
        _safe(d, "ee_pos", lambda: [float(v) for v in _t(env.scene["ee_frame"].data.target_pos_w)[e, 0]])
        _safe(d, "reward_terms", lambda: {n: float(rm._step_reward[e, i]) for i, n in enumerate(rm._term_names)})
        _safe(d, "history_oldest_first", lambda: {n: [round(float(v), 4) for v in h[order, e]]
                                                  for n, h in STATE["hist"].items()})
        details.append(d)
    rec["bad_env_details"] = details
    with open(STATE["out"].replace(".json", "_pre.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print("NAN_PROBE_PRE " + json.dumps({k: rec[k] for k in ("iteration", "n_bad_reward", "bad_envs")}), flush=True)


def compute(self, dt):
    out = _compute(self, dt)
    try:
        _record(self._env)
    except Exception as exc:  # noqa: BLE001
        if not STATE.get("record_failed"):
            STATE["record_failed"] = True
            print(f"NAN_PROBE history failed: {type(exc).__name__}: {exc}", flush=True)
    if os.environ.get("NAN_PROBE_TEST") and STATE.get("hist_k") == 40 and "pre_done" not in STATE:
        STATE["pre_done"] = True  # self-test of the pre-reset dump: pretend envs 0-2 are NaN at the 40th step
        fake = out.clone()
        fake[:3] = float("nan")
        _dump_pre(self._env, self, fake)
    if "pre_done" not in STATE and torch.isnan(out).any():
        STATE["pre_done"] = True
        try:
            _dump_pre(self._env, self, out)
        except Exception as exc:  # noqa: BLE001
            print(f"NAN_PROBE_PRE dump failed: {type(exc).__name__}: {exc}", flush=True)
    return out


rmm.RewardManager.compute = compute
_init = opr.OnPolicyRunner.__init__


def init(self, env, *args, **kwargs):
    _init(self, env, *args, **kwargs)
    STATE["runner"] = self
    step = self.env.step

    def step_and_remember(actions):
        STATE["last_actions"] = actions
        return step(actions)

    self.env.step = step_and_remember


opr.OnPolicyRunner.__init__ = init

if __name__ == "__main__":
    i = sys.argv.index("--probe_out")
    STATE["out"] = sys.argv[i + 1]
    sys.argv = ["isaaclab"] + sys.argv[1:i] + sys.argv[i + 2:]
    from isaaclab.__main__ import main

    sys.exit(main())
