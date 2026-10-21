"""Do two Factory policies behave the same? (meeting 2026-10-14, TODO3: the 128-env and 4096-env policies.)

Both checkpoints run one full episode from the same start states (union scene, Hetero assignment, same env seed,
deterministic actions). Per step and env it records the fingertip position, where the held part is relative to
its target (held base vs target held base, as in the official success check), the success flag, and the
actions. While policy A drives, policy B also gets A's observations (its own LSTM state follows A's history) and
its action is recorded without being applied, and the other way round: how differently the two would act in the
same situation.

    ./isaaclab.sh -p ../HeteroSimRL/Isaac/scripts/compare_policies.py --headless \\
        --checkpoints logs/rl_games/Factory/rules_hetero_n128_s0/nn logs/rl_games/Factory/rules_hetero_n4096_s0/nn \\
        --labels n128 n4096 --out runs/compare/official_n128_vs_n4096

Writes <out>/summary.json and <out>/traj.npz (per step: fingertip, held offset, success, actions of both).
The episode's last step resets the envs, so end-of-episode values are taken from the last recorded step.
Results of the 2026-10-14 run were re-analysed from traj.npz (paper-notes results/2026-10-14_policy_compare/analyze.py).
"""

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # Isaac/

parser = argparse.ArgumentParser(description="Compare two Factory checkpoints from the same start states.")
parser.add_argument("--checkpoints", nargs=2, required=True, help="Two .pth files or run nn/ directories.")
parser.add_argument("--labels", nargs=2, required=True)
parser.add_argument("--num_envs", type=int, default=384, help="Envs (split evenly over the three tasks).")
parser.add_argument("--seed", type=int, default=1000, help="Env seed (as the evaluation).")
parser.add_argument("--collision_stack_size", type=int, default=None)
parser.add_argument("--out", type=str, required=True, help="Output directory.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import json  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from rl_games.common import env_configurations, vecenv  # noqa: E402
from rl_games.torch_runner import Runner  # noqa: E402

from isaaclab_rl.rl_games import RlGamesGpuEnv, RlGamesVecEnvWrapper  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import hetero_factory  # noqa: E402, F401
from hetero_factory.hetero_factory_env import HeteroFactoryEnv  # noqa: E402
from hetero_factory.train_common import TASK  # noqa: E402

TASKS = ("peg_insert", "gear_mesh", "nut_thread")


def resolve_checkpoint(path: str) -> Path:
    """As in eval_policy.py: a .pth file, or a run's nn/ directory (its last_*_ep_<N>_*.pth with the largest N)."""
    import re

    p = Path(path).expanduser().resolve()
    if p.is_dir():
        cands = [c for c in p.glob("last_*_ep_*.pth") if re.search(r"_ep_(\d+)", c.name)]
        if not cands:
            raise SystemExit(f"no last_*_ep_*.pth in {p}")
        p = max(cands, key=lambda c: int(re.search(r"_ep_(\d+)", c.name).group(1)))
    return p


def make_player(runner, path):
    p = runner.create_player()
    p.restore(str(path))
    p.reset()
    return p


def start(player, obs):
    _ = player.get_batch_size(obs, 1)
    if player.is_rnn:
        player.init_rnn()


def act(player, obs):
    return player.get_action(player.obs_to_torch(obs), is_deterministic=True)


def main():
    env_cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    agent_cfg = load_cfg_from_registry(TASK, "rl_games_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    env_cfg.assignment.mode = "hetero"
    if args_cli.collision_stack_size is not None:
        env_cfg.sim.physx.gpu_collision_stack_size = args_cli.collision_stack_size
    het = HeteroFactoryEnv(env_cfg, render_mode=None)
    pcfg = agent_cfg["params"]
    env = RlGamesVecEnvWrapper(
        het, pcfg["config"]["device"], pcfg["env"].get("clip_observations", math.inf),
        pcfg["env"].get("clip_actions", math.inf), pcfg["env"].get("obs_groups"),
        pcfg["env"].get("concate_obs_groups", True),
    )
    vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: RlGamesGpuEnv(config_name, num_actors, **kw))
    env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kw: env})
    paths = [resolve_checkpoint(c) for c in args_cli.checkpoints]
    pcfg["load_checkpoint"] = True
    pcfg["load_path"] = str(paths[0])
    pcfg["config"]["num_actors"] = het.num_envs
    runner = Runner()
    runner.load(agent_cfg)
    players = [make_player(runner, p) for p in paths]
    steps = int(het.max_episode_length) - 1  # the last step of the episode resets the envs
    task_ids = het.task_ids.cpu().numpy()
    data, summary = {}, dict(checkpoints=[str(p) for p in paths], labels=args_cli.labels, num_envs=het.num_envs,
                             seed=args_cli.seed, steps=steps, task_ids_counts=np.bincount(task_ids).tolist(), runs={})
    for drive in (0, 1):
        other = 1 - drive
        lab = args_cli.labels[drive]
        with torch.inference_mode():
            het.seed(args_cli.seed)
            obs = env.reset()
            if isinstance(obs, dict):
                obs = obs["obs"]
            for p in players:
                start(p, obs)
            het.ep_succeeded[:] = 0  # the reset above does not clear the previous run's success flags
            het.ep_success_times[:] = 0
            ft, off, succ, a_drv, a_oth = [], [], [], [], []
            for _ in range(steps):
                a = act(players[drive], obs)
                b = act(players[other], obs)  # shadow: same observation, not applied
                hb, _ = het._held_base_pose()
                thb, _ = het._target_held_base_pose()
                ft.append(het.fingertip_midpoint_pos.cpu().numpy().astype(np.float32))
                off.append((hb - thb).cpu().numpy().astype(np.float32))
                succ.append(het.ep_succeeded.bool().cpu().numpy())
                a_drv.append(a.cpu().numpy().astype(np.float32))
                a_oth.append(b.cpu().numpy().astype(np.float32))
                obs, _, dones, _ = env.step(a)
                if isinstance(obs, dict):
                    obs = obs["obs"]
            ft, off, succ = np.stack(ft), np.stack(off), np.stack(succ)
            final_succ = succ[-1]  # ever succeeded by the last recorded step
            first = het.ep_success_times.cpu().numpy()
        # the last step resets the envs, so the episode's end is the last recorded step
        final_off = off[-1]
        a_drv, a_oth = np.stack(a_drv), np.stack(a_oth)
        data[f"{lab}_fingertip"], data[f"{lab}_held_offset"], data[f"{lab}_success"] = ft, off, succ
        data[f"{lab}_actions"], data[f"{lab}_shadow_actions"] = a_drv, a_oth
        data[f"{lab}_final_offset"], data[f"{lab}_ever_success"] = final_off, final_succ
        run = {}
        for t, name in enumerate(TASKS):
            ids = task_ids == t
            d = np.linalg.norm(a_drv[:, ids] - a_oth[:, ids], axis=-1)
            cos = (a_drv[:, ids] * a_oth[:, ids]).sum(-1) / (
                np.linalg.norm(a_drv[:, ids], axis=-1) * np.linalg.norm(a_oth[:, ids], axis=-1) + 1e-8)
            ft_ = first[ids]
            run[name] = dict(
                ever_succeeded=float(final_succ[ids].mean()),
                first_success_step_median=float(np.median(ft_[ft_ > 0])) if (ft_ > 0).any() else None,
                final_xy_offset_mm_median=float(np.median(np.linalg.norm(final_off[ids, :2], axis=1)) * 1000),
                final_z_offset_mm_median=float(np.median(final_off[ids, 2]) * 1000),
                shadow_action_l2_mean=float(d.mean()), shadow_action_cos_mean=float(cos.mean()),
                action_l2_norm_mean=float(np.linalg.norm(a_drv[:, ids], axis=-1).mean()),
            )
        summary["runs"][lab] = run
        print(f"[COMPARE] {lab} drives: " + json.dumps(run), flush=True)
    la, lb = args_cli.labels
    start_gap = np.abs(data[f"{la}_fingertip"][0] - data[f"{lb}_fingertip"][0]).max()
    summary["start_fingertip_max_abs_diff_m"] = float(start_gap)
    gap = np.linalg.norm(data[f"{la}_fingertip"] - data[f"{lb}_fingertip"], axis=-1)  # [steps, envs]
    summary["fingertip_gap_mm"] = {name: dict(
        median_over_envs_of_mean_over_time=float(np.median(gap[:, task_ids == t].mean(0)) * 1000),
        median_at_quarter=float(np.median(gap[steps // 4, task_ids == t]) * 1000),
        median_at_end=float(np.median(gap[-1, task_ids == t]) * 1000)) for t, name in enumerate(TASKS)}
    out = Path(args_cli.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "traj.npz", task_ids=task_ids, **data)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("COMPARE_REPORT " + json.dumps({k: v for k, v in summary.items() if k != "runs"}), flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
