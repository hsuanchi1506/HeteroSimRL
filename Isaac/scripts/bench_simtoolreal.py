"""Per-step time of SimToolReal (github.com/tylerlum/simtoolreal, Isaac Sim backend) with N distinct tool objects
mixed in one batch (meeting 2026-10-14, TODO1: what happens to the cost of mixing when the number of tasks grows).

SimToolReal is Hetero by construction: its procedural pool holds ``num_assets_per_type`` handle-and-head tools per
object size distribution (12 distributions over the 6 tool types, official 100 each = 1,200 objects; the shuffled
pool) and env i gets pool[i % len(pool)]. Here ``--pool_size`` keeps a slice of the pool (e.g. 1, 12, 120, 1,200
objects), with the official env config otherwise (configclass defaults + ``cfg/task/SimToolReal.yaml``,
as ``isaacsimenvs/train.py``; 24,576 envs), and the released pretrained policy drives (deterministic actions,
LSTM state reset for envs that end), because random actions do not grasp and so miss the contact cost
(``paper-notes/results/2026-10-06_bench_policy``). After ``--warmup`` policy steps, ``--steps`` steps are timed one
by one (CUDA synchronised, as in training).

    cd ~/simtoolreal && OMNI_KIT_ACCEPT_EULA=YES ~/envs/simtoolreal/bin/python \\
        ~/HeteroSimRL/Isaac/scripts/bench_simtoolreal.py --headless --types hammer --per_type 1 --out run.json

Writes one JSON: step time statistics, objects in the pool, envs per object, scene build time, GPU memory, and the
mean goals reached at the end (a check that the policy does the task).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="SimToolReal per-step time vs number of distinct objects.")
parser.add_argument("--num_envs", type=int, default=24576, help="Official training count.")
parser.add_argument("--types", nargs="+", default=None, help="handle_head_types (default: all six).")
parser.add_argument("--per_type", type=int, default=100, help="num_assets_per_type (official 100).")
parser.add_argument("--pool_size", type=int, default=None,
                    help="Keep only this many objects of the generated (shuffled) pool, from --pool_offset.")
parser.add_argument("--pool_offset", type=int, default=0)
parser.add_argument("--warmup", type=int, default=300, help="Policy steps before timing (episodes are 600 steps).")
parser.add_argument("--steps", type=int, default=300, help="Timed policy steps.")
parser.add_argument("--config", default="pretrained_policy/config.yaml")
parser.add_argument("--checkpoint", default="pretrained_policy/model.pth")
parser.add_argument("--out", required=True)
parser.add_argument("--rl_device", default="cuda:0")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

import isaacsimenvs  # noqa: E402, F401  (registers the gym envs)
from isaacsimenvs.tasks.simtoolreal.simtoolreal_env_cfg import SimToolRealEnvCfg  # noqa: E402

REPO = Path(isaacsimenvs.__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from deployment.rl_player import RlPlayer  # noqa: E402


def main():
    cfg = SimToolRealEnvCfg()
    with open(REPO / "isaacsimenvs" / "cfg" / "task" / "SimToolReal.yaml") as f:
        cfg.from_dict(yaml.safe_load(f) or {})  # as train.py: configclass defaults <- task YAML
    cfg.scene.num_envs = args.num_envs
    if args.types:
        cfg.assets.handle_head_types = tuple(args.types)
    cfg.assets.num_assets_per_type = args.per_type
    # the pool is num_assets_per_type objects per size distribution (12 distributions over the 6 types)
    import isaacsimenvs.tasks.simtoolreal.utils.scene_utils as su

    gen = su.generate_handle_head_urdfs
    pool = {}

    def generate(**kw):
        paths, scales = gen(**kw)
        pool["generated"] = len(paths)
        if args.pool_size is not None:
            sel = slice(args.pool_offset, args.pool_offset + args.pool_size)
            paths, scales = paths[sel], scales[sel]
        pool["objects"] = [Path(p).stem[:80] for p in paths]
        return paths, scales

    su.generate_handle_head_urdfs = generate  # setup_scene calls it by its module-level name

    t0 = time.perf_counter()
    env = gym.make("Isaacsimenvs-SimToolReal-Direct-v0", cfg=cfg)
    inner = env.unwrapped
    build_s = time.perf_counter() - t0
    n = inner.num_envs
    player = RlPlayer(num_observations=inner.cfg.observation_space, num_actions=inner.cfg.action_space,
                      config_path=str(REPO / args.config), checkpoint_path=str(REPO / args.checkpoint),
                      device=args.rl_device, num_envs=n)
    p = player.player
    p.batch_size = n
    p.init_rnn()

    obs, _ = env.reset()
    times = []
    for i in range(args.warmup + args.steps):
        with torch.inference_mode():
            action = player.get_normalized_action(obs["policy"].to(args.rl_device), deterministic_actions=True)
        torch.cuda.synchronize()
        t = time.perf_counter()
        obs, _r, term, trunc, _ = env.step(action.to(inner.device))
        torch.cuda.synchronize()
        if i >= args.warmup:
            times.append(time.perf_counter() - t)
        done = (term | trunc).nonzero().flatten()
        if done.numel() and p.is_rnn:  # as rl_games' player loop: fresh LSTM state for envs that ended
            with torch.inference_mode():  # the states were written under inference mode by get_action
                for s in p.states:
                    s[:, done.to(s.device), :] = 0.0

    idx = getattr(inner, "_object_asset_index_per_env", None)
    per_obj = torch.bincount(idx.to(torch.long).cpu()).tolist() if idx is not None else None
    succ = getattr(inner, "_successes", None)
    free, total = torch.cuda.mem_get_info()
    ms = [1000 * x for x in times]
    out = dict(num_envs=n, types=list(cfg.assets.handle_head_types), per_type=cfg.assets.num_assets_per_type,
               generated=pool.get("generated"), pool_offset=args.pool_offset, objects_in_pool=len(pool.get("objects", [])),
               objects=pool.get("objects", [])[:12],
               distinct_objects_used=(len([c for c in per_obj if c]) if per_obj else None),
               envs_per_object_min_max=([min(c for c in per_obj if c), max(per_obj)] if per_obj else None),
               scene_build_s=round(build_s, 1), warmup=args.warmup, steps=args.steps,
               step_ms_median=round(st.median(ms), 2), step_ms_mean=round(st.mean(ms), 2),
               step_ms_p10=round(sorted(ms)[len(ms) // 10], 2), step_ms_p90=round(sorted(ms)[9 * len(ms) // 10], 2),
               gpu_used_gib=round((total - free) / 2**30, 1),
               torch_max_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1),
               mean_goals_reached_now=(round(float(succ.float().mean()), 3) if succ is not None else None))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("BENCH_JSON " + json.dumps(out), flush=True)


if __name__ == "__main__":
    rc = 0
    try:
        main()
    except Exception:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        rc = 1
    sys.stdout.flush()
    os._exit(rc)  # Kit teardown can hang
