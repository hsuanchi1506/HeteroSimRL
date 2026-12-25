"""Step time of an Isaac Lab 3.0 task with random actions (2026-10-26): official tasks (Isaac-Lift-Franka,
Isaac-Lift-Soft-Franka, Isaac-Lift-Cloth-Franka, ...) on the physics backend chosen with Isaac Lab's own preset
selector (``physics=physx`` / ``physics=newton_mjwarp_vbd_proxy`` / ...). Set up exactly as Isaac Lab's
``scripts/environments/random_agent.py`` (isaaclab_rl.entrypoints.simple_agents), then each env.step (one policy
step: decimation physics steps plus managers) is timed with a CUDA sync before and after.

    ~/envs/isaaclab3/bin/python il3_bench.py --task Isaac-Lift-Cloth-Franka --num_envs 256 --steps 200 \\
        --out ~/runs/isaaclab3/cloth_newton_n256 --headless physics=newton_mjwarp_vbd_proxy env.curriculum.gravity=null

Lift tasks (cloth / cable / soft): add ``env.curriculum.gravity=null``. Otherwise the gravity curriculum restarts at
-0.0001 in every new process and the timed steps run at near-zero gravity (2026-12-16 gravity audit). Time only after
the first env reset (warm-up >= 168 steps), because the new gravity is applied only when an env resets.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time

import gymnasium as gym
import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_rl.entrypoints.common import apply_env_overrides
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--steps", type=int, default=200, help="Timed policy steps after --warmup.")
parser.add_argument("--warmup", type=int, default=30)
parser.add_argument("--out", required=True, help="Output path without extension (.json).")
parser.add_argument("--disable_fabric", action="store_true", default=False)
add_launcher_args(parser)
parser.set_defaults(device=None, visualizer=[])
args, hydra_args = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_args


def gpu_mem_mib():
    import os
    import subprocess

    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        pid, mem = [s.strip() for s in line.split(",")]
        if int(pid) == os.getpid():
            return int(mem)
    return None


def main():
    torch.manual_seed(42)
    t0 = time.perf_counter()
    env_cfg, _ = resolve_task_config(args.task, "")
    apply_env_overrides(args, env_cfg)
    args.device = env_cfg.sim.device
    physics = type(env_cfg.sim.physics).__name__
    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        env = gym.make(args.task, cfg=env_cfg)
        cleanup.callback(env.close)
        env.reset()
        u = env.unwrapped
        build_s = time.perf_counter() - t0
        step_ms = []
        for k in range(args.warmup + args.steps):
            act = 2 * torch.rand(env.action_space.shape, device=u.device) - 1
            torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.inference_mode():
                env.step(act)
            torch.cuda.synchronize()
            if k >= args.warmup:
                step_ms.append((time.perf_counter() - t) * 1000)
        summary = dict(task=args.task, hydra_args=hydra_args, physics=physics, num_envs=int(u.num_envs),
                       physics_dt=float(u.physics_dt), decimation=int(u.cfg.decimation), build_s=round(build_s, 1),
                       step_ms_median=float(np.median(step_ms)), step_ms_p90=float(np.percentile(step_ms, 90)),
                       gpu_mem_mib=gpu_mem_mib())
        with open(args.out + ".json", "w") as f:
            json.dump(dict(summary, step_ms=step_ms), f)
        print("IL3_JSON " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
