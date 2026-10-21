"""Which GPU kernels a Play2Perfect env step runs, and for how long, per task mix (meeting 2026-10-14, TODO2 / 4.5).

Same scene and policy as ``bench_p2p.py`` (union scene, trained Hetero policy, deterministic actions): for each
task mix, set every env's task, reset every env, run ``--warmup`` policy steps so the parts are in contact, then
record ``--steps`` policy steps with PyTorch's profiler (CUPTI sees every CUDA kernel, PhysX's included). Kernels
are grouped as in ``hetero_factory/profiling.py`` (broadphase / narrowphase / solver / articulation / other PhysX
/ torch). The question: when screwing envs make a step slow, is it finding the contacts (narrowphase, e.g. the
SDF queries of the threaded meshes) or solving them (solver)?

    cd ~/play2perfect && ~/envs/p2p/bin/python ~/HeteroSimRL/Isaac/scripts/profile_p2p.py --headless \\
        --checkpoint ~/runs/p2p_train/0_p2p_hetero/light/ep010000.pth --out ~/runs/p2p_profile

``--drop_collision object:THREAD hole:hole_detail`` removes, from the object (held part) or hole (fixture) URDF
of every task, each ``<collision>`` element whose text contains the pattern (its name or its mesh file);
``--cylinders_as_mesh`` turns ``<cylinder>`` collisions into convex prisms (``hetero_p2p/urdf_patch.py``). A
check of which contact pairs make a kernel expensive; physics changes (e.g. the leg has no thread to meet).

Writes <out>/<mix>.json (summary and top kernels) and <out>/summary.md. Profiling slows the steps down; the
step times printed are for comparing mixes, not real step times (``bench_p2p.py`` has those). Contact
reporting stays off, as in training.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

ISAAC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ISAAC))

DEFAULT_CONFIGS = [  # light to heavy (PhysX grows its buffers and never shrinks them)
    "homo_tight:1,0,0,0", "homo_beam2:0,0,1,0", "homo_beam1:0,1,0,0", "screw_1_16:15,0,0,1", "hetero:1,1,1,1",
    "homo_screw:0,0,0,1",
]

parser = argparse.ArgumentParser(description="Kernel profile of Play2Perfect env steps per task mix.")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--out", required=True, help="Output directory.")
parser.add_argument("--num_envs", type=int, default=12288)
parser.add_argument("--warmup", type=int, default=300, help="Policy steps after the reset, before profiling.")
parser.add_argument("--steps", type=int, default=4, help="Profiled policy steps.")
parser.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS, help="name:w0,w1,w2,w3 (relative env counts)")
parser.add_argument("--drop_collision", nargs="*", default=[],
                    help="object:PATTERN or hole:PATTERN; removes <collision> elements whose text contains PATTERN.")
parser.add_argument("--cylinders_as_mesh", action="store_true", help="<cylinder> collisions -> convex prisms.")
parser.add_argument("--prism_sides", type=int, default=24)
parser.add_argument("--rl_device", default="cuda:0")
parser.add_argument("--sim_device", default="cuda:0")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import torch  # noqa: E402
import yaml  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

import isaacsimenvs  # noqa: E402, F401
from isaacsimenvs.utils.rlgames_utils import register_rlgames_env  # noqa: E402
from rl_games.torch_runner import Runner, _load_checkpoint_weights  # noqa: E402

from hetero_factory.profiling import summarize_window  # noqa: E402
from hetero_p2p.p2p_env import HeteroP2PEnv  # noqa: E402
from hetero_p2p.p2p_env_cfg import HeteroP2PEnvCfg  # noqa: E402
from hetero_p2p.urdf_patch import patch_problem_specs  # noqa: E402

REPO = Path(isaacsimenvs.__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from evaluation.eval_isaacsim import _configure_agent  # noqa: E402


def interleaved(weights, n: int, device):
    """As in bench_p2p.py: envs per task proportional to ``weights``, the tasks spread evenly over env ids."""
    w = [float(x) for x in weights]
    counts = [int(round(n * x / sum(w))) for x in w]
    counts[max(range(len(w)), key=lambda i: w[i])] += n - sum(counts)
    keys = sorted(((k + 0.5) / c, t) for t, c in enumerate(counts) for k in range(c))
    return torch.tensor([t for _, t in keys], dtype=torch.long, device=device), counts


def main():
    patch_problem_specs(args.drop_collision, args.cylinders_as_mesh, args.prism_sides)
    cfg = HeteroP2PEnvCfg()
    with open(REPO / "isaacsimenvs" / "cfg" / "task" / "PreciseAssembly.yaml") as f:
        cfg.from_dict(yaml.safe_load(f) or {})
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.sim_device
    cfg.assignment.mode = "hetero"
    env = HeteroP2PEnv(cfg)
    agent_cfg = _configure_agent("Isaacsimenvs-PreciseAssembly-Direct-v0", "rl_games_sapg_cfg_entry_point",
                                 rl_device=args.rl_device, num_envs=env.num_envs, deterministic=True,
                                 games=10**9, extra_overrides={})
    clip_obs = float(agent_cfg["params"]["env"].get("clip_observations", math.inf))
    clip_actions = float(agent_cfg["params"]["env"].get("clip_actions", math.inf))
    wrapped = register_rlgames_env(env, rl_device=args.rl_device, clip_obs=clip_obs, clip_actions=clip_actions)
    runner = Runner()
    runner.load(agent_cfg)
    runner.reset()
    player = runner.create_player()
    player.set_weights(_load_checkpoint_weights(player, args.checkpoint))
    player.has_batch_dimension = True
    all_ids = torch.arange(env.num_envs, device=env.device)
    physx_per_policy = int(env.cfg.decimation)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in args.configs:
        name, w = spec.split(":")
        tids, counts = interleaved(w.split(","), env.num_envs, env.device)
        env._set_task_rows(all_ids, tids)
        player.reset()
        obs = player.env_reset(wrapped)
        for _ in range(args.warmup):
            obs, _r, _d, _i = player.env_step(wrapped, player.get_action(obs, is_deterministic=True))
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            t0 = time.perf_counter()
            for _ in range(args.steps):
                action = player.get_action(obs, is_deterministic=True)
                obs, _r, _d, _i = player.env_step(wrapped, action)
            torch.cuda.synchronize()
            wall_s = time.perf_counter() - t0
        summary = dict(name=name, counts=counts, num_envs=env.num_envs, warmup=args.warmup,
                       **summarize_window(prof, args.steps, args.steps * physx_per_policy, wall_s, top=25))
        (out / f"{name}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        g = summary["groups"]
        print("[PROFILE] " + name + " " + json.dumps(dict(
            counts=counts, wall_ms=round(summary["wall_ms_per_policy_step_profiled"], 1),
            kernel_ms=round(summary["kernel_time_ms_per_policy_step"], 1),
            busy=round(summary["gpu_busy_fraction_of_span"] or 0, 2),
            groups={k: round(v["ms_per_policy_step"], 1) for k, v in g.items()})), flush=True)
        rows.append(summary)
    groups = sorted({k for s in rows for k in s["groups"]})
    lines = ["| mix | envs per task | wall ms / policy step (profiled) | kernel ms | GPU busy | " + " | ".join(groups) + " |",
             "|" + "---|" * (5 + len(groups))]
    for s in rows:
        lines.append(f"| {s['name']} | {s['counts']} | {s['wall_ms_per_policy_step_profiled']:.0f} | "
                     f"{s['kernel_time_ms_per_policy_step']:.0f} | {s['gpu_busy_fraction_of_span']:.2f} | "
                     + " | ".join(f"{s['groups'].get(k, {}).get('ms_per_policy_step', 0):.1f}" for k in groups) + " |")
    lines += ["", "Top kernels of the heaviest mix (ms per policy step):", ""]
    for k in rows[-1]["top_kernels"][:15]:
        lines.append(f"- {k['ms_per_policy_step']:.1f} ms, {k['launches_per_physx_step']:.1f}/PhysX step, {k['group']}: `{k['name'][:110]}`")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    rc = 0
    try:
        main()
    except Exception:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        rc = 1
    sys.stdout.flush()
    os._exit(rc)
