"""Progress-based task allocation for Hetero (2026-10-17): move envs from the tasks the policy already does well to
the tasks it does not, never below a floor, so every rollout still holds every task.

Why it can pay off in Play2Perfect: a mixed step already waits for the slowest task (screwing,
``paper-notes/results/2026-10-12_p2p_alignment``), so giving screwing more of the envs costs little time per step,
and the released tasks are learned at very different times (beam step 1 within ~1,000 epochs, screwing after
~3,000 in the fixed 1/4 split).

Every ``every`` epochs, from the episodes that ended since the last update (``HeteroP2PEnv.pop_episode_stats``,
full success = every sub-goal reached, the official metric):

* need_t = 1 - success_t (a task with fewer than ``min_episodes`` episodes keeps its previous success);
* fraction_t = floor + (1 - T * floor) * need_t / sum(need), capped at ``cap`` (the excess goes evenly to the
  tasks under the cap); every task equal when nothing is needed;
* each SAPG block (``env.block_size`` consecutive envs) gets the same counts, so every block keeps every task;
* within a block, envs of over-represented tasks are retargeted to under-represented ones (as few changes as
  possible); ``HeteroP2PEnv.set_task_targets`` makes each switch happen at the env's next reset.

The training script calls the allocator once per epoch with the metrics record (``P2PMetricsObserver``
``record_hook``); it adds ``allocation`` (at updates) and ``envs_per_task`` (every epoch) to the record.
"""

from __future__ import annotations

import torch


def allocation_fractions(need: torch.Tensor, floor: float, cap: float) -> torch.Tensor:
    """Fractions summing to 1: ``floor`` for every task, the rest split by need, none above ``cap``."""
    n = need.numel()
    if not 0.0 <= floor * n <= 1.0 or cap * n < 1.0:
        raise ValueError(f"floor {floor} / cap {cap} impossible for {n} tasks")
    need = need.clamp_min(0.0).double()
    if float(need.sum()) <= 0.0:
        return torch.full((n,), 1.0 / n, dtype=torch.float64)
    f = floor + (1.0 - n * floor) * need / need.sum()
    for _ in range(n):  # cap, give the excess evenly to the tasks still under it
        over = f > cap + 1e-12
        if not bool(over.any()):
            break
        excess = float((f[over] - cap).sum())
        f[over] = cap
        under = f < cap - 1e-12
        f[under] += excess / int(under.sum())
    return f / f.sum()


def block_counts(frac: torch.Tensor, block_size: int) -> torch.Tensor:
    """Integer envs per task in one block (largest remainders), summing to ``block_size``."""
    raw = frac * block_size
    c = torch.floor(raw).long()
    rest = block_size - int(c.sum())
    if rest > 0:
        c[torch.argsort(raw - c, descending=True)[:rest]] += 1
    return c


def retarget(current: torch.Tensor, counts: torch.Tensor, block_size: int) -> torch.Tensor:
    """Targets with ``counts`` envs per task in every block, changing as few envs as possible (CPU tensors)."""
    target = current.clone()
    n_tasks = counts.numel()
    for b0 in range(0, current.numel(), block_size):
        blk = target[b0:b0 + block_size]  # a view
        have = torch.bincount(blk, minlength=n_tasks)
        free = []
        for t in range(n_tasks):  # envs of over-represented tasks become free, spread over the block
            surplus = int(have[t] - counts[t])
            if surplus > 0:
                idx = torch.nonzero(blk == t).flatten()
                pick = idx[torch.linspace(0, idx.numel() - 1, surplus).round().long()]
                free.append(pick)
        if not free:
            continue
        free = torch.sort(torch.cat(free)).values
        k = 0
        for t in range(n_tasks):
            deficit = int(counts[t] - have[t])
            if deficit > 0:
                blk[free[k:k + deficit]] = t
                k += deficit
    return target


class ProgressAllocator:
    def __init__(self, env, every: int = 100, floor: float = 0.1, cap: float = 0.5, min_episodes: int = 50,
                 start: int = 0):
        self.env = env
        self.every, self.floor, self.cap = int(every), float(floor), float(cap)
        self.min_episodes, self.start = int(min_episodes), int(start)
        self.names = list(env.task_names)
        n = len(self.names)
        self.window = torch.zeros(n, 2, dtype=torch.float64)  # episodes, full successes since the last update
        self.success = torch.zeros(n, dtype=torch.float64)
        self.frac = torch.full((n,), 1.0 / n, dtype=torch.float64)
        allocation_fractions(torch.ones(n), self.floor, self.cap)  # validates floor / cap

    def config(self) -> dict:
        return dict(rule="progress", every=self.every, floor=self.floor, cap=self.cap,
                    min_episodes=self.min_episodes, start=self.start)

    def __call__(self, epoch_rel: int, rec: dict):
        for t, name in enumerate(self.names):
            d = rec["episodes"][name]["all"]
            self.window[t, 0] += d["episodes"]
            self.window[t, 1] += d["success"]
        env = self.env
        rec["envs_per_task"] = dict(zip(self.names, torch.bincount(env.task_ids, minlength=len(self.names)).tolist()))
        if epoch_rel < self.start or epoch_rel % self.every:
            return
        ep, succ = self.window[:, 0], self.window[:, 1]
        enough = ep >= self.min_episodes
        self.success[enough] = succ[enough] / ep[enough]
        self.frac = allocation_fractions(1.0 - self.success, self.floor, self.cap)
        counts = block_counts(self.frac, env.block_size)
        current = env._target_task if env._target_task is not None else env.task_ids
        targets = retarget(current.cpu(), counts, env.block_size)
        changed = int((targets != current.cpu()).sum())
        env.set_task_targets(targets)
        rec["allocation"] = dict(
            success=dict(zip(self.names, [round(float(x), 4) for x in self.success])),
            episodes=dict(zip(self.names, [int(x) for x in ep])),
            fractions=dict(zip(self.names, [round(float(x), 4) for x in self.frac])),
            block_counts=dict(zip(self.names, counts.tolist())), envs_retargeted=changed)
        self.window.zero_()
        print(f"[ALLOC] epoch {epoch_rel}: success {rec['allocation']['success']} -> per block "
              f"{rec['allocation']['block_counts']} ({changed} envs retargeted)", flush=True)
