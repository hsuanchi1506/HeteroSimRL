"""12/14 il3_traj.py (results/2026-12-15_eval_vbd3_check): chain module that records, after every env.step, the object
point (cloth/soft: deformable root_pos_w = COM; cable: the commanded segment) and the end effector (Franka ee_frame;
Allegro palm_link) in env-local coordinates, plus the done flags, for the first IL3_TRAJ_T steps of all envs.
12/14 03:xx: also records "succ" [T, N] bool = the task's own success flag (_GoalDistanceReward._succeeded, latched
within an episode) as of the end of each step; for envs that ended this step it is the value just before the reset
cleared it (captured by wrapping that term's reset).
Saved with torch.save to IL3_TRAJ_OUT (float16 positions [T, N, 3], done/succ bool [T, N]) when T steps are reached.
Put it right before il3_eval.py / act_sanity.py. Changes nothing in the simulation.
"""
import os
import runpy
import sys

OUT = os.environ.get("IL3_TRAJ_OUT", "")
T = int(os.environ.get("IL3_TRAJ_T", "160"))
REC = {"obj": [], "ee": [], "done": [], "succ": [], "saved": False}
H = {"term": None, "cap": None}


def _hook(env):
    """Find the task's success term and wrap its reset so the flag of ending envs is kept in H['cap']."""
    import torch

    for cfg in env.reward_manager._term_cfgs:
        f = cfg.func
        if hasattr(f, "_succeeded"):
            H["term"] = f
            H["cap"] = torch.zeros_like(f._succeeded)
            orig_reset = f.reset

            def reset(env_ids=None, _o=orig_reset, _f=f):
                if env_ids is None:
                    H["cap"][:] = _f._succeeded
                else:
                    H["cap"][env_ids] = _f._succeeded[env_ids]
                return _o(env_ids)

            f.reset = reset
            return
    H["term"] = False


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def _patch():
    import torch
    from isaaclab.envs import ManagerBasedRLEnv

    orig = ManagerBasedRLEnv.step

    def step(self, action):
        if OUT and H["term"] is None:
            _hook(self)
        r = orig(self, action)
        if OUT and not REC["saved"]:
            sc = self.scene
            org = sc.env_origins
            keys = sc.keys()
            if "cable" in keys:
                idx = self.cfg.commands.cable_pose.segment_index
                obj = _t(sc["cable"].data.segment_pose_w)[:, idx, :3] - org
            else:
                obj = _t(sc["deformable"].data.root_pos_w) - org
            if "ee_frame" in keys:
                ee = _t(sc["ee_frame"].data.target_pos_w)[..., 0, :] - org
            else:
                rob = sc["robot"]
                bi = rob.find_bodies("palm_link")[0][0]
                ee = _t(rob.data.body_pos_w)[:, bi, :3] - org
            done = (r[2] | r[3]) if len(r) >= 4 else r[2]
            REC["obj"].append(obj.detach().to(torch.float16).cpu())
            REC["ee"].append(ee.detach().to(torch.float16).cpu())
            d = _t(done).detach().bool()
            REC["done"].append(d.cpu())
            if H["term"]:
                REC["succ"].append(torch.where(d, H["cap"], H["term"]._succeeded).cpu())
            if len(REC["obj"]) >= T:
                torch.save({k: torch.stack(REC[k]) for k in ("obj", "ee", "done", "succ") if REC[k]}, OUT)
                REC["saved"] = True
                print(f"IL3_TRAJ saved {T} steps x {obj.shape[0]} envs to {OUT}", flush=True)
        return r

    ManagerBasedRLEnv.step = step


_patch()

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    rest = sys.argv[1:]
    script = os.path.join(here, rest[0])
    sys.argv = [script] + rest[1:]
    runpy.run_path(script, run_name="__main__")
