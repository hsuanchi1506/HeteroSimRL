"""Success also needs the deformable upright (2026-11-04).

Lift-Soft and Lift-Cloth count success when the COM (the mean of the nodes) is within 5 cm of the goal and lifted
(``DeformableComGoalDistance``, which feeds ``Metrics/success_rate``, and the ``success_bonus`` reward term
``deformable_com_goal_reached``, weight 20). The shape measurement of 11/04 (il3_eval.py --shape) found successful
episodes with the beam tilted 35 degrees (median) and the cloth turned 33 to 43 degrees in its plane.

Tilt here: the rotation R that best fits the rest shape (``default_nodal_state_w``, the mesh as spawned) to the
current nodes, both centered (Kabsch); tilt = angle between R e_z and e_z, i.e. how far the direction that was up
when the object was spawned is from up now. Turning about the vertical axis does not count. Beam spawned lying flat:
tilt is about its long axis's angle from horizontal (plus roll about that axis); cloth spawned standing upright:
0 = top edge still on top, about 45 = hanging from a corner.

With ``IL3_UPRIGHT_DEG=<deg>`` set (imported by il3_listidx.py, so by training and il3_eval.py), both success terms
also need tilt < deg: the success flag is recomputed after the task's own term runs (lifted & distance < threshold &
tilt < deg, same sticky "at some step of the episode"), and ``success_bonus`` is multiplied by (tilt < deg). The dense
rewards (reaching, lifting, goal tracking) are unchanged. Isaac Lab's files are not edited.

``kabsch_fit`` is also used by il3_eval.py --shape.

2026-11-05 (a shape condition next to the orientation one): with
``IL3_SHAPE_MAX_CM=<cm>`` set, both success terms also need every node within <cm> of the rest shape after the best
rotation (max node distance after the Kabsch fit, the "every node within 5 cm" of the 11/04 shape measurement). It can
be set alone or with ``IL3_UPRIGHT_DEG``; then both conditions apply.
"""

import functools
import math
import os

import torch

DEG = float(os.environ["IL3_UPRIGHT_DEG"]) if os.environ.get("IL3_UPRIGHT_DEG") else None
SHAPE = float(os.environ["IL3_SHAPE_MAX_CM"]) / 100 if os.environ.get("IL3_SHAPE_MAX_CM") else None  # m
_cache = {}


def kabsch_fit(x, r):
    """x, r: (E, N, 3) nodes and rest nodes. Returns the nodes centered and rotated into the rest shape's frame
    (R^T (x_i - mean x)), each node's distance to its centered rest position after that fit, and R (E, 3, 3), the
    rotation that best fits the centered rest shape to the centered nodes (R rc_i ~ xc_i)."""
    xc, rc = x - x.mean(1, keepdim=True), r - r.mean(1, keepdim=True)
    # Kabsch: R minimizing sum |R rc_i - xc_i|^2. H = sum rc_i xc_i^T = U S V^T, R = V diag(1, 1, d) U^T.
    u, _, vt = torch.linalg.svd(rc.transpose(1, 2) @ xc)
    v = vt.transpose(1, 2)
    d = torch.sign(torch.linalg.det(v @ u.transpose(1, 2)))
    dm = torch.ones(x.shape[0], 3, device=x.device, dtype=x.dtype)
    dm[:, 2] = d
    rot = v @ torch.diag_embed(dm) @ u.transpose(1, 2)
    fit = xc @ rot
    return fit, torch.linalg.norm(fit - rc, dim=2), rot


def _metrics(env, asset_name="deformable"):
    """(tilt in degrees, max node distance after the fit in m), each (num_envs,), NaN where the nodes are not finite;
    once per env step."""
    key = (id(env), int(env.common_step_counter), asset_name)
    if key in _cache:
        return _cache[key]
    a = env.scene[asset_name]
    x = a.data.nodal_pos_w
    r = a.data.default_nodal_state_w
    x = x.torch if hasattr(x, "torch") else x
    r = (r.torch if hasattr(r, "torch") else r)[..., :3]
    ok = torch.isfinite(x).all(dim=2).all(dim=1)
    _, dev, rot = kabsch_fit(torch.where(ok[:, None, None], x, r), r)
    t = torch.rad2deg(torch.arccos(rot[:, 2, 2].clamp(-1.0, 1.0)))
    t = torch.where(ok, t, torch.full_like(t, math.nan))
    m = torch.where(ok, dev.max(dim=1).values, torch.full_like(t, math.nan))
    _cache.clear()
    _cache[key] = (t, m)
    return t, m


def tilt_deg(env, asset_name="deformable"):
    """(num_envs,) tilt in degrees as defined above, NaN where the nodes are not finite; once per env step."""
    return _metrics(env, asset_name)[0]


def extra_ok(env, asset_name="deformable"):
    """(num_envs,) bool: tilt < DEG and max node distance < SHAPE, for the ones that are set."""
    t, m = _metrics(env, asset_name)
    ok = torch.ones_like(t, dtype=torch.bool)
    if DEG is not None:
        ok &= t < DEG
    if SHAPE is not None:
        ok &= m < SHAPE
    return ok


_patched = False


def patch(cfg=None):
    """Patch the success term (once) and, given the env cfg, the success_bonus reward. Call after the app is up."""
    global _patched
    from isaaclab.managers import SceneEntityCfg
    from isaaclab_tasks.core.lift.mdp import rewards as R

    if not _patched:
        orig_call = R.DeformableComGoalDistance.__call__

        # the managers check a term's parameters against inspect.signature(cls.__call__), which follows __wrapped__
        @functools.wraps(orig_call)
        def call(self, env, *a, **kw):
            prev = self._succeeded.clone()
            out = orig_call(self, env, *a, **kw)
            asset_cfg = kw.get("asset_cfg") or SceneEntityCfg("deformable")
            distance, lifted = R._deformable_com_goal_metrics(env, kw["minimal_height"], kw["command_name"],
                                                              kw.get("robot_cfg") or SceneEntityCfg("robot"), asset_cfg)
            up = extra_ok(env, asset_cfg.name)
            self._succeeded.copy_(prev | (lifted & (distance < kw["success_threshold"]) & up))
            return out

        R.DeformableComGoalDistance.__call__ = call
        _patched = True
    if cfg is not None and getattr(cfg.rewards, "success_bonus", None) is not None:
        orig = cfg.rewards.success_bonus.func

        @functools.wraps(orig)
        def reached(env, *a, **kw):
            asset_cfg = kw.get("asset_cfg") or SceneEntityCfg("deformable")
            return orig(env, *a, **kw) * extra_ok(env, asset_cfg.name).float()

        cfg.rewards.success_bonus.func = reached
    print(f"IL3_UPRIGHT success needs tilt < {DEG} deg (success term patched {_patched}, success_bonus "
          f"{'patched' if cfg is not None else 'not given'}); max node distance < {SHAPE} m", flush=True)


if DEG is not None or SHAPE is not None:
    import gymnasium as gym

    _orig_make = gym.make

    def make(*a, **kw):
        gym.make = _orig_make
        patch(kw.get("cfg"))
        return _orig_make(*a, **kw)

    gym.make = make
