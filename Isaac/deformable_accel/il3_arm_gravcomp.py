"""Full gravity compensation on the robot's bodies under Newton's MuJoCo solver (2026-11-02, diagnosis only).

The cloth task turns gravity off on the arm (``self.robot.spawn.rigid_props.disable_gravity = True`` in
``franka_soft_env_cfg.py``: "so the low-gain actuators do not fight gravity sag"). That flag is written to
``physxRigidBody:disableGravity``. In Newton's USD importer (``newton/_src/usd/schemas.py``) that attribute is mapped
only for the physics-scene prim, not for rigid bodies, so under Newton the arm may still feel gravity while under
PhysX it does not. H1 (11/01) saw the same Newton policy put the hand 3 cm higher in PhysX at step 5.

With ``IL3_ARM_GRAVCOMP=<scale>`` set, this module wraps ``gym.make`` and adds Isaac Lab's ``MujocoRigidBodyCfg``
(``mjc:gravcomp``, MuJoCo's body gravity compensation: an upward force of scale x weight at each body's COM) to the
robot's rigid-body properties, next to the task's own ``PhysxRigidBodyCfg``. PhysX ignores ``mjc:*``. Imported by
``il3_listidx.py`` (and so by ``il3_eval.py``) only when the variable is set.
"""

import os

import gymnasium as gym

SCALE = float(os.environ["IL3_ARM_GRAVCOMP"])
_orig_make = gym.make


def make(*a, **kw):
    gym.make = _orig_make
    cfg = kw.get("cfg")
    if cfg is not None:
        # imported here: Isaac Lab's sim modules need the app to be up
        from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg

        spawn = cfg.scene.robot.spawn
        old = spawn.rigid_props
        spawn.rigid_props = [*(old if isinstance(old, list) else [old]), MujocoRigidBodyCfg(gravcomp=SCALE)]
        print(f"IL3_ARM_GRAVCOMP robot rigid_props = {spawn.rigid_props}", flush=True)
    return _orig_make(*a, **kw)


gym.make = make
