"""Kuka-Allegro version of Isaac-Lift-Cloth-Franka (2026-12-11, timing only, no training).

Our own file (~/cloth/allegro_cloth); Isaac Lab / Newton source untouched. Registers ``AC-Lift-Cloth-KukaAllegro``.

Same cloth, supports, table, physics (MJWarp rigid + VBD soft through CouplerProxyCfg, VBD iterations 10,
rigid_body_particle_contact_buffer_size 1024, full-surface rigid-soft contact on, substeps 2, dt 1/120, decimation 4)
as the Franka cloth task. Differences:
* robot = Isaac Lab's KUKA_ALLEGRO_CFG (Kuka iiwa7 + Allegro hand, the robot of Isaac-Lift-KukaAllegro);
* proxy bodies (the rigid bodies VBD sees) = the Allegro hand bodies + the two supports (regex AC_PROXY);
* actions = differential IK on palm_link (absolute pose, 7) + absolute finger joint targets (16), for a scripted grasp;
* the Franka-only ee_frame, the reward that uses it and the ee-below-table termination are removed.
Layout: cloth + supports shifted by AC_SHIFT (default -0.95,0,0 m, i.e. x 0.4 -> -0.55) and the table centred at
AC_TABLE_X (default -0.55), because the Kuka arm works toward -x; arm gravity off as in the Franka cloth scene.
"""

from __future__ import annotations

import os

import gymnasium as gym

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg, VisualMaterialCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from isaaclab_assets.robots.kuka_allegro import KUKA_ALLEGRO_CFG
from isaaclab_tasks.core.lift import mdp
from isaaclab_tasks.core.lift.config.franka_soft import franka_cloth_env_cfg as fc
from isaaclab_tasks.core.lift.config.franka_soft import franka_soft_env_cfg as soft
from isaaclab_tasks.utils import PresetCfg

# Kuka-Allegro works toward -x (Isaac-Lift-KukaAllegro puts its object at x = -0.55): move cloth, supports and table there.
SHIFT = tuple(float(v) for v in os.environ.get("AC_SHIFT", "-0.95,0,0").split(","))
TABLE_X = float(os.environ.get("AC_TABLE_X", "-0.55"))
HAND = r"(palm_link|(index|middle|ring|thumb)_(link_[0-3]|tip))"
PROXY = os.environ.get("AC_PROXY", r"{ENV_REGEX_NS}/Robot/.*" + HAND)


def _sh(p):
    return (p[0] + SHIFT[0], p[1] + SHIFT[1], p[2] + SHIFT[2])


def _physics():
    """The cloth task's newton_mjwarp_vbd_proxy preset with the Allegro hand bodies as proxies."""
    p = fc.PhysicsCfg().newton_mjwarp_vbd_proxy
    p.solver_cfg.proxies[0].bodies = [PROXY, r"{ENV_REGEX_NS}/Support(Neg|Pos)Y"]
    return p


@configclass
class ACPhysicsCfg(PresetCfg):
    newton_mjwarp_vbd_proxy = _physics()
    default = newton_mjwarp_vbd_proxy


@configclass
class ACDeformableCfg(PresetCfg):
    newton_mjwarp_vbd_proxy = replace(
        fc.DeformableCfg().newton_mjwarp_vbd_proxy,
        init_state=fc.DeformableObjectCfg.InitialStateCfg(
            pos=_sh((0.4, 0.0, 0.102)), rot=(0.70710678, 0.0, 0.0, 0.70710678)
        ),
    )
    default = newton_mjwarp_vbd_proxy


@configclass
class ACSceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = replace(KUKA_ALLEGRO_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    deformable: ACDeformableCfg = ACDeformableCfg()
    table: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[TABLE_X, 0.0, -0.525]),
        spawn=soft.TABLE_SPAWN_CFG,
    )
    table_material: VisualMaterialCfg = VisualMaterialCfg(prim_path="{ENV_REGEX_NS}/Table/geometry/material", spawn=None)
    ground: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0.0, 0.0, -1.05]),
        spawn=GroundPlaneCfg(),
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )
    support_neg_y: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/SupportNegY",
        init_state=RigidObjectCfg.InitialStateCfg(pos=_sh((0.4, -0.02, 0.075))),
        spawn=fc.SUPPORT_SPAWN_CFG,
    )
    support_pos_y: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/SupportPosY",
        init_state=RigidObjectCfg.InitialStateCfg(pos=_sh((0.4, 0.02, 0.075))),
        spawn=fc.SUPPORT_SPAWN_CFG,
    )

    def __post_init__(self):
        # as the Franka cloth scene: no gravity on the robot, so the low-gain drives do not sag
        self.robot.spawn.rigid_props.disable_gravity = True


@configclass
class ACScenePresetCfg(PresetCfg):
    newton_mjwarp_vbd_proxy: ACSceneCfg = ACSceneCfg(num_envs=2048, env_spacing=2.0)
    default = newton_mjwarp_vbd_proxy


@configclass
class ACActionsCfg:
    """Absolute palm pose through differential IK (7) + absolute Allegro joint targets (16)."""

    arm_action = mdp.DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=["iiwa7_joint_.*"],
        body_name="palm_link",
        controller=DifferentialIKControllerCfg(
            command_type="pose", use_relative_mode=False, ik_method="dls", ik_params={"lambda_val": 0.6}
        ),
    )
    hand_action = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=["(index|middle|ring|thumb)_joint_.*"], scale=1.0, use_default_offset=False
    )


@configclass
class ACEventCfg(fc.FrankaClothEventCfg):
    def __post_init__(self):
        super().__post_init__()
        self.reset_robot_arm_joints.params["asset_cfg"] = soft.SceneEntityCfg("robot", joint_names="iiwa7_joint_.*")
        self.reset_robot_arm_joints.params["position_range"] = (1.0, 1.0)
        self.reset_robot_gripper_joints = None


@configclass
class ACEnvCfg(fc.FrankaClothEnvCfg):
    scene: ACScenePresetCfg = ACScenePresetCfg()
    actions: ACActionsCfg = ACActionsCfg()
    events: ACEventCfg = ACEventCfg()

    def __post_init__(self):
        # skip FrankaClothEnvCfg.__post_init__ (it edits the Franka gripper action); its only other line sets physics
        soft.FrankaSoftEnvCfg.__post_init__(self)
        self.sim.physics = ACPhysicsCfg()
        self.rewards.reaching_deformable = None
        self.terminations.ee_below_table = None
        self.terminations.joint_vel_out_of_limit = None
        # cloth now sits at x = 0.4 + SHIFT[0]; keep the task's 1 m x-window around it
        self.terminations.deformable_out_of_bounds.params["x_bounds"] = (SHIFT[0], 1.0 + SHIFT[0])


gym.register(
    id="AC-Lift-Cloth-KukaAllegro",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ACEnvCfg"},
)
