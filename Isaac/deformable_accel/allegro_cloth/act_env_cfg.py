"""Kuka-Allegro cloth lift for PPO training (2026-12-11). Registers ``AC-Lift-Cloth-KukaAllegro-Train``.

Our own file (~/cloth/allegro_cloth/act_env_cfg.py); Isaac Lab / Newton source untouched. Built on the timing-only
``allegro_cloth_env_cfg.py`` (same robot, cloth, supports, table, physics, proxy bodies). Changes for training
(README results/2026-12-11_allegro_cloth_train, section 2):

* layout: the cloth, supports and table are shifted by (-0.95, 0, +0.255) from the Franka cloth task, i.e. the table top
  is at z = 0.255 as in Isaac-Lift-KukaAllegro (its table: centre z 0.235, 4 cm thick). In the timing layout (table top
  at z = 0) the palm could not get below z ~0.27 under IK. Every height in the task (lift threshold, goal command,
  out-of-bounds box, "lifted" test of the success term) moves by the same +0.255, every x by -0.95, so the success
  test relative to the cloth and table is the Franka cloth task's.
* actions (default preset ``joint``): relative joint position targets for all 23 joints, scale 0.1, as
  Isaac-Lift-KukaAllegro (KukaAllegroRelJointPosActionCfg). Preset ``ik``: palm_link absolute pose by differential IK
  + 16 absolute finger targets (only for the scripted grasp check).
* observations: the cloth task's policy group + palm and fingertip poses in the robot root frame
  (Isaac-Lift-KukaAllegro's hand_tips_state_b term, pose only, restricted to palm_link and the four *_biotac_tip).
* rewards: see README table (cloth task terms + Kuka-Allegro hand terms; finger "contact" measured by distance to the
  nearest cloth node because the ContactSensor used by Kuka-Allegro does not see VBD particles).
* terminations: the cloth task's time_out, deformable_out_of_bounds (shifted); joint velocity test = Isaac-Lift-KukaAllegro's
  abnormal_robot (soft limits; the cloth task's sim-limit version ended every episode at step 1 under random actions). The Franka
  ee_below_table term is not used (it needs the Franka ee_frame; Isaac-Lift-KukaAllegro has no such term).
"""

from __future__ import annotations

import os
import sys

import gymnasium as gym
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg, VisualMaterialCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from isaaclab_assets.robots.kuka_allegro import KUKA_ALLEGRO_CFG
from isaaclab_tasks.core.lift import mdp
from isaaclab_tasks.core.lift.config.franka_soft import franka_cloth_env_cfg as fc
from isaaclab_tasks.core.lift.config.franka_soft import franka_soft_env_cfg as soft
from isaaclab_tasks.utils import PresetCfg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import allegro_cloth_env_cfg as base  # noqa: E402  (physics with the hand proxies, IK action preset)

DX, DZ = -0.95, 0.255
TIP = r"(index|middle|ring|thumb)_biotac_tip"
CONTACT_D = float(os.environ.get("ACT_CONTACT_D", "0.02"))  # m, fingertip frame -> nearest cloth node counts as contact


def _sh(p):
    return (p[0] + DX, p[1], p[2] + DZ)


# ---------------------------------------------------------------- reward terms (hand versions of existing terms)
def _tip_node_distance(env, robot_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """(num_envs, num_bodies): distance [m] from each selected robot body origin to its nearest cloth node."""
    nodes = env.scene[asset_cfg.name].data.nodal_pos_w.torch
    bodies = env.scene[robot_cfg.name].data.body_pos_w.torch[:, robot_cfg.body_ids]
    return torch.cdist(bodies, nodes).min(dim=-1).values


def fingers_to_deformable(env, std: float, robot_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("deformable")):
    """Isaac-Lift-KukaAllegro ``object_ee_distance`` (largest distance over palm + fingertips, tanh kernel) with the cloth
    task's ``deformable_ee_distance`` distance (to the nearest cloth node). No contact scaling (no contact sensor)."""
    d = _tip_node_distance(env, robot_cfg, asset_cfg).max(dim=-1).values
    return 1.0 - torch.tanh(d / std)


def finger_contact(env, threshold: float, thumb_cfg: SceneEntityCfg, finger_cfg: SceneEntityCfg,
                   asset_cfg: SceneEntityCfg = SceneEntityCfg("deformable")):
    """Isaac-Lift-KukaAllegro ``contacts`` (thumb + at least one finger), contact = fingertip within ``threshold`` of a node."""
    th = _tip_node_distance(env, thumb_cfg, asset_cfg) < threshold
    fi = _tip_node_distance(env, finger_cfg, asset_cfg) < threshold
    return (th[:, 0] & fi.any(dim=1)).float()


def finger_contact_count(env, threshold: float, robot_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("deformable")):
    """Isaac-Lift-KukaAllegro ``contact_count`` (fraction of fingertips in contact), contact by distance as above."""
    return (_tip_node_distance(env, robot_cfg, asset_cfg) < threshold).float().mean(dim=1)


# ---------------------------------------------------------------- scene
@configclass
class ACTDeformableCfg(PresetCfg):
    newton_mjwarp_vbd_proxy = replace(
        fc.DeformableCfg().newton_mjwarp_vbd_proxy,
        init_state=fc.DeformableObjectCfg.InitialStateCfg(pos=_sh((0.4, 0.0, 0.102)), rot=(0.70710678, 0.0, 0.0, 0.70710678)),
    )
    default = newton_mjwarp_vbd_proxy


@configclass
class ACTSceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = replace(KUKA_ALLEGRO_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    deformable: ACTDeformableCfg = ACTDeformableCfg()
    table: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[-0.55, 0.0, -0.525 + DZ]),
        spawn=soft.TABLE_SPAWN_CFG,
    )
    table_material: VisualMaterialCfg = VisualMaterialCfg(prim_path="{ENV_REGEX_NS}/Table/geometry/material", spawn=None)
    ground: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/GroundPlane", init_state=AssetBaseCfg.InitialStateCfg(pos=[0.0, 0.0, -1.05]), spawn=GroundPlaneCfg()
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
        self.robot.spawn.rigid_props.disable_gravity = True  # as the Franka cloth scene


@configclass
class ACTScenePresetCfg(PresetCfg):
    newton_mjwarp_vbd_proxy: ACTSceneCfg = ACTSceneCfg(num_envs=2048, env_spacing=2.0)
    default = newton_mjwarp_vbd_proxy


# ---------------------------------------------------------------- MDP
@configclass
class ACTJointActionsCfg:
    """Isaac-Lift-KukaAllegro: relative joint position targets for all joints, scale 0.1."""

    action = mdp.RelativeJointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=0.1)


@configclass
class ACTActionsCfg(PresetCfg):
    joint: ACTJointActionsCfg = ACTJointActionsCfg()
    ik: base.ACActionsCfg = base.ACActionsCfg()
    default = joint


@configclass
class ACTObservationsCfg:
    @configclass
    class PolicyCfg(soft.ObservationsCfg.PolicyCfg):
        hand_tips_state_b = ObsTerm(
            func=mdp.body_state_b,
            clip=(-2.0, 2.0),
            params={
                "include_vel": False,
                "body_asset_cfg": SceneEntityCfg("robot", body_names=["palm_link", TIP]),
                "base_asset_cfg": SceneEntityCfg("robot"),
            },
        )

    policy: PolicyCfg = PolicyCfg()


@configclass
class ACTCommandsCfg(soft.CommandsCfg):
    def __post_init__(self):
        r = self.deformable_pose.ranges
        r.pos_x = (0.4 + DX, 0.6 + DX)
        r.pos_z = (0.25 + DZ, 0.5 + DZ)


@configclass
class ACTEventCfg(fc.FrankaClothEventCfg):
    def __post_init__(self):
        super().__post_init__()
        self.reset_robot_arm_joints.params["asset_cfg"] = SceneEntityCfg("robot", joint_names="iiwa7_joint_.*")
        # hand joints: Isaac-Lift-KukaAllegro's reset_robot_joints term (reset_joints_by_offset, which clamps to the soft
        # joint limits) with offset 0. Without it thumb_joint_0 starts at its default 1.5 rad, outside its limit, and
        # snaps back at ~16 rad/s, which ends the episode by the joint velocity test.
        self.reset_robot_gripper_joints = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0),
                    "asset_cfg": SceneEntityCfg("robot", joint_names="(index|middle|ring|thumb)_joint_.*")},
        )


HAND_BODIES = SceneEntityCfg("robot", body_names=["palm_link", TIP])
TIPS = SceneEntityCfg("robot", body_names=[TIP])


@configclass
class ACTRewardsCfg:
    # Isaac-Lift-KukaAllegro fingers_to_object structure and std (0.4); cloth task's weight (reaching_deformable, 5.0).
    # std 0.1 (cloth) gave almost nothing at the start pose: largest palm/fingertip distance ~0.3 m -> 1 - tanh(3) = 0.005
    fingers_to_deformable = RewTerm(func=fingers_to_deformable, weight=5.0,
                                    params={"std": float(os.environ.get("ACT_REACH_STD", "0.4")), "robot_cfg": HAND_BODIES})
    # Isaac-Lift-KukaAllegro good_finger_contact / contact_count (weights 1.0 / 0.1), contact by distance
    good_finger_contact = RewTerm(func=finger_contact, weight=1.0, params={
        "threshold": CONTACT_D, "thumb_cfg": SceneEntityCfg("robot", body_names=["thumb_biotac_tip"]),
        "finger_cfg": SceneEntityCfg("robot", body_names=[r"(index|middle|ring)_biotac_tip"])})
    contact_count = RewTerm(func=finger_contact_count, weight=0.1, params={"threshold": CONTACT_D, "robot_cfg": TIPS})
    # cloth task, heights shifted with the table
    lifting_deformable = RewTerm(func=mdp.deformable_lifting, weight=5.0,
                                 params={"std": 0.1, "minimal_height": 0.11 + DZ, "asset_cfg": SceneEntityCfg("deformable")})
    deformable_goal_tracking = RewTerm(func=mdp.DeformableComGoalDistance, weight=2.0, params={
        "std": 0.3, "minimal_height": 0.0 + DZ, "command_name": "deformable_pose", "success_threshold": 0.05,
        "asset_cfg": SceneEntityCfg("deformable")})
    success_bonus = RewTerm(func=mdp.deformable_com_goal_reached, weight=20.0, params={
        "minimal_height": 0.0 + DZ, "command_name": "deformable_pose", "success_threshold": 0.05,
        "asset_cfg": SceneEntityCfg("deformable")})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-3)  # cloth task (curriculum -> -0.1)
    action_l2 = RewTerm(func=mdp.action_l2, weight=-0.01)  # Isaac-Lift-KukaAllegro


@configclass
class ACTEnvCfg(fc.FrankaClothEnvCfg):
    scene: ACTScenePresetCfg = ACTScenePresetCfg()
    actions: ACTActionsCfg = ACTActionsCfg()
    observations: ACTObservationsCfg = ACTObservationsCfg()
    commands: ACTCommandsCfg = ACTCommandsCfg()
    events: ACTEventCfg = ACTEventCfg()
    rewards: ACTRewardsCfg = ACTRewardsCfg()

    def __post_init__(self):
        # skip FrankaClothEnvCfg.__post_init__ (it edits the Franka gripper action)
        soft.FrankaSoftEnvCfg.__post_init__(self)
        self.sim.physics = base.ACPhysicsCfg()
        self.terminations.ee_below_table = None
        # Isaac-Lift-KukaAllegro's abnormal_robot test (soft joint velocity limits from the asset's actuator velocity
        # limits) instead of the cloth task's joint_vel_out_of_sim_limit, which fired on every step for this robot
        self.terminations.joint_vel_out_of_limit = DoneTerm(func=mdp.joint_vel_out_of_limit)
        b = self.terminations.deformable_out_of_bounds.params
        b["x_bounds"] = (0.0 + DX, 1.0 + DX)
        b["z_bounds"] = (-0.02 + DZ, 1.0 + DZ)


gym.register(
    id="AC-Lift-Cloth-KukaAllegro-Train",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}:ACTEnvCfg",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.core.lift.config.franka_soft.agents.rsl_rl_ppo_cfg:FrankaClothPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
