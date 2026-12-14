"""MJLab entity configuration backed by the checked-in THUBO MJCF."""

from math import cos
import os
from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from .model_validation import validate

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = os.environ.get("DME_THUBO_MODEL", "i35").lower()
MODEL_PATHS = {
    "i35": ROOT / "models" / "RAINBOW2" / "RAINBOW_v2.xml",
    "legacy": ROOT / "mjcf" / "THUBO.xml",
}
if MODEL_NAME not in MODEL_PATHS:
    raise ValueError(f"Unknown DME_THUBO_MODEL={MODEL_NAME!r}. Choose i35 or legacy.")
MJCF_PATH = MODEL_PATHS[MODEL_NAME]
JOINT_NAMES = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee_pitch",
    "left_ankle_pitch", "left_ankle_roll", "right_hip_yaw", "right_hip_roll",
    "right_hip_pitch", "right_knee_pitch", "right_ankle_pitch", "right_ankle_roll",
)
_SUFFIX = "motor" if MODEL_NAME == "i35" else "ctrl"
ACTUATOR_NAMES = tuple(f"{name}_{_SUFFIX}" for name in JOINT_NAMES)


def get_spec() -> mujoco.MjSpec:
    """Load the model and remove XML actuators before MJLab adds position actuators."""
    validate(MJCF_PATH, ROOT / "sts3250_official.json")
    spec = mujoco.MjSpec.from_file(str(MJCF_PATH))
    if MODEL_NAME == "i35":
        # The scene owns solver options and contact budgets. Avoid conflicting
        # standalone defaults while attaching the child spec.
        defaults = mujoco.MjSpec()
        spec.option = defaults.option
        spec.njmax, spec.nconmax = defaults.njmax, defaults.nconmax
    # The XML actuator section is useful for standalone MuJoCo inspection.  MJLab
    # owns the controller implementation and adds one position actuator per joint.
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for key in list(spec.keys):
        spec.delete(key)
    # The scene owns the ground plane; avoid attaching a second floor with the robot.
    for geom in list(spec.worldbody.geoms):
        if geom.name == "floor":
            spec.delete(geom)
    return spec


def _initial_state() -> EntityCfg.InitialStateCfg:
    if MODEL_NAME == "i35":
        # Symmetric crouch with level soles and room below the ankle limit.
        hip, knee = -0.38, 0.86
        ankle = -hip - knee
        # Fixed vertical offsets plus the two pitched 100 mm links.
        height = 0.209 + 0.1 * (cos(hip) + cos(ankle))
        return EntityCfg.InitialStateCfg(
            pos=(0.05, 0.0, height),
            joint_pos=dict(zip(JOINT_NAMES, (0.0, 0.0, hip, knee, ankle, 0.0) * 2)),
            joint_vel={".*": 0.0},
        )
    return EntityCfg.InitialStateCfg(
        pos=(0.01525174942573398, -0.005965198239808444, 0.39),
        rot=(1.0, 0.0, 0.0, 0.0),
        joint_pos={
            "left_hip_yaw": 0.0, "left_hip_roll": 0.01800413,
            "left_hip_pitch": -0.34048056, "left_knee_pitch": 0.84851125,
            "left_ankle_pitch": -0.50803069, "left_ankle_roll": -0.01800413,
            "right_hip_yaw": 0.0, "right_hip_roll": 0.01803552,
            "right_hip_pitch": -0.35369690, "right_knee_pitch": 0.87600948,
            "right_ankle_pitch": -0.52231259, "right_ankle_roll": -0.01803552,
        },
        joint_vel={".*": 0.0},
    )


def get_robot_cfg() -> EntityCfg:
    """Return a fresh floating-base 12-DoF robot configuration."""
    actuator = BuiltinPositionActuatorCfg(
        target_names_expr=(r"^(left|right)_(hip_yaw|hip_roll|hip_pitch|knee_pitch|ankle_pitch|ankle_roll)$",),
        stiffness=35.0,
        damping=1.3464038511725651,
        effort_limit=8.716130441407099,
        armature=0.03999977737144798,
        frictionloss=0.19999504581400715,
    )
    return EntityCfg(
        spec_fn=get_spec,
        init_state=_initial_state(),
        articulation=EntityArticulationInfoCfg(
            actuators=(actuator,),
            soft_joint_pos_limit_factor=0.95,
        ),
    )


def add_ground(spec: mujoco.MjSpec) -> None:
    """Add one MuJoCo ground plane to the MJLab scene."""
    geom = spec.worldbody.add_geom()
    geom.name = "ground"
    geom.type = mujoco.mjtGeom.mjGEOM_PLANE
    geom.size = [3.0, 3.0, 0.1]
    geom.contype = 1
    geom.conaffinity = 1
    geom.friction = [0.8, 0.01, 0.002]
