"""Open Duck Mini v2 robot constants for mjlab.

Source of truth for the robot side of the sim2real contract:
  - MJCF:      xmls/open_duck_mini_v2.xml  (copied verbatim from apirrone/Open_Duck_Playground)
  - Joints:    JOINT_NAMES (order == MJCF tree order == actuator order == runtime order)
  - HOME pose: HOME_JOINT_POS (Playground "home" keyframe, hip_roll zeroed)
  - Actuator:  STS3215 values identified with Rhoban/bam, taken from the MJCF
               <default class="sts3215"> block.

Structure mirrors pollen-robotics/microduck_rl robot/microduck_constants.py.
"""

from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and assets.
##

XML_DIR: Path = Path(__file__).parent / "xmls"
ROBOT_XML: Path = XML_DIR / "open_duck_mini_v2.xml"
# Robot + floor + "home" keyframe + the XML's own actuators. Used only by the
# plain-MuJoCo sim2sim (scripts/sim2sim.py), never by mjlab.
SCENE_XML: Path = XML_DIR / "scene_flat_terrain.xml"
assert ROBOT_XML.exists(), f"XML not found: {ROBOT_XML}"


def get_spec() -> mujoco.MjSpec:
    """Robot body only. The XML's <actuator> block is removed here and rebuilt
    from STS3215_ACTUATOR below, so constants.py is the single place to edit
    actuator parameters. The XML file itself stays identical to upstream so
    it can be diffed against Open_Duck_Playground."""
    spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    for act in list(spec.actuators):
        spec.delete(act)
    # The XML carries MJX speed settings (iterations=1, ls_iterations=5,
    # eulerdamp off). mjlab ignores child <option> and uses MujocoCfg; reset
    # them so the attach step doesn't warn every time.
    default = mujoco.MjSpec().option
    spec.option.iterations = default.iterations
    spec.option.ls_iterations = default.ls_iterations
    spec.option.disableflags = default.disableflags
    return spec


##
# Names.
##

# Order matters: this is the action order and the joint-obs order. It must match
# Open_Duck_Mini_Runtime's HWI joint order (left leg, neck/head, right leg).
LEFT_LEG_JOINTS = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
)
HEAD_JOINTS = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")
RIGHT_LEG_JOINTS = (
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)
JOINT_NAMES = LEFT_LEG_JOINTS + HEAD_JOINTS + RIGHT_LEG_JOINTS  # 14 DoF

ROOT_BODY = "base"  # Body carrying the freejoint. trunk_assembly is its child.
TORSO_BODY = "trunk_assembly"
IMU_SITE = "imu"
GYRO_SENSOR = "robot/gyro"  # MJCF <gyro site="imu" name="gyro"/>, prefixed by entity name.
FOOT_SITES = ("left_foot", "right_foot")  # Sites sit on the sole.
FOOT_GEOMS = ("left_foot_bottom_tpu", "right_foot_bottom_tpu")  # The only collision geoms.
FOOT_BODIES = ("foot_assembly", "foot_assembly_2")

##
# HOME pose.
##

# Playground "home" keyframe ctrl, in JOINT_NAMES order, made left/right mirror
# symmetric. The original keyframe was slightly asymmetric (hip_roll +3.0 / -3.7
# deg tilted the right sole onto its outer edge at rest; yaw, knee and ankle
# differed by 0.005-0.012 rad). The robot model itself is mirror symmetric, so
# here: hip_roll = hip_yaw = 0, and the right leg mirrors the left (hip_pitch
# flips sign because the right hip_pitch axis is reversed).
# Runtime init_pos must match (tests/test_obs_layout.py).
HOME_JOINT_POS: dict[str, float] = {
    "left_hip_yaw": 0.0,
    "left_hip_roll": 0.0,
    "left_hip_pitch": -0.63,
    "left_knee": 1.368,
    "left_ankle": -0.784,
    "neck_pitch": 0.0,
    "head_pitch": 0.0,
    "head_yaw": 0.0,
    "head_roll": 0.0,
    "right_hip_yaw": 0.0,
    "right_hip_roll": 0.0,
    "right_hip_pitch": 0.63,
    "right_knee": 1.368,
    "right_ankle": -0.784,
}
# The keyframe uses z=0.15, which starts the soles ~1 cm under the floor. In
# plain MuJoCo the robot settles at base z ~= 0.160 in that pose.
HOME_BASE_HEIGHT = 0.16

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, HOME_BASE_HEIGHT),
    joint_pos=HOME_JOINT_POS,
    joint_vel={".*": 0.0},
)

##
# Actuators: Feetech STS3215 position servos.
##

# From <default class="sts3215"> in open_duck_mini_v2.xml (BAM-identified):
#   <joint damping="0.56" frictionloss="0.068" armature="0.027"/>
#   <position kp="13.37" kv="0.0" forcerange="-3.23 3.23"/>
# The joint damping is passive (not clipped by forcerange), so it goes to
# viscous_damping, and the actuator's own damping (kv) stays 0 as in the XML.
STS3215_KP = 13.37
STS3215_KV = 0.0
STS3215_EFFORT_LIMIT = 3.23  # N*m
STS3215_ARMATURE = 0.027
STS3215_FRICTIONLOSS = 0.068
STS3215_DAMPING = 0.56
# Playground USE_MOTOR_SPEED_LIMITS / upstream runtime target-velocity clamp.
# Not modeled in training; the shanpenghui runtime fork has the clamp disabled.
STS3215_MAX_VELOCITY = 5.24  # rad/s

STS3215_ACTUATOR = BuiltinPositionActuatorCfg(
    target_names_expr=JOINT_NAMES,
    stiffness=STS3215_KP,
    damping=STS3215_KV,
    effort_limit=STS3215_EFFORT_LIMIT,
    armature=STS3215_ARMATURE,
    frictionloss=STS3215_FRICTIONLOSS,
    viscous_damping=STS3215_DAMPING,
)

##
# Collisions.
##

# Only the two TPU soles collide (as in Playground). Trunk/legs have no
# collision geometry, so falls are detected by orientation/height terminations.
FEET_COLLISION = CollisionCfg(
    geom_names_expr=FOOT_GEOMS,
    contype=1,
    conaffinity=1,
    condim=3,
    priority=1,
    friction=(0.6,),  # Playground floor friction.
)

##
# Final config.
##

ARTICULATION = EntityArticulationInfoCfg(
    actuators=(STS3215_ACTUATOR,),
    soft_joint_pos_limit_factor=0.95,  # Playground soft_joint_pos_limit_factor.
)

# Target = default + ACTION_SCALE * action  (Playground action_scale).
ACTION_SCALE = 0.25


def get_open_duck_robot_cfg() -> EntityCfg:
    """Fresh EntityCfg each call, so per-task edits never leak between tasks."""
    return EntityCfg(
        init_state=HOME_KEYFRAME,
        collisions=(FEET_COLLISION,),
        spec_fn=get_spec,
        articulation=ARTICULATION,
    )

