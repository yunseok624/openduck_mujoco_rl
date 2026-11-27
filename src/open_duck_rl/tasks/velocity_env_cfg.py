"""Open Duck Mini v2 velocity task (Phase 1: flat ground, no DR by default).

Every term is written out explicitly instead of patching mjlab's
make_velocity_env_cfg(): that factory assumes sensors this MJCF does not have
(imu_lin_vel, root_angmom, terrain scans), and seeing all terms in one file
makes reward tuning (guide Step 4) easier.

Values come from Open_Duck_Playground joystick.py unless noted. mjlab multiplies
every reward by step_dt, exactly like Playground, so weights are comparable.

Two tasks are registered from this file (see tasks/__init__.py):
  stand    Mjlab-Stand-Flat-OpenDuck      guide Step 3: all commands 0
  forward  Mjlab-Velocity-Flat-OpenDuck   guide Step 4: vx in [0, 0.15]
  omni     Mjlab-Velocity-Omni-OpenDuck   forward/back/sideways/turning, trained
                                          from scratch in one go (see OMNI_*)
The later stages widen the command ranges from the CLI and resume the
previous run. mjlab parses tuples as Python literals, so quote them:
  --env.commands.twist.ranges.lin-vel-y "(-0.2, 0.2)"
COMMAND_STAGES below holds the ranges for every stage (check_env.py and the
tests use them; pass the same values on the CLI, see README).
"""

import math
from dataclasses import replace
from typing import Literal

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    ObjRef,
    RingPatternCfg,
    TerrainHeightSensorCfg,
)
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from open_duck_rl.robot import constants as C
from open_duck_rl.tasks import mdp

##
# Switches.
##

# Phase 2 master switch. Off for Phase 1 (guide Step 2-5). Turn it on, then
# enable the DR_* items one at a time and retrain (guide Step 6).
ENABLE_DR = False
DR_ACTUATOR_DELAY = True  # action delay 0-2 control steps (Playground action_max_delay=3, exclusive)
DR_IMU_DELAY = True  # gyro/gravity delay 0-2 control steps
DR_OBS_NOISE = True  # per-term noise below (enable_corruption)
DR_FRICTION_MASS_COM_KP = True  # Playground randomize.py ranges
DR_PUSH = True  # random base velocity kicks
# Backlash and a BAM actuator model are not wired in yet (guide Step 6.1/6.6).

# Guide Step 4 "bunny hop" fix: add a gait clock to the actor obs plus a reward
# for alternating foot contacts. Changes the obs layout -> runtime must match.
USE_GAIT_PHASE = True
# Clock from openduck_v2_ws straight_v6 (same robot): 0.54 s cycle, each foot on
# the ground 58 % of it -> ~16 % double support. Swing 0.23 s sits inside the
# feet_air_time window [0.1, 0.3] s.
GAIT_PERIOD = 0.54  # s
GAIT_DUTY = 0.58

##
# Timing (Playground: sim_dt=0.002, ctrl_dt=0.02).
##

SIM_DT = 0.002
DECIMATION = 10  # -> 50 Hz policy
EPISODE_LENGTH_S = 20.0
# Training only: also end episodes at random times (mean 10 s) so envs do not
# all restart together. See mdp.random_truncation for why. 0 disables.
RANDOM_RESET_MEAN_S = 10.0

##
# Commands.
##

# (lin_vel_x, lin_vel_y, ang_vel_z) ranges per stage. "full" = Playground.
# Pure RL struggles to learn every direction at once, so widen step by step.
Stage = Literal["stand", "forward", "lateral", "full", "omni"]
COMMAND_STAGES: dict[str, tuple[tuple[float, float], ...]] = {
    "stand": ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
    "forward": ((0.0, 0.15), (0.0, 0.0), (0.0, 0.0)),
    "lateral": ((-0.15, 0.15), (-0.2, 0.2), (0.0, 0.0)),
    "full": ((-0.15, 0.15), (-0.2, 0.2), (-1.0, 1.0)),
    # All directions at once, from scratch (microduck_rl recipe: fixed ranges,
    # no widening curriculum). vy 0.15 and the rewards below differ from "full".
    "omni": ((-0.15, 0.15), (-0.15, 0.15), (-1.0, 1.0)),
}

# Below this |v_xy| + |w_z| the command counts as "stand still".
MOVE_THRESHOLD = 0.02

FEET_SENSOR = "feet_ground_contact"
FOOT_HEIGHT_SENSOR = "foot_height_scan"

# Swing foot height: positive Gaussian on sole height (openduck_v2_ws style).
# std 1 cm: a foot on the ground scores exp(-4) ~ 0.02, 1 cm short ~ 0.37.
# Mean over two feet, so the step maximum is ~0.5 * weight while one foot swings.
FOOT_HEIGHT_TARGET = 0.02
FOOT_HEIGHT_STD = 0.01
FOOT_HEIGHT_WEIGHT = 1.5
# omni stage only: 0.020 -> 0.015. Runs 2026-11-27_00-56-45 (feet_distance 0.15) and
# 04-04-50 lift the swing foot ~20 mm and 88-92 % of that comes from tilting the whole
# trunk toward the stance foot (~5.8 deg, trunk roll 12-13 deg p-p; the knees barely move:
# HOME knee 78 deg, soft limit 85.5 deg). upright 2 -> 4 (run 2026-11-27_07-16-52) cut the
# roll only to 8-9 deg and the gait fell apart: 2.5-3 Hz short steps, clock rewards
# ignored, knees at the soft limit 30-57 % of the time, fore-aft stagger doubled, so the
# lift is what forces the roll. A 15 mm target asks for ~3/4 of the lift.
OMNI_FOOT_HEIGHT_TARGET = 0.015

# Minimum lateral foot spacing (sole sites, yaw trunk frame). HOME is ~181 mm;
# 1 cm of free margin, then ((0.17 - d) / 0.02)^2: 1 cm short -> 0.25,
# 3 cm short -> 2.25 (about the tracking weight), capped at 16.
# Raised 0.15 -> 0.17 after the symmetry run (09-08-10): walking spacing was
# 153 mm, which put both soles on their outer edges (+8..9 deg).
FEET_MIN_DISTANCE = 0.17
FEET_DISTANCE_SCALE = 0.02
FEET_DISTANCE_WEIGHT = -1.0
# omni stage only: 0.17 -> 0.15. Run 2026-11-25_04-04-50 kept the feet >= 170 mm apart
# and shifted its weight by rolling the trunk 12-13 deg p-p (upright is its largest
# walking cost, -0.20..-0.26 /s); the microduck-set run (no feet_distance) shifted it
# with hip_roll at 149-190 mm spacing and a 2.5 deg trunk roll. 0.15 is the spacing of
# the symmetry run (153 mm) that stood on the sole edges (+8..9 deg); feet_flat -10
# now prices that, so the wall is relaxed by 2 cm and the other terms stay as they were.
OMNI_FEET_MIN_DISTANCE = 0.15

# Terminate when the trunk tilts past this (Isaac open-duck-isaac-lab /
# openduck_v2_ws: max_root_angle 0.75 rad ~ 43 deg). Was 60 deg.
FALL_ANGLE_DEG = 43.0

# action_rate_l2 weight curriculum (microduck_rl recipe): weak while the gait
# bootstraps (a strong smoothness tax makes "do nothing" win), then tighter.
# Stages are (iteration, weight); converted to env steps with NUM_STEPS_PER_ENV
# (rl_cfg.py num_steps_per_env). Step function, no interpolation.
NUM_STEPS_PER_ENV = 24
ACTION_RATE_STAGES = (
    (0, -0.1),
    (500, -0.2),
    (750, -0.4),
    (1000, -0.6),
    (1250, -0.8),
    (1500, -1.0),
)

# Trunk level shaping (ported from MicroDuck).
UPRIGHT_WEIGHT = 2.0
UPRIGHT_STD_SQ = 0.05

##
# "omni" stage only (forward/lateral/full keep the rewards above unchanged).
##

# Fraction of envs that get "lin = 0, |wz| in [0.4, 1] * max" on every resample.
# Uniform sampling gives ~2 % spin-on-the-spot, which never trains (microduck_rl).
OMNI_TURN_IN_PLACE_FRACTION = 0.15

# Linear tracking on a 0.4 s low-pass filtered velocity (openduck_v2_ws). The
# +-0.1 m/s free lateral band of track_lin_vel_xy is gone: it let the policy
# ignore a sidestep command. Filtering keeps the stride sway (~0.09 m/s std)
# from being punished; std 0.07 also tightens the loose low-speed tracking
# (vx 0.03 walked at 0.037).
OMNI_TRACK_LIN_STD = 0.07
OMNI_TRACK_LIN_TAU = 0.4
# Yaw tracking std. 0.1 gives no gradient at |wz - wz_cmd| > 0.3 rad/s, which
# is nearly all of the range when learning to turn from scratch (microduck: 0.71).
OMNI_TRACK_ANG_STD = 0.25

# Leg pose as a Gaussian (microduck_rl variable_posture) instead of the hip L1
# penalty, which charged the hip_roll a sidestep needs and the hip_yaw a turn
# needs. exp(-mean(err^2 / std^2)) over the 10 leg joints; std is tight when the
# command is ~0 and wide when walking.
# Covers hip_pitch / knee / ankle too: omni run 2026-11-24_01-44-42 only held the
# hip yaw/roll, so walking backward or sideways straightened the legs (knee 41 /
# 35 deg vs HOME 78 deg, base 193 mm vs 154 mm). On that run's actual gait this
# reward is 0.98 standing, 0.65 forward, 0.36 backward 0.1, 0.21 sideways 0.1.
# Walking stds: roll 0.08 (that run swayed hip_roll +-6 deg sideways), ankle 0.35
# (looser than microduck's 0.25: forward gait sits 22 deg off HOME at the ankle).
LEG_POSTURE_WEIGHT = 1.0
LEG_POSTURE_STD_STANDING = {
    r".*hip_yaw.*": 0.1, r".*hip_roll.*": 0.05, r".*hip_pitch.*": 0.15, r".*knee.*": 0.15, r".*ankle.*": 0.1,
}
LEG_POSTURE_STD_WALKING = {
    r".*hip_yaw.*": 0.3, r".*hip_roll.*": 0.08, r".*hip_pitch.*": 0.4, r".*knee.*": 0.4, r".*ankle.*": 0.35,
}
# Constant sole toe-in / toe-out. Run 2026-11-24_04-37-38 walked forward 7 deg
# toed-out (hip_yaw +6.6), sidestepped 8 deg toed-in. An EMA penalty on the
# hip_yaw *joint* (run 06-22-16) only moved it: hip_yaw 6.6 -> 4.1 deg but the
# soles stayed 6.7 deg off (toed-in forward, 4 deg toed-out backward) because
# hip_roll / hip_pitch rotate the foot too. So the EMA is on the sole heading in
# the trunk frame (HOME = 0 for both), updated only while the foot is on the
# ground: a constant stance toe angle is paid, the swing of the heading during a
# step is not, and toeing in during swing cannot cancel a toed-out stance.
# 6.7 deg on both soles costs 0.23 per step.
# Run 2026-11-25_00-50-26 trained this at -1.0 and did not move the toe angle
# (forward -7 deg, backward +8 deg, sidestep stance foot +7..+15 deg; penalty
# 0.24-0.28 per step on those gaits, ~10 % of the velocity-tracking reward), so
# the weight is tripled: forward then costs ~0.7 per step, about the size of
# leg_posture. If that run's toe angle still does not move, the cause is
# something else, not the weight.
FOOT_YAW_BIAS_WEIGHT = -3.0
FOOT_YAW_BIAS_TAU = 1.0  # s

# Stance-sole tilt (sin^2 of the sole normal vs gravity, swing foot free). The
# ankle has no roll axis, so sole roll = trunk roll + hip_roll and nothing in the
# omni rewards looked at it: every direction stood on the OUTER edge of the soles
# (+6 deg stance roll in run 06-22-16; +2 deg in the forward-only run), sidestep
# swing feet were tipped -7 deg (up to -16 deg at vy 0.15). Weight -2.0 fixed
# a 10-13 deg outer edge in the forward-only run (commit c6bcde5); the tilt is
# smaller now (~6 deg -> 0.02/step at -2.0), so -5.0 for a comparable push.
# Run 2026-11-25_00-50-26 at -5.0 cut the cost only ~20 % (stance roll 5-8 deg
# -> 5.3-5.5 deg; 0.05 per step), so it is doubled to -10.0.
FEET_FLAT_WEIGHT = -10.0

# Held fore-aft stagger of the feet (|EMA of x_left - x_right| in metres, tau 1 s).
# Run 2026-11-25_04-04-50 sidestepped with the trailing foot 31-37 mm behind the
# trunk origin and the leading foot at 16 mm (standing: both -26 mm), a 16-17 mm
# stagger at vy 0.1 / 24 mm at 0.15 (E: 32 / 53 mm; F: reversed, -43 mm), and the
# trailing leg moved 2.4x the knee range of the leading one. Measured on that gait
# the EMA is 0.8 mm standing, 1.5-1.8 forward / backward (the feet swap, so it is
# free), 3 turning, 16-17 / 24 sidestepping and 32 on the (0.1, 0.1) diagonal, which
# is also pulled in. -10 on metres: 20 mm costs 0.2 per step (foot_yaw_bias, -3, is
# 0.1-0.35). The calibration was measured in the full trunk frame, the reward uses
# the yaw-only frame (trunk pitch is small), so expect small differences.
# Implemented and tested but switched OFF in the omni stage (OMNI_FOOT_X_BIAS): the
# reward-budget analysis of run 04-04-50 ranked the trunk roll (upright, -0.20..-0.26 /s)
# as the largest walking cost, so the feet_distance wall is tested first; the sidestep
# asymmetry may change with it. Set True to train with the term.
FOOT_X_BIAS_WEIGHT = -10.0
FOOT_X_BIAS_TAU = 1.0  # s
OMNI_FOOT_X_BIAS = False

# Joint limits and leg motion. Run 2026-11-25_01-40-21 (sole weights -3 / -10)
# sidestepped with a 2.8-3.1 Hz short step: the leading knee sat at 89 of 90 deg
# (65-79 % of frames within 5 % of the hard limit, min margin 0.0-0.6 %) while the
# trailing leg swung through a large, fast, irregular motion (joint direction
# changes 5.4 /s per joint vs 3.6 /s in the previous run). The limit term was
# -1.0 on the excess over the soft limit (0.95 x 90 = 85.5 deg), which is
# 0.06 rad at 89 deg -> 0.06 per step, so the policy did not feel it; -10.0
# makes the same 89 deg cost 0.6 per step.
# The joint-acceleration penalty (sum of qacc^2 over the 10 leg joints) averages
# 1300-3000 on the walking gaits of the last two runs, median ~1000-2500 and
# p95 3300-7500 (stand ~0). -1e-4 puts the mean at 0.13-0.30 per step, about the
# action_rate cost (0.15), so it regularises the motion without competing with
# tracking (2.5). It does not separate the two older gaits (leg qacc^2 about the
# same in both), so the effect was an expectation; the run trained with both terms
# (2026-11-25_04-04-50) confirmed it: sidestep knee max 83 deg (was 89-90), leg
# qacc^2 mean 440-840 (was 1300-3100), trailing swing-foot pitch range -1..+1.5 deg
# (was -9..-0.2), joint direction changes 14 /s (was 22-25), regular 1.87 Hz steps.
# Cost: vy 0.15 reaches only 0.12 and sidestep commands |vy| <= 0.05 are not followed
# from standing still (a start-up problem, not a reward optimum: the same command is
# followed once the robot already walks, and in the randomised training reset); the trailing swing foot rolls up to 12-16 deg to the side
# opposite the stance tilt (stance is +5 deg outer edge, swing -8 mean).
OMNI_JOINT_POS_LIMITS_WEIGHT = -10.0
OMNI_JOINT_ACC_WEIGHT = -1e-4
# Smallest forced spin-in-place |wz| as a fraction of the max. 0.4 meant wz < 0.4
# was never trained standing still: wz 0.05 / 0.1 gave no rotation, 0.15 half.
OMNI_TURN_IN_PLACE_MIN_FRAC = 0.1


def make_open_duck_env_cfg(
    stage: Stage = "forward",
    play: bool = False,
    enable_dr: bool | None = None,
) -> ManagerBasedRlEnvCfg:
    dr_on = ENABLE_DR if enable_dr is None else enable_dr

    ##
    # Robot and sensors.
    ##

    robot_cfg = C.get_open_duck_robot_cfg()
    if dr_on and DR_ACTUATOR_DELAY:
        # mjlab actuator delay is in physics steps: 0-20 physics = 0-2 control
        # steps, resampled once per control step.
        assert robot_cfg.articulation is not None
        robot_cfg.articulation = replace(
            robot_cfg.articulation,
            actuators=(
                replace(
                    C.STS3215_ACTUATOR,
                    delay_min_lag=0,
                    delay_max_lag=2 * DECIMATION,
                    delay_update_period=DECIMATION,
                ),
            ),
        )

    feet_contact = ContactSensorCfg(
        name=FEET_SENSOR,
        # Primaries resolve in model order: left sole, then right sole.
        primary=ContactMatch(mode="geom", pattern=C.FOOT_GEOMS, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )

    # Height of each sole site above the floor (ray down from the site). Sites sit
    # on the sole, so this is ~0 in stance. Reward-only: not an observation, so
    # the runtime obs contract is unchanged.
    foot_height_scan = TerrainHeightSensorCfg(
        name=FOOT_HEIGHT_SENSOR,
        frame=tuple(ObjRef(type="site", name=n, entity="robot") for n in C.FOOT_SITES),
        pattern=RingPatternCfg.single_ring(radius=0.04, num_samples=2),
        ray_alignment="yaw",
        max_distance=1.0,
        exclude_parent_body=True,
        include_geom_groups=(0,),
        debug_vis=False,
    )

    ##
    # Observations.
    ##

    imu_delay = (
        dict(delay_min_lag=0, delay_max_lag=2, delay_update_period=1)
        if dr_on and DR_IMU_DELAY
        else {}
    )
    # Actor = what the real robot can measure. No base linear velocity.
    # ORDER IS THE RUNTIME CONTRACT (tests/test_obs_layout.py).
    actor_terms = {
        "base_ang_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={"sensor_name": C.GYRO_SENSOR},
            noise=Unoise(n_min=-0.1, n_max=0.1),  # Playground gyro=0.1
            **imu_delay,
        ),
        "projected_gravity": ObservationTermCfg(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
            **imu_delay,
        ),
        "joint_pos": ObservationTermCfg(
            func=mdp.joint_pos_rel,
            params={"biased": True},  # Sees encoder_bias when DR is on.
            noise=Unoise(n_min=-0.03, n_max=0.03),  # Playground hip_pos=0.03
        ),
        "joint_vel": ObservationTermCfg(
            func=mdp.joint_vel_rel,
            noise=Unoise(n_min=-1.5, n_max=1.5),
        ),
        "actions": ObservationTermCfg(func=mdp.last_action),
        "command": ObservationTermCfg(
            func=mdp.generated_commands,
            params={"command_name": "twist"},
        ),
    }
    if USE_GAIT_PHASE:
        actor_terms["gait_phase"] = ObservationTermCfg(
            func=mdp.gait_phase, params={"period": GAIT_PERIOD}
        )

    # Critic = actor (noise-free) + privileged state that only sim knows.
    critic_terms = {
        **actor_terms,
        "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel),
        "base_lin_vel": ObservationTermCfg(func=mdp.base_lin_vel),
        "foot_contact": ObservationTermCfg(
            func=mdp.foot_contact, params={"sensor_name": FEET_SENSOR}
        ),
        "foot_air_time": ObservationTermCfg(
            func=mdp.foot_air_time, params={"sensor_name": FEET_SENSOR}
        ),
    }
    for name in ("base_ang_vel", "projected_gravity"):
        critic_terms[name] = replace(
            critic_terms[name], delay_min_lag=0, delay_max_lag=0
        )

    observations = {
        "actor": ObservationGroupCfg(
            terms=actor_terms,
            concatenate_terms=True,
            enable_corruption=dr_on and DR_OBS_NOISE and not play,
        ),
        "critic": ObservationGroupCfg(
            terms=critic_terms,
            concatenate_terms=True,
            enable_corruption=False,
        ),
    }

    ##
    # Actions: target = HOME + 0.25 * a, 14 joints, 50 Hz.
    ##

    actions = {
        "joint_pos": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=(".*",),
            scale=C.ACTION_SCALE,
            use_default_offset=True,
        )
    }

    ##
    # Commands. Head commands are fixed to 0: the head joints are actuated by
    # the policy and held at HOME by joint_deviation_head.
    ##

    vx, vy, wz = COMMAND_STAGES[stage]
    ranges = UniformVelocityCommandCfg.Ranges(lin_vel_x=vx, lin_vel_y=vy, ang_vel_z=wz)
    rel_standing = 1.0 if stage == "stand" else 0.1  # Playground: 10% zero commands.

    command_kwargs = dict(
        entity_name="robot",
        resampling_time_range=(5.0, 10.0),  # Playground resamples every 500 steps (10 s)
        rel_standing_envs=rel_standing,
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=True,
        ranges=ranges,
        viz=UniformVelocityCommandCfg.VizCfg(z_offset=0.3, scale=1.0),
    )
    if stage == "omni":
        commands = {
            "twist": mdp.TurnInPlaceVelocityCommandCfg(
                rel_turn_in_place_envs=OMNI_TURN_IN_PLACE_FRACTION,
                turn_in_place_min_frac=OMNI_TURN_IN_PLACE_MIN_FRAC,
                **command_kwargs
            )
        }
    else:
        commands = {"twist": UniformVelocityCommandCfg(**command_kwargs)}

    ##
    # Events.
    ##

    events: dict[str, EventTermCfg] = {
        "reset_base": EventTermCfg(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                # Playground: xy +-0.05, yaw +-pi.
                "pose_range": {
                    "x": (-0.05, 0.05),
                    "y": (-0.05, 0.05),
                    "z": (0.0, 0.01),
                    "yaw": (-math.pi, math.pi),
                },
                "velocity_range": {},
            },
        ),
        "reset_robot_joints": EventTermCfg(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (-0.05, 0.05),
                "velocity_range": (0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
            },
        ),
    }

    if USE_GAIT_PHASE and not play:
        # Random clock start per episode so neither foot always steps first.
        # Not a DR item: it removes a left/right bias, so it is on without DR.
        # Play/sim2sim/runtime keep offset 0.
        events["gait_phase_offset"] = EventTermCfg(
            func=mdp.randomize_gait_phase_offset, mode="reset", params={}
        )

    if dr_on and DR_FRICTION_MASS_COM_KP:
        # Ranges from Open_Duck_Playground/playground/common/randomize.py.
        events["foot_friction"] = EventTermCfg(
            mode="startup",
            func=dr.geom_friction,
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=C.FOOT_GEOMS),
                "operation": "abs",
                "ranges": (0.5, 1.0),
                "shared_random": True,
            },
        )
        events["joint_friction"] = EventTermCfg(
            mode="startup",
            func=dr.joint_friction,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=C.JOINT_NAMES),
                "operation": "scale",
                "ranges": (0.9, 1.1),
            },
        )
        events["joint_armature"] = EventTermCfg(
            mode="startup",
            func=dr.joint_armature,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=C.JOINT_NAMES),
                "operation": "scale",
                "ranges": (1.0, 1.05),
            },
        )
        events["link_mass"] = EventTermCfg(
            mode="startup",
            func=dr.body_mass,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=(".*",)),
                "operation": "scale",
                "ranges": (0.9, 1.1),
            },
        )
        events["torso_com"] = EventTermCfg(
            mode="startup",
            func=dr.body_com_offset,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=(C.TORSO_BODY,)),
                "operation": "add",
                "ranges": {0: (-0.05, 0.05), 1: (-0.05, 0.05), 2: (-0.05, 0.05)},
            },
        )
        events["encoder_bias"] = EventTermCfg(
            mode="startup",
            func=dr.encoder_bias,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=C.JOINT_NAMES),
                "bias_range": (-0.03, 0.03),  # Playground qpos0 jitter
            },
        )
        events["kp"] = EventTermCfg(
            mode="startup",
            func=dr.pd_gains,
            params={
                "asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)),
                "kp_range": (0.9, 1.1),
                "kd_range": (1.0, 1.0),
                "operation": "scale",
            },
        )

    if dr_on and DR_PUSH and not play:
        events["push_robot"] = EventTermCfg(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(5.0, 10.0),  # Playground push interval
            # Playground pushes 0.1-1.0 m/s. Start gentler; raise to 1.0 later.
            params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
        )

    ##
    # Rewards (guide Step 2 table). Final reward = sum(weight * value) * step_dt.
    ##

    hip_cfg = SceneEntityCfg("robot", joint_names=(r".*_hip_yaw", r".*_hip_roll"))
    head_cfg = SceneEntityCfg("robot", joint_names=C.HEAD_JOINTS)

    rewards = {
        # Task.
        "track_lin_vel_xy": RewardTermCfg(
            func=mdp.track_lin_vel_xy_exp,
            weight=2.5,
            params={"command_name": "twist", "std": 0.1},
        ),
        "track_ang_vel_z": RewardTermCfg(
            func=mdp.track_ang_vel_z_exp,
            weight=2.0,  # Playground 6.0
            params={"command_name": "twist", "std": 0.1},
        ),
        # Too large -> the policy just stands (Playground uses 20 alongside imitation).
        "alive": RewardTermCfg(func=mdp.is_alive, weight=1.0),
        # Gait shaping. Anti-foot-drag.
        "feet_air_time": RewardTermCfg(
            func=mdp.feet_air_time,
            weight=0.5,
            params={
                "sensor_name": FEET_SENSOR,
                "threshold_min": 0.1,
                "threshold_max": 0.3,
                "command_name": "twist",
                # mjlab default is 0.5 m/s, which would never fire at 0.15 m/s.
                "command_threshold": MOVE_THRESHOLD,
            },
        ),
        "feet_slip": RewardTermCfg(
            func=mdp.feet_slip,
            weight=-0.1,
            params={
                "sensor_name": FEET_SENSOR,
                "command_name": "twist",
                "command_threshold": MOVE_THRESHOLD,
                "asset_cfg": SceneEntityCfg("robot", site_names=C.FOOT_SITES),
            },
        ),
        # Swing foot height: Gaussian on sole height of swing feet (swing = gait
        # clock when USE_GAIT_PHASE, else actual air). Replaces mjlab
        # feet_clearance / feet_swing_height, which were too small to matter.
        "foot_height": RewardTermCfg(
            func=mdp.feet_swing_height_exp,
            weight=FOOT_HEIGHT_WEIGHT,
            params={
                "height_sensor_name": FOOT_HEIGHT_SENSOR,
                "target_height": FOOT_HEIGHT_TARGET,
                "std": FOOT_HEIGHT_STD,
                "command_name": "twist",
                "command_threshold": MOVE_THRESHOLD,
                "sensor_name": FEET_SENSOR,
                "period": GAIT_PERIOD if USE_GAIT_PHASE else None,
                "duty": GAIT_DUTY,
            },
        ),
        # Keep the feet apart: the gait clock + foot height run pulled them under
        # the trunk (181 -> 83 mm) and stood on the sole edges.
        "feet_distance": RewardTermCfg(
            func=mdp.feet_too_close,
            weight=FEET_DISTANCE_WEIGHT,
            params={
                "min_distance": FEET_MIN_DISTANCE,
                "scale": FEET_DISTANCE_SCALE,
                "asset_cfg": SceneEntityCfg("robot", site_names=C.FOOT_SITES),
            },
        ),
        # Base stability.
        # Trunk level: Gaussian reward (MicroDuck recipe). A 4 deg lean cost only
        # ~0.01/step under flat_orientation_l2 -- effectively free; this costs
        # ~0.19/step at 4 deg. Added to cut the left-right trunk sway (trunk roll
        # p-p 11.8 deg at vx 0.1 in run 2026-11-20_08-06-00).
        "upright": RewardTermCfg(
            func=mdp.upright,
            weight=UPRIGHT_WEIGHT,
            params={
                "std": math.sqrt(UPRIGHT_STD_SQ),
                "asset_cfg": SceneEntityCfg("robot", body_names=(C.TORSO_BODY,)),
            },
        ),
        "lin_vel_z_l2": RewardTermCfg(func=mdp.lin_vel_z_l2, weight=-2.0),
        "ang_vel_xy_l2": RewardTermCfg(func=mdp.ang_vel_xy_l2, weight=-0.05),
        # Smoothness / effort.
        # Stage-0 value; the "action_rate_weight" curriculum ramps it (ACTION_RATE_STAGES).
        "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=ACTION_RATE_STAGES[0][1]),
        "torques_l2": RewardTermCfg(func=mdp.joint_torques_l2, weight=-1e-3),
        # Posture.
        "joint_deviation_hip": RewardTermCfg(
            func=mdp.joint_deviation_l1, weight=-1.0, params={"asset_cfg": hip_cfg}
        ),
        "joint_deviation_head": RewardTermCfg(
            func=mdp.joint_deviation_l1, weight=-0.5, params={"asset_cfg": head_cfg}
        ),
        "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0),
        # Zero command -> hold HOME and stop moving (Playground stand_still=-0.2).
        "stand_still": RewardTermCfg(
            func=mdp.stand_still,
            weight=-0.2,
            params={"command_name": "twist", "command_threshold": MOVE_THRESHOLD},
        ),
    }
    if USE_GAIT_PHASE:
        rewards["feet_phase"] = RewardTermCfg(
            func=mdp.feet_contact_phase_match,
            weight=0.5,
            params={
                "sensor_name": FEET_SENSOR,
                "period": GAIT_PERIOD,
                "duty": GAIT_DUTY,
                "command_name": "twist",
                "command_threshold": MOVE_THRESHOLD,
            },
        )

    if stage == "omni":
        rewards["track_lin_vel_xy"] = RewardTermCfg(
            func=mdp.track_lin_vel_xy_filtered,
            weight=2.5,
            params={"command_name": "twist", "std": OMNI_TRACK_LIN_STD, "tau": OMNI_TRACK_LIN_TAU},
        )
        rewards["track_ang_vel_z"].params["std"] = OMNI_TRACK_ANG_STD
        del rewards["joint_deviation_hip"]
        rewards["leg_posture"] = RewardTermCfg(
            func=mdp.variable_posture,
            weight=LEG_POSTURE_WEIGHT,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=C.LEFT_LEG_JOINTS + C.RIGHT_LEG_JOINTS),
                "command_name": "twist",
                "std_standing": LEG_POSTURE_STD_STANDING,
                "std_walking": LEG_POSTURE_STD_WALKING,
                "std_running": LEG_POSTURE_STD_WALKING,
                "walking_threshold": MOVE_THRESHOLD,
                "running_threshold": 1e6,  # one walking regime
            },
        )
        rewards["foot_yaw_bias"] = RewardTermCfg(
            func=mdp.foot_yaw_bias_l1,
            weight=FOOT_YAW_BIAS_WEIGHT,
            params={
                "sensor_name": FEET_SENSOR,
                "asset_cfg": SceneEntityCfg("robot", site_names=C.FOOT_SITES),
                "tau": FOOT_YAW_BIAS_TAU,
            },
        )
        rewards["feet_distance"].params["min_distance"] = OMNI_FEET_MIN_DISTANCE
        rewards["foot_height"].params["target_height"] = OMNI_FOOT_HEIGHT_TARGET
        if OMNI_FOOT_X_BIAS:
            rewards["foot_x_bias"] = RewardTermCfg(
                func=mdp.foot_x_bias_l1,
                weight=FOOT_X_BIAS_WEIGHT,
                params={
                    "asset_cfg": SceneEntityCfg("robot", site_names=C.FOOT_SITES),
                    "tau": FOOT_X_BIAS_TAU,
                },
            )
        rewards["feet_flat"] = RewardTermCfg(
            func=mdp.feet_flat_penalty,
            weight=FEET_FLAT_WEIGHT,
            params={
                "sensor_name": FEET_SENSOR,
                "asset_cfg": SceneEntityCfg("robot", site_names=C.FOOT_SITES),
            },
        )
        rewards["joint_pos_limits"].weight = OMNI_JOINT_POS_LIMITS_WEIGHT
        rewards["joint_acc"] = RewardTermCfg(
            func=mdp.joint_acc_l2,
            weight=OMNI_JOINT_ACC_WEIGHT,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=C.LEFT_LEG_JOINTS + C.RIGHT_LEG_JOINTS)},
        )

    ##
    # Terminations. Only the soles collide, so a fall shows up as tilt or the
    # (collision-free) trunk sinking. HOME base height is ~0.16 m.
    ##

    terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "fell_over": TerminationTermCfg(
            func=mdp.bad_orientation, params={"limit_angle": math.radians(FALL_ANGLE_DEG)}
        ),
        "base_too_low": TerminationTermCfg(
            func=mdp.root_height_below_minimum, params={"minimum_height": 0.08}
        ),
        "nan": TerminationTermCfg(func=mdp.nan_detection),
    }
    if RANDOM_RESET_MEAN_S > 0 and not play:
        terminations["random_reset"] = TerminationTermCfg(
            func=mdp.random_truncation,
            params={"mean_episode_s": RANDOM_RESET_MEAN_S},
            time_out=True,
        )

    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={"robot": robot_cfg},
            sensors=(feet_contact, foot_height_scan),
            num_envs=1,
            extent=1.0,
        ),
        observations=observations,
        actions=actions,
        commands=commands,
        events=events,
        rewards=rewards,
        terminations=terminations,
        curriculum={
            "action_rate_weight": CurriculumTermCfg(
                func=mdp.reward_weight,
                params={
                    "reward_name": "action_rate_l2",
                    "weight_stages": [
                        {"step": it * NUM_STEPS_PER_ENV, "weight": w} for it, w in ACTION_RATE_STAGES
                    ],
                },
            )
        },
        metrics={
            "mean_action_acc": MetricsTermCfg(func=mdp.mean_action_acc),
        },
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name=C.TORSO_BODY,
            distance=1.0,
            elevation=-10.0,
            azimuth=90.0,
        ),
        sim=SimulationCfg(
            njmax=300,
            mujoco=MujocoCfg(timestep=SIM_DT, iterations=10, ls_iterations=20),
        ),
        decimation=DECIMATION,
        episode_length_s=EPISODE_LENGTH_S,
    )

    if play:
        cfg.episode_length_s = int(1e9)  # Effectively infinite.
        cfg.terminations.pop("time_out", None)

    return cfg
