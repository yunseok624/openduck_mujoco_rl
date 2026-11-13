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
USE_GAIT_PHASE = False
GAIT_PERIOD = 0.5  # s. Tunable; Playground's reference period is inside its pickle.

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
Stage = Literal["stand", "forward", "lateral", "full"]
COMMAND_STAGES: dict[str, tuple[tuple[float, float], ...]] = {
    "stand": ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
    "forward": ((0.0, 0.15), (0.0, 0.0), (0.0, 0.0)),
    "lateral": ((-0.15, 0.15), (-0.2, 0.2), (0.0, 0.0)),
    "full": ((-0.15, 0.15), (-0.2, 0.2), (-1.0, 1.0)),
}

# Below this |v_xy| + |w_z| the command counts as "stand still".
MOVE_THRESHOLD = 0.02

FEET_SENSOR = "feet_ground_contact"
FOOT_HEIGHT_SENSOR = "foot_height_scan"

# Trunk-level and sole-flatness shaping (ported from MicroDuck, see PROJECT_LOG).
UPRIGHT_WEIGHT = 2.0
UPRIGHT_STD_SQ = 0.05
FEET_FLAT_WEIGHT = -2.0  # cost = sum_stance sin^2(sole tilt); ~0.06 at 10 deg/foot
HIP_ROLL_WEIGHT = -1.0  # L1 on hip_roll deviation; 11 deg (0.19 rad) costs ~0.38/step over 2 legs
# Swing foot height. MicroDuck: 2 cm with weights -2.0 / -0.25 (mjlab defaults). Measured
# OpenDuck lift at vx=0.1: 13-14 mm (hip_roll split run), 19-27 mm (older run).
FOOT_CLEARANCE_TARGET = 0.02
FOOT_CLEARANCE_WEIGHT = -2.0
FOOT_SWING_HEIGHT_WEIGHT = -0.25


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

    commands = {
        "twist": UniformVelocityCommandCfg(
            entity_name="robot",
            resampling_time_range=(5.0, 10.0),  # Playground resamples every 500 steps (10 s)
            rel_standing_envs=rel_standing,
            rel_heading_envs=0.0,
            heading_command=False,
            debug_vis=True,
            ranges=ranges,
            viz=UniformVelocityCommandCfg.VizCfg(z_offset=0.3, scale=1.0),
        )
    }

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

    hip_yaw_cfg = SceneEntityCfg("robot", joint_names=(r".*_hip_yaw",))
    hip_roll_cfg = SceneEntityCfg("robot", joint_names=(r".*_hip_roll",))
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
            # 3.0 failed: reward only checks the command, not motion, so the policy
            # marched in place (50 mm lift, 0.06 m/s at 0.10 cmd, yaw tracking lost).
            weight=1.5,
            params={
                "sensor_name": FEET_SENSOR,
                # Reward is +1 per step while a foot's air time is in [min, max], so
                # weight (not min) is what rewards longer swings. min 0.15 (8 steps)
                # was never reached early: zero signal, policy vibrated forward
                # with air_time_mean < 0.05 s at 2000 iter.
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
        # Swing foot height (MicroDuck recipe). clearance: |height - target| x foot
        # speed, so only a moving foot is judged. swing_height: peak height at each
        # landing vs target. Neither needs the foot to move forward.
        "foot_clearance": RewardTermCfg(
            func=mdp.feet_clearance,
            weight=FOOT_CLEARANCE_WEIGHT,
            params={
                "target_height": FOOT_CLEARANCE_TARGET,
                "height_sensor_name": FOOT_HEIGHT_SENSOR,
                "command_name": "twist",
                "command_threshold": MOVE_THRESHOLD,
                "asset_cfg": SceneEntityCfg("robot", site_names=C.FOOT_SITES),
            },
        ),
        "foot_swing_height": RewardTermCfg(
            func=mdp.feet_swing_height,
            weight=FOOT_SWING_HEIGHT_WEIGHT,
            params={
                "sensor_name": FEET_SENSOR,
                "height_sensor_name": FOOT_HEIGHT_SENSOR,
                "target_height": FOOT_CLEARANCE_TARGET,
                "command_name": "twist",
                "command_threshold": MOVE_THRESHOLD,
            },
        ),
        # Base stability.
        # Trunk level: Gaussian reward (MicroDuck recipe). A 4 deg lean cost only
        # ~0.01/step under flat_orientation_l2 -- effectively free; this costs
        # ~0.19/step at 4 deg. Left foot roll 10 deg was 5.3 deg of trunk roll.
        "upright": RewardTermCfg(
            func=mdp.upright,
            weight=UPRIGHT_WEIGHT,
            params={
                "std": math.sqrt(UPRIGHT_STD_SQ),
                "asset_cfg": SceneEntityCfg("robot", body_names=(C.TORSO_BODY,)),
            },
        ),
        # Stance soles flat on the ground (gated on contact; swing foot is free).
        "feet_flat": RewardTermCfg(
            func=mdp.feet_flat_penalty,
            weight=FEET_FLAT_WEIGHT,
            params={
                "sensor_name": FEET_SENSOR,
                "asset_cfg": SceneEntityCfg("robot", site_names=C.FOOT_SITES),
            },
        ),
        "lin_vel_z_l2": RewardTermCfg(func=mdp.lin_vel_z_l2, weight=-2.0),
        "ang_vel_xy_l2": RewardTermCfg(func=mdp.ang_vel_xy_l2, weight=-0.05),
        # Smoothness / effort.
        "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.1),
        "torques_l2": RewardTermCfg(func=mdp.joint_torques_l2, weight=-1e-3),
        # Posture.
        "joint_deviation_hip_yaw": RewardTermCfg(
            func=mdp.joint_deviation_l1, weight=-0.2, params={"asset_cfg": hip_yaw_cfg}
        ),
        # Split from yaw: with no ankle roll, the policy brought the feet together
        # by +-11 deg of hip_roll to stay over the stance foot (soles 13 deg on
        # the outer edge, feet 65 mm closer). -0.2 was cheaper than the gait gain.
        "joint_deviation_hip_roll": RewardTermCfg(
            func=mdp.joint_deviation_l1,
            weight=HIP_ROLL_WEIGHT,
            params={"asset_cfg": hip_roll_cfg},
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
                "command_name": "twist",
                "command_threshold": MOVE_THRESHOLD,
            },
        )

    ##
    # Terminations. Only the soles collide, so a fall shows up as tilt or the
    # (collision-free) trunk sinking. HOME base height is ~0.16 m.
    ##

    terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "fell_over": TerminationTermCfg(
            func=mdp.bad_orientation, params={"limit_angle": math.radians(60.0)}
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
        curriculum={},
        metrics={"mean_action_acc": MetricsTermCfg(func=mdp.mean_action_acc)},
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
