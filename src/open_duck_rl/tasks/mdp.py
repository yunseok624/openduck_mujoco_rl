"""Custom MDP terms for Open Duck Mini v2.

Only terms mjlab does not ship live here. Everything else (tracking, air time,
feet slip, action rate, joint limits, flat orientation, ...) comes from
`mjlab.tasks.velocity.mdp`, which this module re-exports so env cfgs can use a
single `mdp.` namespace.

Formulas ported from Open_Duck_Playground/playground/common/rewards.py (JAX ->
torch) where noted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp import *  # noqa: F401, F403

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.sensor import ContactSensor

_ROBOT = SceneEntityCfg("robot")


def _command_active(env: ManagerBasedRlEnv, command_name: str, threshold: float) -> torch.Tensor:
    """1.0 where |v_xy| + |w_z| of the command exceeds threshold (i.e. "should walk")."""
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None, f"Command '{command_name}' not found."
    total = torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])
    return (total > threshold).float()


##
# Commands.
##


class TurnInPlaceVelocityCommand(UniformVelocityCommand):  # noqa: F405
    """UniformVelocityCommand + an explicit "spin on the spot" bucket.

    A fraction of the envs get lin = 0 and |wz| in [turn_in_place_min_frac, 1] *
    max|wz| on every resample. Independent uniform sampling of (vx, vy, wz)
    almost never gives "lin ~ 0 and |wz| large" (~2 % of samples), so turning
    in place stays untrained (microduck_rl AGENTS.md, 2026-07 audit).
    """

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        p = self.cfg.rel_turn_in_place_envs
        if p <= 0.0:
            return
        r = torch.empty(len(env_ids), device=self.device)
        turn_ids = env_ids[r.uniform_(0.0, 1.0) < p]
        if len(turn_ids) == 0:
            return
        lo, hi = self.cfg.ranges.ang_vel_z
        max_wz = max(abs(lo), abs(hi))
        sign = torch.where(torch.rand(len(turn_ids), device=self.device) < 0.5, -1.0, 1.0)
        mag = torch.empty(len(turn_ids), device=self.device).uniform_(
            self.cfg.turn_in_place_min_frac * max_wz, max_wz
        )
        self.vel_command_b[turn_ids, 0] = 0.0
        self.vel_command_b[turn_ids, 1] = 0.0
        self.vel_command_b[turn_ids, 2] = sign * mag
        # A turn env must not be zeroed by the "standing" bucket.
        self.is_standing_env[turn_ids] = False
        self.vel_command_w[turn_ids] = self.vel_command_b[turn_ids]


@dataclass(kw_only=True)
class TurnInPlaceVelocityCommandCfg(UniformVelocityCommandCfg):  # noqa: F405
    # Fraction of envs commanded to turn in place on each resample (0 = off).
    rel_turn_in_place_envs: float = 0.0
    # Smallest forced |wz| as a fraction of the range maximum.
    turn_in_place_min_frac: float = 0.4

    def build(self, env: ManagerBasedRlEnv) -> TurnInPlaceVelocityCommand:
        return TurnInPlaceVelocityCommand(self, env)


##
# Observations.
##


_GAIT_OFFSET_ATTR = "_open_duck_gait_phase_offset"


def gait_phase_offset(env: ManagerBasedRlEnv) -> torch.Tensor:
    """[B] per-env clock offset in cycles, in [0, 1). Zero until
    randomize_gait_phase_offset has run (play, sim2sim, runtime: offset 0)."""
    off = getattr(env, _GAIT_OFFSET_ATTR, None)
    if off is None or off.shape[0] != env.num_envs:
        off = torch.zeros(env.num_envs, device=env.device)
        setattr(env, _GAIT_OFFSET_ATTR, off)
    return off


def gait_cycle_fraction(env: ManagerBasedRlEnv, period: float) -> torch.Tensor:
    """[B] position in the gait cycle, in [0, 1): t / period + offset."""
    t = env.episode_length_buf.float() * env.step_dt
    return torch.remainder(t / period + gait_phase_offset(env), 1.0)


def gait_phase(env: ManagerBasedRlEnv, period: float) -> torch.Tensor:
    """[sin, cos] of a fixed-period gait clock driven by episode time.

    Runtime must reproduce it exactly:
        t = control_step_index * ctrl_dt   (reset to 0 when the policy starts)
        phase = 2*pi * t / period
    Training adds a random per-episode offset (randomize_gait_phase_offset), so
    the policy has seen every starting phase and the runtime's offset 0 is one
    of them.
    """
    phase = 2.0 * math.pi * gait_cycle_fraction(env, period)
    return torch.stack([torch.sin(phase), torch.cos(phase)], dim=-1)


##
# Events.
##


def randomize_gait_phase_offset(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
    """Reset event: draw a new clock offset in [0, 1) cycles for the reset envs.

    Why: with the clock always starting at phase 0, the duty-0.58 pattern makes
    the RIGHT foot take the first step of every episode. Random truncation
    restarts episodes every ~9 s, so "start walking on the right foot" is a
    constant slice of the data. Both gait-clock runs (2026-11-22_05-56-57,
    07-02-41) stepped more often and shorter with the right foot; the no-clock
    run G did not. A random offset makes the first foot 50/50.
    """
    off = gait_phase_offset(env)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    off[env_ids] = torch.rand(len(env_ids), device=env.device)


##
# Rewards (positive weight).
##


def track_lin_vel_xy_exp(
    env: ManagerBasedRlEnv,
    command_name: str,
    std: float,
    y_tolerance: float = 0.1,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Playground reward_tracking_lin_vel.

    Differs from mjlab's track_linear_velocity on purpose: lateral error inside
    +-y_tolerance is free (a duck gait sways sideways), and base z velocity is
    NOT part of the kernel (lin_vel_z_l2 handles it separately). With std=0.1
    the built-in version would punish the natural sway hard.
    Playground: tracking_sigma=0.01 -> std = sqrt(0.01) = 0.1.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None, f"Command '{command_name}' not found."
    vel = asset.data.root_link_lin_vel_b
    err_x = torch.square(cmd[:, 0] - vel[:, 0])
    err_y = torch.clamp(torch.abs(vel[:, 1] - cmd[:, 1]) - y_tolerance, min=0.0)
    return torch.exp(-(err_x + torch.square(err_y)) / std**2)


def track_ang_vel_z_exp(
    env: ManagerBasedRlEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Playground reward_tracking_ang_vel: yaw rate only (roll/pitch rate is
    penalized separately by ang_vel_xy_l2)."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None, f"Command '{command_name}' not found."
    err = torch.square(cmd[:, 2] - asset.data.root_link_ang_vel_b[:, 2])
    return torch.exp(-err / std**2)


class track_lin_vel_xy_filtered:
    """exp(-|cmd_xy - v_filt|^2 / std^2) on a low-pass filtered base velocity.

    v_filt is a first-order filter of the body-frame xy velocity (time constant
    ``tau``, default 0.4 s as in openduck_v2_ws). A gait sways sideways at the
    step frequency (~1.9 Hz, ~0.09 m/s std in run 2026-11-23_06-55-47); the
    filter passes the stride-average and damps that sway to ~20 %, so the
    tracking error is the average drift, not the wobble. This replaces the
    +-0.1 m/s free lateral band of track_lin_vel_xy, which let the policy
    ignore a sidestep command up to 0.1 m/s.

    Stateful: the filter restarts from rest on every episode reset.
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        tau = float(cfg.params.get("tau", 0.4))
        self.alpha = min(1.0, env.step_dt / tau)
        self.v = torch.zeros(env.num_envs, 2, device=env.device)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            self.v.zero_()
        else:
            self.v[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        command_name: str,
        std: float,
        tau: float = 0.4,
        asset_cfg: SceneEntityCfg = _ROBOT,
    ) -> torch.Tensor:
        del tau  # read in __init__
        asset: Entity = env.scene[asset_cfg.name]
        cmd = env.command_manager.get_command(command_name)
        assert cmd is not None, f"Command '{command_name}' not found."
        self.v += self.alpha * (asset.data.root_link_lin_vel_b[:, :2] - self.v)
        err = torch.sum(torch.square(cmd[:, :2] - self.v), dim=1)
        return torch.exp(-err / std**2)


def desired_stance(env: ManagerBasedRlEnv, period: float, duty: float) -> torch.Tensor:
    """[B, 2] bool: should (left, right) be on the ground at this point of the clock.

    Uses the same clock as gait_phase (gait_cycle_fraction, incl. offset). Left stance is
    frac in [0, duty); right is the same pattern shifted half a period. With
    duty > 0.5 both feet are down for 2 * (duty - 0.5) of the cycle (double
    support); duty = 0.5 is the old strict alternation.
    """
    frac = gait_cycle_fraction(env, period)
    left = frac < duty
    right = torch.remainder(frac + 0.5, 1.0) < duty
    return torch.stack([left, right], dim=-1)


def feet_contact_phase_match(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    period: float,
    command_name: str,
    command_threshold: float = 0.02,
    duty: float = 0.5,
) -> torch.Tensor:
    """Count of feet whose contact state matches the gait clock (0, 1 or 2).

    Desired contacts come from desired_stance(period, duty). This is the
    anti-"bunny hop" term from the guide (Step 4): without it nothing forces the
    feet to alternate. When the command is ~0 both feet should be in stance, so
    standing still also scores 2.
    Assumes the contact sensor's primaries are ordered (left, right).
    """
    sensor: ContactSensor = env.scene[sensor_name]
    assert sensor.data.found is not None
    contact = sensor.data.found > 0  # [B, 2]
    desired = desired_stance(env, period, duty)
    moving = _command_active(env, command_name, command_threshold).bool().unsqueeze(-1)
    desired = torch.where(moving, desired, torch.ones_like(desired))
    return torch.sum((contact == desired).float(), dim=1)


def feet_swing_height_exp(
    env: ManagerBasedRlEnv,
    height_sensor_name: str,
    target_height: float,
    std: float,
    command_name: str,
    command_threshold: float = 0.02,
    sensor_name: str | None = None,
    period: float | None = None,
    duty: float = 0.5,
) -> torch.Tensor:
    """Gaussian reward on sole height for swing feet, mean over the two feet.

    exp(-((h - target) / std)^2) for each foot that should be swinging, 0 for
    stance feet; averaged over both feet, so one foot at target scores 0.5.
    Zero when the command is ~0.

    Which foot is "swinging": with a gait clock (period given) the clock's swing
    phase, as in openduck_v2_ws straight_v6 -- a foot left on the ground during
    its swing phase scores ~0, so dragging is not free. Without a clock, the
    foot's actual air state from the contact sensor.

    Why a positive Gaussian instead of mjlab feet_clearance / feet_swing_height:
    those are measured in metres, so 1 cm of missing lift cost ~0.004 per step
    against 2.5 for velocity tracking (run 2026-11-22_04-17-56 logs: 0.1-0.2 %).
    The policy ignored them and lifted 13-15 mm against a 20 mm target.
    """
    height_sensor = env.scene[height_sensor_name]
    h = height_sensor.data.heights  # [B, 2], sole above floor
    if period is not None:
        swing = ~desired_stance(env, period, duty)
    else:
        assert sensor_name is not None, "need sensor_name when no gait clock is given"
        contact: ContactSensor = env.scene[sensor_name]
        assert contact.data.found is not None
        swing = contact.data.found == 0
    score = torch.exp(-torch.square((h - target_height) / std)) * swing.float()
    moving = _command_active(env, command_name, command_threshold)

    # Log mean sole height of swing feet while moving (replaces the
    # Metrics/peak_height_mean that mjlab's feet_swing_height used to log).
    mask = swing.float() * moving.unsqueeze(-1)
    env.extras.setdefault("log", {})["Metrics/swing_height_mean"] = torch.sum(
        h * mask
    ) / torch.clamp(torch.sum(mask), min=1.0)

    return torch.mean(score, dim=1) * moving


##
# Terminations.
##


def random_truncation(env: ManagerBasedRlEnv, mean_episode_s: float) -> torch.Tensor:
    """End each episode at a random moment, on average every mean_episode_s.

    Register with time_out=True: this is a truncation, not a failure, so PPO
    bootstraps the value and the "don't fall" objective is unchanged.

    Why: once the policy can stand, all envs survive to the same fixed time
    limit and restart together. Between those mass restarts every batch is
    "already standing still" data, PPO forgets how to recover from the
    perturbed reset pose, and falls right after each restart grow (seen in the
    first Stand run: model_200 0/256 falls, model_299 85/256). Random
    truncation keeps restarts spread out, so every batch has fresh starts.
    """
    p = env.step_dt / mean_episode_s
    return torch.rand(env.num_envs, device=env.device) < p


##
# Penalties (negative weight).
##


def lin_vel_z_l2(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Base vertical velocity squared (Playground cost_lin_vel_z)."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_link_lin_vel_b[:, 2])


def ang_vel_xy_l2(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Base roll/pitch rate squared (Playground cost_ang_vel_xy)."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=1)


def feet_flat_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Stance-foot tilt: sum over feet in ground contact of (sole tilt)^2.

    Projects gravity into each foot site frame; the xy part is sin(tilt) of the
    sole away from horizontal (roll and pitch). Zero when the sole is flat. The
    foot sites sit on the sole with +z normal to it (measured: sole is flat
    exactly when the site z axis is vertical), so no offset is needed.

    Gated by that foot's own ground contact: the swing foot may tilt freely.
    An ungated version is minimised by never lifting a foot, which blocks the
    stride (MicroDuck's roller task hit exactly that).

    Why: the ankle has a single pitch axis, so nothing else in the reward sees
    foot roll. The trained policy walked on the outer edge of each sole
    (10 deg left, 13 deg right) with a single point of contact.
    """
    from mjlab.utils.lab_api.math import quat_apply_inverse

    asset: Entity = env.scene[asset_cfg.name]
    contact: ContactSensor = env.scene[sensor_name]
    found = contact.data.found
    assert found is not None
    quats = asset.data.site_quat_w[:, asset_cfg.site_ids, :]  # [B, F, 4]
    # gravity_vec_w may be [3] or [B, 3]; normalise per row (a global norm over
    # all envs shrinks the penalty by num_envs -- caught by test_feet_flat).
    gravity = torch.nn.functional.normalize(
        asset.data.gravity_vec_w.reshape(-1, 3), dim=-1
    ).expand(quats.shape[0], 3)
    per_foot = torch.zeros(quats.shape[:2], device=env.device)
    for i in range(quats.shape[1]):
        g_site = quat_apply_inverse(quats[:, i, :], gravity)
        per_foot[:, i] = torch.sum(torch.square(g_site[:, :2]), dim=1)
    return torch.sum(per_foot * (found > 0).float(), dim=1)


def feet_lateral_distance(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """[B] left-minus-right foot site distance along the trunk's lateral axis (m).

    Uses the yaw-only trunk frame, so trunk roll does not change it. Positive
    when the left foot is on the left. Expects asset_cfg.site_names = (left, right).
    """
    from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

    asset: Entity = env.scene[asset_cfg.name]
    pos = asset.data.site_pos_w[:, asset_cfg.site_ids, :]  # [B, 2, 3]
    delta_w = pos[:, 0, :] - pos[:, 1, :]
    delta_b = quat_apply_inverse(yaw_quat(asset.data.root_link_quat_w), delta_w)
    return delta_b[:, 1]


def feet_too_close(
    env: ManagerBasedRlEnv,
    min_distance: float,
    scale: float,
    max_cost: float = 16.0,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """((min_distance - d) / scale)^2 when the feet are closer than min_distance.

    d = lateral distance between the two sole sites in the yaw-only trunk frame
    (feet_lateral_distance). Zero at or above min_distance. Normalised by
    `scale` so the cost is not lost in metres (the lesson from foot_clearance),
    and capped at max_cost to keep gradients sane. Crossing feet (d < 0) hits
    the cap.

    Why: with the gait clock + foot height reward (run 2026-11-22_05-56-57) the
    policy pulled the feet under the trunk to hold single support without
    leaning against `upright`: spacing 181 -> 83 mm, hip_roll +-15-20 deg, and
    since the ankle has no roll axis the soles stood on their outer edges
    (~20 deg). Nothing in the reward looked at foot spacing.
    """
    d = feet_lateral_distance(env, asset_cfg)
    short = torch.clamp(min_distance - d, min=0.0) / scale
    return torch.clamp(torch.square(short), max=max_cost)


def joint_deviation_l1(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Sum |q - q_default| over the selected joints (e.g. hip yaw/roll, head)."""
    asset: Entity = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    q0 = asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(q - q0), dim=1)


class foot_yaw_bias_l1:
    """Cost (>= 0 -> NEGATIVE weight): sum over feet of |EMA_tau(stance sole yaw in the trunk frame)|.

    Prices only the *time-averaged* toe-in / toe-out of the soles on the ground.
    The EMA of each foot is updated only while that foot is in contact and holds
    its value during swing, so (a) swinging the heading during a step (turning,
    pivoting) averages out and is free, a constant stance toe angle is paid in
    full, and (b) the policy cannot cancel a toed-out stance by toeing in during
    swing. HOME is exactly 0 for both soles (site x axis in the trunk frame has
    yaw 0.0 deg), so no reference is needed.

    Why on the sole and not on the hip_yaw joint: the first attempt (an EMA on
    hip_yaw, run 2026-11-24_06-22-16) cut hip_yaw from 6.6 to 4.1 deg but the soles
    stayed 6.7 deg off -- toe-out walking turned into toe-in, and a 5 deg toe-out
    appeared walking backward -- because hip_roll / hip_pitch / the bent leg
    rotate the foot too. The sole heading is the quantity that matters.

    Assumes the contact sensor's primaries are ordered like the sites (left,
    right), as feet_contact_phase_match does. Same idea as microduck_rl
    head_pose_bias_penalty; L1 so the gradient stays constant for large offsets.
    Stateful: the EMA restarts from 0 on every episode reset.
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        asset_cfg = cfg.params.get("asset_cfg", _ROBOT)
        asset: Entity = env.scene[asset_cfg.name]
        ids, _ = asset.find_sites(asset_cfg.site_names)
        self.ids = torch.as_tensor(ids, device=env.device, dtype=torch.long)
        self.alpha = min(1.0, env.step_dt / float(cfg.params.get("tau", 1.0)))
        self.ema = torch.zeros(env.num_envs, len(self.ids), device=env.device)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            self.ema.zero_()
        else:
            self.ema[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        sensor_name: str,
        asset_cfg: SceneEntityCfg = _ROBOT,
        tau: float = 1.0,
    ) -> torch.Tensor:
        from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

        del tau  # read in __init__
        asset: Entity = env.scene[asset_cfg.name]
        contact: ContactSensor = env.scene[sensor_name]
        assert contact.data.found is not None
        stance = (contact.data.found > 0).float()  # [B, F]
        site_quat = asset.data.site_quat_w[:, self.ids, :]  # [B, F, 4]
        root_quat = asset.data.root_link_quat_w  # [B, 4]
        B, F, _ = site_quat.shape
        x_axis = torch.zeros(B, 3, device=site_quat.device)
        x_axis[:, 0] = 1.0
        yaw = torch.zeros(B, F, device=site_quat.device)
        for i in range(F):
            x_b = quat_apply_inverse(root_quat, quat_apply(site_quat[:, i, :], x_axis))
            yaw[:, i] = torch.atan2(x_b[:, 1], x_b[:, 0])
        self.ema += self.alpha * stance * (yaw - self.ema)
        return torch.sum(torch.abs(self.ema), dim=1)


class foot_x_bias_l1:
    """Cost (>= 0 -> NEGATIVE weight): |EMA_tau(x_left - x_right)| of the soles in the yaw-only trunk frame.

    Prices a *held* fore-aft stagger between the two feet and nothing else. When
    walking forward / backward the feet swap front and back every step, so the
    difference averages to ~0 over tau and is free (1.5-1.8 mm in the measured
    gaits); a sidestep that keeps one foot behind the other is paid in full.
    The EMA is not stance-gated (a swinging foot counts too): the quantity is
    where the feet are, not how they stand.

    Why: in the sidestep of run 2026-11-25_04-04-50 the trailing foot stood
    31-37 mm behind the trunk origin and the leading foot 16 mm (standing: both
    -26 mm), a 16-17 mm held stagger at vy 0.1 and 24 mm at 0.15 (53 mm in run
    00-50-26, and reversed -43 mm with a 5-7 deg trunk yaw drift in 01-40-21).
    The trailing leg also did 2.4x the knee motion (15.4 vs 6.5 deg p-p) of the
    leading one. Nothing in the rewards looked at the feet's fore-aft position
    (feet_lateral_distance only reads the y axis).

    Expects asset_cfg.site_names = (left, right), like feet_lateral_distance.
    Same structure as foot_yaw_bias_l1. Stateful: the EMA restarts from 0 on
    every episode reset.
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        asset_cfg = cfg.params.get("asset_cfg", _ROBOT)
        asset: Entity = env.scene[asset_cfg.name]
        ids, _ = asset.find_sites(asset_cfg.site_names)
        self.ids = torch.as_tensor(ids, device=env.device, dtype=torch.long)
        self.alpha = min(1.0, env.step_dt / float(cfg.params.get("tau", 1.0)))
        self.ema = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            self.ema.zero_()
        else:
            self.ema[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        asset_cfg: SceneEntityCfg = _ROBOT,
        tau: float = 1.0,
    ) -> torch.Tensor:
        from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

        del tau  # read in __init__
        asset: Entity = env.scene[asset_cfg.name]
        pos = asset.data.site_pos_w[:, self.ids, :]  # [B, 2, 3]
        delta_w = pos[:, 0, :] - pos[:, 1, :]
        delta_b = quat_apply_inverse(yaw_quat(asset.data.root_link_quat_w), delta_w)
        self.ema += self.alpha * (delta_b[:, 0] - self.ema)
        return torch.abs(self.ema)


def reward_weight(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    reward_name: str,
    weight_stages: list[dict],
) -> torch.Tensor:
    """Step-staged reward weight curriculum (a step function, not interpolation).

    ``weight_stages``: [{"step": int, "weight": float}, ...] in env steps
    (iteration * num_steps_per_env). The latest stage whose step has passed
    applies. Mutates the live RewardManager term cfg; env.cfg is a deepcopy.
    """
    del env_ids
    term_cfg = env.reward_manager.get_term_cfg(reward_name)
    for stage in weight_stages:
        if env.common_step_counter > stage["step"]:
            term_cfg.weight = stage["weight"]
    return torch.tensor([term_cfg.weight])


def stand_still(
    env: ManagerBasedRlEnv,
    command_name: str,
    command_threshold: float = 0.01,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Pose + velocity deviation, only when the command is ~zero.

    Playground cost_stand_still: (sum|q - q0| + sum|qd|) * (||cmd|| < 0.01).
    """
    asset: Entity = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    q0 = asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    qd = asset.data.joint_vel[:, asset_cfg.joint_ids]
    cost = torch.sum(torch.abs(q - q0), dim=1) + torch.sum(torch.abs(qd), dim=1)
    still = 1.0 - _command_active(env, command_name, command_threshold)
    return cost * still
