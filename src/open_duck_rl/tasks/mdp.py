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
# Observations.
##


def gait_phase(env: ManagerBasedRlEnv, period: float) -> torch.Tensor:
    """[sin, cos] of a fixed-period gait clock driven by episode time.

    Runtime must reproduce it exactly:
        t = control_step_index * ctrl_dt   (reset to 0 when the policy starts)
        phase = 2*pi * t / period
    """
    t = env.episode_length_buf.float() * env.step_dt
    phase = 2.0 * math.pi * t / period
    return torch.stack([torch.sin(phase), torch.cos(phase)], dim=-1)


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


def feet_contact_phase_match(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    period: float,
    command_name: str,
    command_threshold: float = 0.02,
) -> torch.Tensor:
    """Count of feet whose contact state matches the gait clock (0, 1 or 2).

    Left foot should be in stance on the first half of the period, right foot on
    the second half. This is the anti-"bunny hop" term from the guide (Step 4):
    without it nothing forces the feet to alternate. When the command is ~0 both
    feet should be in stance, so standing still also scores 2.
    Assumes the contact sensor's primaries are ordered (left, right).
    """
    sensor: ContactSensor = env.scene[sensor_name]
    assert sensor.data.found is not None
    contact = sensor.data.found > 0  # [B, 2]
    t = env.episode_length_buf.float() * env.step_dt
    frac = torch.remainder(t / period, 1.0)
    left_stance = frac < 0.5
    desired = torch.stack([left_stance, ~left_stance], dim=-1)  # [B, 2]
    moving = _command_active(env, command_name, command_threshold).bool().unsqueeze(-1)
    desired = torch.where(moving, desired, torch.ones_like(desired))
    return torch.sum((contact == desired).float(), dim=1)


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


def joint_deviation_l1(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Sum |q - q_default| over the selected joints (e.g. hip yaw/roll, head)."""
    asset: Entity = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    q0 = asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(q - q0), dim=1)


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
