"""Left/right mirror for PPO symmetry augmentation (rsl_rl Symmetry extension).

rsl_rl appends a mirrored copy of every mini-batch sample, so the policy is
trained on both a state and its mirror image across the robot's sagittal (x-z)
plane. A policy that leans one way or stutters with one foot then scores the
same as its mirror twin, which removes the left/right drift seen in runs
2026-11-22_07-02-41 / 08-02-41 (right hip_roll -7..-12 deg, right sole on its
outer edge, one foot adding extra steps).

Mirror rules (verified numerically against the MJCF by tests/test_symmetry.py):
  joints     swap left <-> right; JOINT_MIRROR_SIGN per joint
             (hip yaw/roll/pitch and head yaw/roll flip sign; knee, ankle,
             neck/head pitch keep it). HOME maps to itself.
  gyro       (-x, y, -z)   angular velocity is a pseudovector; IMU frame = trunk frame
  gravity    ( x,-y,  z)
  lin vel    ( x,-y,  z)
  command    (vx, -vy, -wz)
  gait phase  half a cycle later: (sin, cos) -> (-sin, -cos); swaps the feet's roles
  feet       (left, right) -> (right, left) for contact / air time
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from open_duck_rl.robot import constants as C

if TYPE_CHECKING:
    from tensordict import TensorDict

# Sign applied after the left/right swap, per joint name. Derived by moving one
# joint at a time from HOME and comparing foot / head displacement with the
# mirrored displacement of its twin (tests/test_symmetry.py re-checks it).
JOINT_MIRROR_SIGN: dict[str, float] = {
    "hip_yaw": -1.0,
    "hip_roll": -1.0,
    "hip_pitch": -1.0,
    "knee": 1.0,
    "ankle": 1.0,
    "neck_pitch": 1.0,
    "head_pitch": 1.0,
    "head_yaw": -1.0,
    "head_roll": -1.0,
}


def _joint_mirror() -> tuple[list[int], list[float]]:
    """(index permutation, sign) over C.JOINT_NAMES: mirrored[i] = sign[i] * x[perm[i]]."""
    names = list(C.JOINT_NAMES)
    perm, sign = [], []
    for n in names:
        if n.startswith("left_"):
            twin, base = "right_" + n[5:], n[5:]
        elif n.startswith("right_"):
            twin, base = "left_" + n[6:], n[6:]
        else:
            twin, base = n, n
        perm.append(names.index(twin))
        sign.append(JOINT_MIRROR_SIGN[base])
    return perm, sign


_PERM, _SIGN = _joint_mirror()
_N = len(_PERM)


def _vec_mirror(sign: tuple[float, ...]) -> tuple[list[int], list[float]]:
    return list(range(len(sign))), list(sign)


# Per obs term: (permutation, sign) within the term.
TERM_MIRROR: dict[str, tuple[list[int], list[float]]] = {
    "base_ang_vel": _vec_mirror((-1.0, 1.0, -1.0)),
    "projected_gravity": _vec_mirror((1.0, -1.0, 1.0)),
    "base_lin_vel": _vec_mirror((1.0, -1.0, 1.0)),
    "command": _vec_mirror((1.0, -1.0, -1.0)),
    "gait_phase": _vec_mirror((-1.0, -1.0)),
    "joint_pos": (_PERM, _SIGN),
    "joint_vel": (_PERM, _SIGN),
    "actions": (_PERM, _SIGN),
    "foot_contact": ([1, 0], [1.0, 1.0]),
    "foot_air_time": ([1, 0], [1.0, 1.0]),
}


def _group_mirror(term_names: list[str], term_dims: list[int], device) -> tuple[torch.Tensor, torch.Tensor]:
    """Flat (index, sign) tensors for one concatenated obs group."""
    idx, sgn, offset = [], [], 0
    for name, dim in zip(term_names, term_dims):
        if name not in TERM_MIRROR:
            raise KeyError(f"No mirror rule for obs term '{name}'. Add one to TERM_MIRROR.")
        perm, sign = TERM_MIRROR[name]
        if len(perm) != dim:
            raise ValueError(f"Obs term '{name}' has dim {dim}, mirror rule expects {len(perm)}.")
        idx += [offset + p for p in perm]
        sgn += sign
        offset += dim
    return torch.tensor(idx, device=device), torch.tensor(sgn, device=device)


_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}


def _obs_mirror_for(env, group: str, device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (id(env), group)
    if key not in _CACHE:
        om = env.unwrapped.observation_manager if hasattr(env, "unwrapped") else env.observation_manager
        names = list(om.active_terms[group])
        dims = [int(d[-1]) for d in om.group_obs_term_dim[group]]
        _CACHE[key] = _group_mirror(names, dims, device)
    return _CACHE[key]


def mirror_actions(actions: torch.Tensor) -> torch.Tensor:
    perm = torch.tensor(_PERM, device=actions.device)
    sign = torch.tensor(_SIGN, device=actions.device, dtype=actions.dtype)
    return actions[..., perm] * sign


def mirror_group(env, group: str, x: torch.Tensor) -> torch.Tensor:
    idx, sgn = _obs_mirror_for(env, group, x.device)
    return x[..., idx] * sgn.to(x.dtype)


def mirror_obs_and_actions(
    env, obs: TensorDict | None = None, actions: torch.Tensor | None = None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """rsl_rl data_augmentation_func: returns [original; mirrored] along dim 0."""
    obs_aug = None
    if obs is not None:
        mirrored = obs.clone()
        for group in obs.keys():
            mirrored[group] = mirror_group(env, group, obs[group])
        obs_aug = torch.cat([obs, mirrored], dim=0)
    act_aug = None
    if actions is not None:
        act_aug = torch.cat([actions, mirror_actions(actions)], dim=0)
    return obs_aug, act_aug
