"""omni stage: command ranges, turn-in-place sampling, filtered tracking, hip posture.

Run: uv run pytest tests/test_omni_stage.py -v   (builds a CPU mjlab env, ~1 min first time)
"""

import math
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

import open_duck_rl.tasks  # noqa: E402, F401
from open_duck_rl.tasks import mdp  # noqa: E402
from open_duck_rl.tasks import velocity_env_cfg as V  # noqa: E402

N_ENVS = 256


@pytest.fixture(scope="module")
def env():
    cfg = V.make_open_duck_env_cfg(stage="omni")
    cfg.scene.num_envs = N_ENVS
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    e.reset()
    yield e
    e.close()


def _term(env):
    return env.command_manager.get_term("twist")


def test_registered_and_ranges():
    from mjlab.tasks.registry import list_tasks

    assert "Mjlab-Velocity-Omni-OpenDuck" in list_tasks()
    assert V.COMMAND_STAGES["omni"] == ((-0.15, 0.15), (-0.15, 0.15), (-1.0, 1.0))


def test_forward_stage_is_unchanged():
    """The omni rewards must not leak into the other stages."""
    cfg = V.make_open_duck_env_cfg(stage="forward")
    assert "leg_posture" not in cfg.rewards
    assert "joint_deviation_hip" in cfg.rewards
    assert cfg.rewards["track_lin_vel_xy"].func is mdp.track_lin_vel_xy_exp
    assert cfg.rewards["track_ang_vel_z"].params["std"] == pytest.approx(0.1)
    assert not hasattr(cfg.commands["twist"], "rel_turn_in_place_envs")


def test_omni_reward_set():
    cfg = V.make_open_duck_env_cfg(stage="omni")
    assert "joint_deviation_hip" not in cfg.rewards
    assert cfg.rewards["leg_posture"].weight == pytest.approx(V.LEG_POSTURE_WEIGHT) and V.LEG_POSTURE_WEIGHT > 0
    assert "hip_posture" not in cfg.rewards
    assert cfg.rewards["track_lin_vel_xy"].func is mdp.track_lin_vel_xy_filtered
    assert cfg.rewards["track_lin_vel_xy"].params["std"] == pytest.approx(V.OMNI_TRACK_LIN_STD)
    assert cfg.rewards["track_ang_vel_z"].params["std"] == pytest.approx(V.OMNI_TRACK_ANG_STD)
    assert cfg.commands["twist"].rel_turn_in_place_envs == pytest.approx(V.OMNI_TURN_IN_PLACE_FRACTION)
    assert cfg.commands["twist"].turn_in_place_min_frac == pytest.approx(V.OMNI_TURN_IN_PLACE_MIN_FRAC) == pytest.approx(0.1)


def test_turn_in_place_bucket(env):
    term = _term(env)
    torch.manual_seed(0)
    ids = torch.arange(env.num_envs)
    frac, signs, small = [], [], []
    for _ in range(20):
        term._resample_command(ids)
        cmd = term.vel_command_b
        turn = (cmd[:, 0] == 0) & (cmd[:, 1] == 0) & (cmd[:, 2].abs() >= V.OMNI_TURN_IN_PLACE_MIN_FRAC - 1e-6)
        assert not term.is_standing_env[turn].any(), "a turn env must not be zeroed as 'standing'"
        assert torch.all(cmd[turn, 2].abs() <= 1.0 + 1e-6)
        frac.append(turn.float().mean().item())
        signs.append(torch.sign(cmd[turn, 2]))
        small.append(((cmd[turn, 2].abs() < 0.4)).float().mean().item())
    frac = sum(frac) / len(frac)
    # 15 % bucket + the (small) chance a normal sample lands there + 10 % standing envs
    assert 0.10 < frac < 0.22, frac
    s = torch.cat(signs)
    assert 0.3 < (s > 0).float().mean() < 0.7  # both turn directions
    # |wz| is uniform in [0.1, 1.0]: a third of the spins are below 0.4 rad/s (0.3 / 0.9)
    assert 0.2 < sum(small) / len(small) < 0.45


def test_all_four_directions_are_commanded(env):
    term = _term(env)
    torch.manual_seed(1)
    term._resample_command(torch.arange(env.num_envs))
    cmd = term.vel_command_b
    assert (cmd[:, 0] < -0.05).any() and (cmd[:, 0] > 0.05).any()
    assert (cmd[:, 1] < -0.05).any() and (cmd[:, 1] > 0.05).any()
    assert (cmd[:, 2] < -0.3).any() and (cmd[:, 2] > 0.3).any()


def test_filtered_tracking_follows_the_ema(env, monkeypatch):
    term = env.reward_manager.get_term_cfg("track_lin_vel_xy")
    fn = term.func
    cmd_t = _term(env)
    cmd_t.vel_command_b[:] = torch.tensor([0.1, -0.05, 0.0])
    fn.reset(None)
    assert torch.all(fn.v == 0)

    robot = env.scene["robot"]
    vel = torch.zeros(env.num_envs, 3)
    vel[:, 0], vel[:, 1] = 0.1, -0.05
    monkeypatch.setattr(type(robot.data), "root_link_lin_vel_b", property(lambda self: vel))

    alpha = env.step_dt / V.OMNI_TRACK_LIN_TAU
    std = V.OMNI_TRACK_LIN_STD
    for k in range(1, 61):
        r = fn(env, command_name="twist", std=std)
        v = 1.0 - (1.0 - alpha) ** k  # filter state / true velocity
        err = (0.1 * (1 - v)) ** 2 + (0.05 * (1 - v)) ** 2
        assert r[0].item() == pytest.approx(math.exp(-err / std**2), rel=1e-4), k
    assert r.min() > 0.9  # converged: tracking ~1 with zero filtered error

    fn.reset(torch.tensor([0, 1]))
    assert fn.v[0].abs().sum() == 0 and fn.v[2].abs().sum() > 0  # only the reset envs restart


def test_filter_forgives_stride_sway_but_not_a_missing_sidestep(env, monkeypatch):
    """+-0.09 m/s sway at 1.9 Hz around the command is nearly free; vy = 0 under vy = 0.15 is not."""
    fn = env.reward_manager.get_term_cfg("track_lin_vel_xy").func
    robot = env.scene["robot"]
    std = V.OMNI_TRACK_LIN_STD
    vel = torch.zeros(env.num_envs, 3)
    monkeypatch.setattr(type(robot.data), "root_link_lin_vel_b", property(lambda self: vel))

    def run(cmd_y, sway, steps=200):
        _term(env).vel_command_b[:] = torch.tensor([0.0, cmd_y, 0.0])
        fn.reset(None)
        out = []
        for k in range(steps):
            vel[:, 1] = cmd_y + sway * math.sin(2 * math.pi * 1.9 * k * env.step_dt)
            out.append(fn(env, command_name="twist", std=std)[0].item())
        return sum(out[100:]) / len(out[100:])

    assert run(0.15, 0.09) > 0.9
    assert run(0.15, 0.0) > 0.99
    vel[:, 1] = 0.0
    assert run(0.15, -0.0) > 0.99  # sanity: perfect tracking
    # no sidestep at all while commanded 0.15: the old +-0.1 band would have scored ~1.0
    _term(env).vel_command_b[:] = torch.tensor([0.0, 0.15, 0.0])
    fn.reset(None)
    vel[:, 1] = 0.0
    for _ in range(100):
        r = fn(env, command_name="twist", std=std)
    assert r[0].item() < 0.05


def test_leg_posture_gaussian(env, monkeypatch):
    fn = env.reward_manager.get_term_cfg("leg_posture").func
    robot = env.scene["robot"]
    jn = list(robot.joint_names)
    q0 = robot.data.default_joint_pos.clone()
    q = q0.clone()
    monkeypatch.setattr(type(robot.data), "joint_pos", property(lambda self: q))
    cfg = env.reward_manager.get_term_cfg("leg_posture").params

    def value(cmd):
        _term(env).vel_command_b[:] = torch.tensor(cmd)
        return fn(
            env,
            std_standing=cfg["std_standing"], std_walking=cfg["std_walking"], std_running=cfg["std_running"],
            asset_cfg=cfg["asset_cfg"], command_name="twist",
            walking_threshold=cfg["walking_threshold"], running_threshold=cfg["running_threshold"],
        )[0].item()

    keys = [r".*hip_yaw.*", r".*hip_roll.*", r".*hip_pitch.*", r".*knee.*", r".*ankle.*"]
    legs = [j for j in jn if j.startswith(("left_", "right_")) and not any(h in j for h in ("neck", "head"))]
    assert len(legs) == 10

    # every leg joint 0.1 rad off HOME; the 5 joint types appear twice each
    q[:, :] = q0
    for j in legs:
        q[:, jn.index(j)] += 0.1
    mean_stand = sum(0.01 / V.LEG_POSTURE_STD_STANDING[k] ** 2 for k in keys) / 5
    mean_walk = sum(0.01 / V.LEG_POSTURE_STD_WALKING[k] ** 2 for k in keys) / 5
    assert value([0.0, 0.0, 0.0]) == pytest.approx(math.exp(-mean_stand), rel=1e-4)
    assert value([0.1, 0.0, 0.0]) == pytest.approx(math.exp(-mean_walk), rel=1e-4)
    assert value([0.0, 0.1, 0.0]) == value([0.1, 0.0, 0.0])  # any direction counts as walking
    assert value([0.0, 0.0, 0.8]) == value([0.1, 0.0, 0.0])  # turning too
    assert value([0.1, 0.0, 0.0]) > 2 * value([0.0, 0.0, 0.0])  # walking is more forgiving

    # the head is not part of this reward
    q[:, :] = q0
    for j in ("neck_pitch", "head_pitch", "head_yaw", "head_roll"):
        q[:, jn.index(j)] += 0.5
    assert value([0.1, 0.0, 0.0]) == pytest.approx(1.0)

    # straightened legs while walking (the omni run's failure): knee 78 -> 41 deg,
    # hip_pitch and ankle follow. Must cost clearly more than a sustained hip_roll offset of 6 deg.
    q[:, :] = q0
    for side in ("left", "right"):
        q[:, jn.index(f"{side}_knee")] -= math.radians(37)
        q[:, jn.index(f"{side}_hip_pitch")] += math.radians(16) * (1 if side == "left" else -1)
        q[:, jn.index(f"{side}_ankle")] += math.radians(26)
    straight = value([-0.1, 0.0, 0.0])
    q[:, :] = q0
    for side, sign in (("left", 1), ("right", -1)):
        q[:, jn.index(f"{side}_hip_roll")] += sign * math.radians(6)
    sway = value([0.0, 0.1, 0.0])
    # a *sustained* 6 deg roll on both hips is the worst case (the omni gait averaged
    # 1.4-3.4 deg): it still costs clearly less than straightened legs.
    assert straight < 0.5 and sway > 0.65 and straight < sway - 0.2, (straight, sway)

    # at HOME the reward is exactly 1
    q[:, :] = q0
    assert value([0.1, 0.0, 0.0]) == pytest.approx(1.0)
    assert value([0.0, 0.0, 0.0]) == pytest.approx(1.0)
