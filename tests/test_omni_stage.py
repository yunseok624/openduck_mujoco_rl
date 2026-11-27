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


@pytest.fixture(scope="module")
def env_xb():
    """omni env with the (default-off) foot_x_bias term switched on."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(V, "OMNI_FOOT_X_BIAS", True)
        cfg = V.make_open_duck_env_cfg(stage="omni")
    cfg.scene.num_envs = 8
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
    assert "foot_yaw_bias" not in cfg.rewards and "feet_flat" not in cfg.rewards and "foot_x_bias" not in cfg.rewards
    assert "joint_acc" not in cfg.rewards and cfg.rewards["joint_pos_limits"].weight == pytest.approx(-1.0)
    assert "joint_deviation_hip" in cfg.rewards
    assert cfg.rewards["track_lin_vel_xy"].func is mdp.track_lin_vel_xy_exp
    assert cfg.rewards["track_ang_vel_z"].params["std"] == pytest.approx(0.1)
    assert not hasattr(cfg.commands["twist"], "rel_turn_in_place_envs")


def test_omni_reward_set():
    cfg = V.make_open_duck_env_cfg(stage="omni")
    assert "joint_deviation_hip" not in cfg.rewards
    assert cfg.rewards["leg_posture"].weight == pytest.approx(V.LEG_POSTURE_WEIGHT) and V.LEG_POSTURE_WEIGHT > 0
    assert "hip_posture" not in cfg.rewards
    bias = cfg.rewards["foot_yaw_bias"]
    assert bias.func is mdp.foot_yaw_bias_l1 and bias.weight == pytest.approx(V.FOOT_YAW_BIAS_WEIGHT) and bias.weight < 0
    assert bias.params["tau"] == pytest.approx(V.FOOT_YAW_BIAS_TAU)
    flat = cfg.rewards["feet_flat"]
    assert flat.func is mdp.feet_flat_penalty and flat.weight == pytest.approx(V.FEET_FLAT_WEIGHT) and flat.weight < 0
    assert "hip_yaw_bias" not in cfg.rewards
    assert not V.OMNI_FOOT_X_BIAS and "foot_x_bias" not in cfg.rewards  # off until its run
    assert cfg.rewards["feet_distance"].params["min_distance"] == pytest.approx(V.OMNI_FEET_MIN_DISTANCE) == pytest.approx(0.15)
    assert V.make_open_duck_env_cfg(stage="forward").rewards["feet_distance"].params["min_distance"] == pytest.approx(0.17)
    assert cfg.rewards["upright"].weight == pytest.approx(V.UPRIGHT_WEIGHT) == pytest.approx(2.0)
    assert cfg.rewards["foot_height"].params["target_height"] == pytest.approx(V.OMNI_FOOT_HEIGHT_TARGET) == pytest.approx(0.015)
    fwd = V.make_open_duck_env_cfg(stage="forward")
    assert fwd.rewards["foot_height"].params["target_height"] == pytest.approx(V.FOOT_HEIGHT_TARGET) == pytest.approx(0.02)
    assert cfg.rewards["joint_pos_limits"].weight == pytest.approx(V.OMNI_JOINT_POS_LIMITS_WEIGHT) == pytest.approx(-10.0)
    acc = cfg.rewards["joint_acc"]
    assert acc.func is mdp.joint_acc_l2 and acc.weight == pytest.approx(V.OMNI_JOINT_ACC_WEIGHT) and acc.weight < 0
    assert len(acc.params["asset_cfg"].joint_names) == 10  # the legs, not the head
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


def _z_quat(angle):
    """wxyz quaternion of a rotation about z, [B,4]."""
    a = torch.as_tensor(angle, dtype=torch.float32)
    return torch.stack([torch.cos(a / 2), torch.zeros_like(a), torch.zeros_like(a), torch.sin(a / 2)], dim=-1)


def test_foot_yaw_bias_prices_the_toe_angle_not_the_swing(env, monkeypatch):
    term = env.reward_manager.get_term_cfg("foot_yaw_bias")
    fn, params = term.func, term.params
    robot = env.scene["robot"]
    ids = fn.ids.tolist()
    assert len(ids) == 2
    n_sites = robot.data.site_quat_w.shape[1]
    state = {"yaw": torch.zeros(env.num_envs, 2), "trunk": torch.zeros(env.num_envs),
             "stance": torch.ones(env.num_envs, 2)}
    sensor = env.scene[V.FEET_SENSOR]
    monkeypatch.setattr(type(sensor.data), "found", property(lambda self: state["stance"]))

    def site_quat(self):
        q = torch.zeros(env.num_envs, n_sites, 4)
        q[:, :, 0] = 1.0
        for k, i in enumerate(ids):  # foot yaw in the WORLD = trunk yaw + foot yaw relative to the trunk
            q[:, i, :] = _z_quat(state["yaw"][:, k] + state["trunk"])
        return q

    monkeypatch.setattr(type(robot.data), "site_quat_w", property(site_quat))
    monkeypatch.setattr(type(robot.data), "root_link_quat_w", property(lambda self: _z_quat(state["trunk"])))
    alpha = env.step_dt / V.FOOT_YAW_BIAS_TAU

    # a constant toe-out of 6.7 deg on both soles converges to 2 * 6.7 deg, following the EMA exactly
    fn.reset(None)
    off = math.radians(6.7)
    state["yaw"][:] = torch.tensor([off, -off])  # mirrored: left out (+), right out (-)
    state["trunk"][:] = 0.7  # the trunk's own heading must not matter
    for k in range(1, 201):
        r = fn(env, **params)
        assert r[0].item() == pytest.approx(2 * off * (1 - (1 - alpha) ** k), rel=1e-3), k
    assert r[0].item() == pytest.approx(0.234, abs=0.005)  # the ~0.23/step quoted in the cfg comment

    # toe-in and toe-out are both paid
    fn.reset(None)
    state["yaw"][:] = torch.tensor([-off, off])
    for _ in range(400):
        r = fn(env, **params)
    assert r[0].item() == pytest.approx(2 * off, abs=0.005)

    # a +-8 deg heading swing at 1.9 Hz around 0 is almost free (vs 0.28 held constant)
    fn.reset(None)
    vals = []
    for k in range(400):
        a = math.radians(8) * math.sin(2 * math.pi * 1.9 * k * env.step_dt)
        state["yaw"][:] = torch.tensor([a, -a])
        vals.append(fn(env, **params)[0].item())
    assert sum(vals[200:]) / len(vals[200:]) < 0.05

    # only the stance foot counts: a foot in the air keeps its last stance value, so toeing
    # IN during swing does not cancel a toed-OUT stance (the loophole of an all-time EMA)
    fn.reset(None)
    for k in range(400):
        swing_now = (k // 14) % 2 == 0  # ~0.28 s stance / 0.28 s swing per foot, in anti-phase
        state["stance"][:] = torch.tensor([0.0, 1.0] if swing_now else [1.0, 0.0])
        for j in range(2):
            in_stance = state["stance"][0, j].item() > 0
            state["yaw"][:, j] = off if in_stance else -off  # +6.7 deg in stance, -6.7 deg while swinging
        r = fn(env, **params)
    assert r[0].item() > 1.6 * off, "swing compensation must not cancel a toed-out stance"
    state["stance"][:] = 1.0

    # a foot that never touches the ground adds nothing
    fn.reset(None)
    state["stance"][:] = 0.0
    state["yaw"][:] = torch.tensor([off, off])
    for _ in range(100):
        r = fn(env, **params)
    assert r.abs().max() == 0
    state["stance"][:] = 1.0

    # reset restarts only the reset envs
    state["yaw"][:] = torch.tensor([off, off])
    for _ in range(100):
        fn(env, **params)
    fn.reset(torch.tensor([0]))
    assert fn.ema[0].abs().sum() == 0 and fn.ema[1].abs().sum() > 0


def test_feet_flat_is_wired_in_omni(env):
    term = env.reward_manager.get_term_cfg("feet_flat")
    got = term.func(env, **term.params)
    assert got.shape == (env.num_envs,) and torch.all(got >= 0) and torch.isfinite(got).all()


def test_foot_x_bias_prices_a_held_stagger_not_the_gait_swap(env_xb, monkeypatch):
    env = env_xb
    term = env.reward_manager.get_term_cfg("foot_x_bias")
    fn, params = term.func, term.params
    robot = env.scene["robot"]
    ids = fn.ids.tolist()
    assert len(ids) == 2
    n_sites = robot.data.site_pos_w.shape[1]
    state = {"x": torch.zeros(env.num_envs, 2), "trunk": torch.zeros(env.num_envs)}

    def site_pos(self):
        p = torch.zeros(env.num_envs, n_sites, 3)
        c, s = torch.cos(state["trunk"]), torch.sin(state["trunk"])
        for k, i in enumerate(ids):  # a foot `x` ahead of the origin in the trunk frame, lateral +-90 mm
            lat = 0.09 if k == 0 else -0.09
            p[:, i, 0] = c * state["x"][:, k] - s * lat
            p[:, i, 1] = s * state["x"][:, k] + c * lat
        return p

    monkeypatch.setattr(type(robot.data), "site_pos_w", property(site_pos))
    monkeypatch.setattr(type(robot.data), "root_link_quat_w", property(lambda self: _z_quat(state["trunk"])))
    alpha = env.step_dt / V.FOOT_X_BIAS_TAU

    # a held 20 mm stagger (left ahead) converges to 0.02 following the EMA exactly; heading is irrelevant
    fn.reset(None)
    state["x"][:] = torch.tensor([0.010, -0.010])
    state["trunk"][:] = 0.7
    for k in range(1, 201):
        r = fn(env, **params)
        assert r[0].item() == pytest.approx(0.020 * (1 - (1 - alpha) ** k), rel=1e-3), k
    assert r[0].item() == pytest.approx(0.020, abs=0.001)

    # either foot ahead is paid the same
    fn.reset(None)
    state["x"][:] = torch.tensor([-0.010, 0.010])
    for _ in range(400):
        r = fn(env, **params)
    assert r[0].item() == pytest.approx(0.020, abs=0.001)

    # the forward / backward gait swaps the feet at ~1.9 Hz with a 50 mm swing: almost free
    fn.reset(None)
    vals = []
    for k in range(400):
        a = 0.026 * math.sin(2 * math.pi * 1.87 * k * env.step_dt)
        state["x"][:] = torch.tensor([a, -a])
        vals.append(fn(env, **params)[0].item())
    assert sum(vals[200:]) / len(vals[200:]) < 0.003

    # reset restarts only the reset envs
    state["x"][:] = torch.tensor([0.010, -0.010])
    for _ in range(100):
        fn(env, **params)
    fn.reset(torch.tensor([0]))
    assert fn.ema[0] == 0 and fn.ema[1] > 0


def test_foot_x_bias_is_wired_when_enabled(env_xb):
    env = env_xb
    term = env.reward_manager.get_term_cfg("foot_x_bias")
    got = term.func(env, **term.params)
    assert got.shape == (env.num_envs,) and torch.all(got >= 0) and torch.isfinite(got).all()
