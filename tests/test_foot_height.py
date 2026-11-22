"""foot_height (Gaussian swing-foot height): the height sensor reads the sole, the term is wired.

Run: uv run pytest tests/test_foot_height.py -v   (builds a CPU mjlab env)
"""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

import open_duck_rl.tasks  # noqa: E402, F401
from open_duck_rl.tasks import velocity_env_cfg as V  # noqa: E402


@pytest.fixture(scope="module")
def env():
    cfg = V.make_open_duck_env_cfg(stage="forward")
    cfg.scene.num_envs = 4
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    e.reset()
    zero = torch.zeros(4, e.action_manager.total_action_dim)
    for _ in range(60):
        e.step(zero)
    yield e
    e.close()


def test_stance_height_is_near_zero_not_a_miss(env):
    # A ray miss would read ~max_distance (1.0 m) or the base height; a hit reads the
    # few mm the site sits above the sole. Measured 3 mm.
    h = env.scene[V.FOOT_HEIGHT_SENSOR].data.heights
    assert h.shape == (4, 2)
    assert torch.all((h >= 0.0) & (h < 0.01)), h


def test_lifted_foot_reads_higher(env):
    base = env.scene[V.FOOT_HEIGHT_SENSOR].data.heights.max().item()
    torch.manual_seed(0)
    peak = 0.0
    for _ in range(200):
        env.step(torch.randn(4, env.action_manager.total_action_dim))
        peak = max(peak, env.scene[V.FOOT_HEIGHT_SENSOR].data.heights.max().item())
    assert peak > base + 0.02, f"random actions never lifted a foot (peak {peak:.4f})"


def test_reward_terms_and_signs(env):
    terms = dict(zip(env.reward_manager.active_terms, env.reward_manager._term_cfgs))
    assert "foot_clearance" not in terms and "foot_swing_height" not in terms
    assert terms["foot_height"].weight == V.FOOT_HEIGHT_WEIGHT > 0
    assert terms["foot_height"].params["target_height"] == V.FOOT_HEIGHT_TARGET
    assert terms["foot_height"].params["std"] == V.FOOT_HEIGHT_STD


def _call_foot_height(env, heights, period=None):
    """Evaluate feet_swing_height_exp with fixed sole heights and a moving command."""
    from types import SimpleNamespace

    from open_duck_rl.tasks import mdp

    cmd = torch.tensor([[0.1, 0.0, 0.0]]).repeat(heights.shape[0], 1)
    fake = SimpleNamespace(
        scene={V.FOOT_HEIGHT_SENSOR: SimpleNamespace(data=SimpleNamespace(heights=heights))},
        command_manager=SimpleNamespace(get_command=lambda name: cmd),
        episode_length_buf=env.episode_length_buf,
        step_dt=env.step_dt,
        num_envs=env.num_envs,
        device=env.device,
        extras={},
    )
    setattr(fake, mdp._GAIT_OFFSET_ATTR, mdp.gait_phase_offset(env))
    out = mdp.feet_swing_height_exp(
        fake,
        height_sensor_name=V.FOOT_HEIGHT_SENSOR,
        target_height=V.FOOT_HEIGHT_TARGET,
        std=V.FOOT_HEIGHT_STD,
        command_name="twist",
        command_threshold=V.MOVE_THRESHOLD,
        sensor_name=V.FEET_SENSOR,
        period=period,
        duty=V.GAIT_DUTY,
    )
    assert "Metrics/swing_height_mean" in fake.extras["log"]
    return out


def test_gaussian_peaks_at_target_for_swing_foot(env):
    from open_duck_rl.tasks import mdp

    # Pick a clock step where left is in swing and right in stance.
    period, duty = V.GAIT_PERIOD, V.GAIT_DUTY
    mdp.gait_phase_offset(env).zero_()
    env.episode_length_buf[:] = int(round((duty + 0.5 * (1 - duty)) * period / env.step_dt))
    swing = ~mdp.desired_stance(env, period, duty)
    assert swing[:, 0].all() and not swing[:, 1].any()

    at_target = torch.tensor([[V.FOOT_HEIGHT_TARGET, 0.0]]).repeat(4, 1)
    dragging = torch.zeros(4, 2)
    r_target = _call_foot_height(env, at_target, period)
    r_drag = _call_foot_height(env, dragging, period)
    assert torch.allclose(r_target, torch.full((4,), 0.5), atol=1e-6)  # mean over two feet
    assert torch.all(r_drag < 0.02)  # foot left on the ground in its swing phase ~ 0


def test_desired_stance_double_support():
    """duty 0.58 -> both feet down for 2*(0.58-0.5) = 16 % of the cycle."""
    from types import SimpleNamespace

    from open_duck_rl.tasks import mdp

    steps = 10_000
    fake = SimpleNamespace(
        episode_length_buf=torch.arange(steps), step_dt=V.GAIT_PERIOD / steps, num_envs=steps, device="cpu"
    )
    st = mdp.desired_stance(fake, V.GAIT_PERIOD, V.GAIT_DUTY)
    assert st[:, 0].float().mean().item() == pytest.approx(V.GAIT_DUTY, abs=1e-3)
    assert st[:, 1].float().mean().item() == pytest.approx(V.GAIT_DUTY, abs=1e-3)
    both = (st[:, 0] & st[:, 1]).float().mean().item()
    assert both == pytest.approx(2 * (V.GAIT_DUTY - 0.5), abs=1e-3)
    assert not (~st[:, 0] & ~st[:, 1]).any()  # never both in the air


def test_feet_distance_term_wired_and_zero_at_home(env):
    from open_duck_rl.tasks import mdp

    terms = dict(zip(env.reward_manager.active_terms, env.reward_manager._term_cfgs))
    cfg = terms["feet_distance"]
    assert cfg.weight == V.FEET_DISTANCE_WEIGHT < 0
    asset_cfg = cfg.params["asset_cfg"]
    env.reset()
    d = mdp.feet_lateral_distance(env, asset_cfg)
    # HOME spacing ~181 mm; reset adds +-0.05 rad joint noise, so allow 160-200 mm.
    assert torch.all((d > 0.16) & (d < 0.20)), d
    cost = mdp.feet_too_close(env, V.FEET_MIN_DISTANCE, V.FEET_DISTANCE_SCALE, asset_cfg=asset_cfg)
    # Min distance 170 mm sits just under HOME (181 mm): reset noise can leave an env a few mm
    # short, costing ~0.003. Zero at exactly HOME is covered by test_feet_too_close_scaling;
    # here only require the cost to stay negligible next to the 160 mm floor (0.25).
    assert torch.all(cost < 0.05), cost


def test_feet_too_close_scaling():
    """Cost curve on a fake distance: 0 above min, (short/scale)^2 below, capped."""
    from unittest import mock

    from open_duck_rl.tasks import mdp

    d = torch.tensor([0.20, 0.17, 0.16, 0.14, 0.103, -0.05])
    with mock.patch.object(mdp, "feet_lateral_distance", return_value=d):
        cost = mdp.feet_too_close(None, min_distance=V.FEET_MIN_DISTANCE, scale=0.02)
    expected = torch.tensor([0.0, 0.0, 0.25, 2.25, (0.067 / 0.02) ** 2, 16.0])
    assert torch.allclose(cost, expected, atol=1e-4)


def test_gait_offset_randomized_on_reset_and_shifts_clock(env):
    """Reset draws a fresh offset per env; obs and desired stance both use it."""
    from open_duck_rl.tasks import mdp

    assert "gait_phase_offset" in env.event_manager.active_terms["reset"]
    torch.manual_seed(1)
    env.reset()
    off = mdp.gait_phase_offset(env)
    assert off.shape == (env.num_envs,)
    assert torch.all((off >= 0) & (off < 1)) and off.unique().numel() == env.num_envs

    # Offset 0.5 cycles = left and right swap roles.
    env.episode_length_buf[:] = 3
    off.zero_()
    st0 = mdp.desired_stance(env, V.GAIT_PERIOD, V.GAIT_DUTY)
    ph0 = mdp.gait_phase(env, V.GAIT_PERIOD)
    off.fill_(0.5)
    st5 = mdp.desired_stance(env, V.GAIT_PERIOD, V.GAIT_DUTY)
    ph5 = mdp.gait_phase(env, V.GAIT_PERIOD)
    assert torch.equal(st0[:, 0], st5[:, 1]) and torch.equal(st0[:, 1], st5[:, 0])
    assert torch.allclose(ph5, -ph0, atol=1e-5)  # half a cycle flips sin and cos


def test_play_cfg_has_no_gait_offset():
    cfg = V.make_open_duck_env_cfg(stage="forward", play=True)
    assert "gait_phase_offset" not in cfg.events
