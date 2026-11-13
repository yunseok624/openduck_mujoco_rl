"""foot_clearance / foot_swing_height: the height sensor reads the sole, terms are wired.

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
    assert terms["foot_clearance"].weight == V.FOOT_CLEARANCE_WEIGHT < 0
    assert terms["foot_swing_height"].weight == V.FOOT_SWING_HEIGHT_WEIGHT < 0
    assert terms["foot_clearance"].params["target_height"] == V.FOOT_CLEARANCE_TARGET
