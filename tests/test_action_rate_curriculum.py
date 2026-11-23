"""action_rate_l2 weight curriculum: stages, step function, cfg wiring.

Run: uv run pytest tests/test_action_rate_curriculum.py -v   (builds a CPU mjlab env)
"""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

import open_duck_rl.tasks  # noqa: E402, F401
from open_duck_rl.tasks import mdp  # noqa: E402
from open_duck_rl.tasks import velocity_env_cfg as V  # noqa: E402


@pytest.fixture(scope="module")
def env():
    cfg = V.make_open_duck_env_cfg(stage="stand")
    cfg.scene.num_envs = 2
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    e.reset()
    yield e
    e.close()


def test_cfg_starts_weak_and_ends_at_minus_one():
    cfg = V.make_open_duck_env_cfg(stage="stand")
    assert cfg.rewards["action_rate_l2"].weight == pytest.approx(-0.1)
    stages = cfg.curriculum["action_rate_weight"].params["weight_stages"]
    assert [s["step"] for s in stages] == [it * V.NUM_STEPS_PER_ENV for it, _ in V.ACTION_RATE_STAGES]
    assert stages[-1]["weight"] == pytest.approx(-1.0)
    assert all(w <= 0.0 for _, w in V.ACTION_RATE_STAGES)  # cost >= 0 -> negative weight


def test_reward_weight_is_a_step_function(env):
    stages = V.make_open_duck_env_cfg(stage="stand").curriculum["action_rate_weight"].params["weight_stages"]
    ids = torch.arange(2)
    term = env.reward_manager.get_term_cfg("action_rate_l2")
    for counter, want in ((0, -0.1), (1250 * V.NUM_STEPS_PER_ENV + 1, -0.8), (10_000 * V.NUM_STEPS_PER_ENV, -1.0)):
        env.common_step_counter = counter
        mdp.reward_weight(env, ids, "action_rate_l2", stages)
        assert term.weight == pytest.approx(want)
