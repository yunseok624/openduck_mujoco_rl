"""feet_flat_penalty: value, per-env normalisation, contact gate, cfg signs.

Run: uv run pytest tests/test_feet_flat.py -v   (builds a CPU mjlab env, ~1 min first time)
"""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.managers.scene_entity_config import SceneEntityCfg  # noqa: E402
from mjlab.utils.lab_api.math import quat_apply_inverse  # noqa: E402

import open_duck_rl.tasks  # noqa: E402, F401
from open_duck_rl.robot import constants as C  # noqa: E402
from open_duck_rl.tasks import mdp  # noqa: E402
from open_duck_rl.tasks.velocity_env_cfg import FEET_SENSOR, make_open_duck_env_cfg  # noqa: E402


def _site_tilt_sq(env, site_cfg):
    """sin^2(tilt) per foot from the site z axis, computed independently of the reward."""
    quats = env.scene["robot"].data.site_quat_w[:, site_cfg.site_ids]
    up = torch.tensor([0.0, 0.0, 1.0]).expand(quats.shape[0], 3)
    out = [torch.sum(quat_apply_inverse(quats[:, i], up)[:, :2] ** 2, dim=1) for i in range(quats.shape[1])]
    return torch.stack(out, dim=1)  # [B, F]


@pytest.fixture(scope="module")
def env():
    cfg = make_open_duck_env_cfg(stage="stand")
    cfg.scene.num_envs = 4
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    e.reset()
    zero = torch.zeros(4, e.action_manager.total_action_dim)
    for _ in range(60):
        e.step(zero)
    yield e
    e.close()


def test_matches_independent_tilt_with_many_envs(env):
    """A global (not per-env) gravity norm shrinks the value by num_envs; 4 envs catches it."""
    cfg = SceneEntityCfg("robot", site_names=C.FOOT_SITES)
    cfg.resolve(env.scene)
    got = mdp.feet_flat_penalty(env, FEET_SENSOR, cfg)
    found = env.scene[FEET_SENSOR].data.found
    want = (_site_tilt_sq(env, cfg) * (found > 0).float()).sum(dim=1)
    assert torch.all(found > 0), "standing robot should have both soles in contact"
    assert torch.allclose(got, want, rtol=1e-4, atol=1e-8)
    assert torch.all(got > 0)


def test_swing_foot_is_free(env):
    """Contact gate: a foot with found==0 contributes nothing."""
    cfg = SceneEntityCfg("robot", site_names=C.FOOT_SITES)
    cfg.resolve(env.scene)
    sensor = env.scene[FEET_SENSOR]
    real = sensor.data.found
    try:
        sensor.data.found = torch.zeros_like(real)
        assert torch.all(mdp.feet_flat_penalty(env, FEET_SENSOR, cfg) == 0)
    except AttributeError:
        pytest.skip("contact data is read-only in this mjlab version")
    finally:
        try:
            sensor.data.found = real
        except AttributeError:
            pass


@pytest.mark.skip(reason="feet_flat reward is not in the current reward config; re-enable if it returns")
def test_reward_cfg_signs():
    cfg = make_open_duck_env_cfg(stage="forward")
    r = cfg.rewards
    assert "flat_orientation_l2" not in r  # replaced by upright
    assert r["upright"].weight > 0  # Gaussian reward: positive
    assert r["feet_flat"].weight < 0  # cost >= 0: negative
