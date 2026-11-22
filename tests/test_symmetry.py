"""Left/right mirror used for PPO symmetry augmentation (tasks/symmetry.py).

A wrong sign here trains the policy on physically impossible mirror states, so
every rule is checked against the MJCF instead of trusted:
  1. joint signs: moving a joint and its mirrored twin gives mirrored foot/head motion
  2. HOME maps to itself
  3. gyro / gravity: mirror the free-body state in MuJoCo, rebuild the obs with
     sim2sim.py, compare with mirror_group() of the original obs
  4. the augmentation function on a built env: shapes, involution, every term covered
  5. the PPO cfg carries symmetry_cfg and the function path resolves

Run: uv run pytest tests/test_symmetry.py -v
"""

import importlib.util
import os
import sys
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import open_duck_rl.tasks  # noqa: E402, F401
from open_duck_rl.robot import constants as C  # noqa: E402
from open_duck_rl.tasks import symmetry as S  # noqa: E402
from open_duck_rl.tasks import velocity_env_cfg as V  # noqa: E402

M = np.diag([1.0, -1.0, 1.0])


def load_sim2sim():
    path = Path(__file__).resolve().parents[1] / "scripts" / "sim2sim.py"
    spec = importlib.util.spec_from_file_location("sim2sim", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sim2sim"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def sim2sim_mod():
    return load_sim2sim()


@pytest.fixture(scope="module")
def env():
    from mjlab.envs import ManagerBasedRlEnv

    cfg = V.make_open_duck_env_cfg(stage="forward")
    cfg.scene.num_envs = 4
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    e.reset()
    yield e
    e.close()


# --- 1, 2: joints -------------------------------------------------------------


def test_joint_signs_match_kinematics(sim2sim_mod):
    m = mujoco.MjModel.from_xml_path(str(sim2sim_mod.SCENE_XML))
    d = mujoco.MjData(m)
    root = m.body(sim2sim_mod.ROOT_BODY).id

    def home():
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
        for j in C.JOINT_NAMES:
            d.qpos[m.joint(j).qposadr[0]] = C.HOME_JOINT_POS[j]
        d.qpos[3:7] = [1, 0, 0, 0]
        mujoco.mj_forward(m, d)

    def pts():
        R = d.xmat[root].reshape(3, 3)
        rel = lambda p: R.T @ (p - d.xpos[root])  # noqa: E731
        return [rel(d.site_xpos[m.site(s).id]) for s in C.FOOT_SITES] + [
            rel(d.xipos[m.body("head_assembly").id])
        ]

    delta = 0.2
    for j in C.JOINT_NAMES:
        if j.startswith("right_"):
            continue
        base = j[5:] if j.startswith("left_") else j
        sign = S.JOINT_MIRROR_SIGN[base]
        home()
        p0 = pts()
        d.qpos[m.joint(j).qposadr[0]] += delta
        mujoco.mj_forward(m, d)
        moved = pts()
        home()
        twin = "right_" + base if j.startswith("left_") else j
        d.qpos[m.joint(twin).qposadr[0]] += sign * delta
        mujoco.mj_forward(m, d)
        twin_moved = pts()
        k_src, k_dst = (0, 1) if j.startswith("left_") else (2, 2)
        want = M @ (moved[k_src] - p0[k_src])
        got = twin_moved[k_dst] - p0[k_dst]
        # The CAD is mirrored to ~2 mm (head COM 3.8 mm off-centre); a wrong sign is 10+ mm off.
        assert np.linalg.norm(got - want) < 0.003, (j, sign, got, want)


def test_home_maps_to_itself():
    home = torch.tensor([C.HOME_JOINT_POS[j] for j in C.JOINT_NAMES])
    assert torch.allclose(S.mirror_actions(home), home)


def test_joint_mirror_is_involution():
    x = torch.randn(5, len(C.JOINT_NAMES))
    assert torch.allclose(S.mirror_actions(S.mirror_actions(x)), x)


# --- 3: free-body state -> gyro / gravity -------------------------------------


def test_mirrored_state_gives_mirrored_imu_obs(env, sim2sim_mod):
    from mjlab.rl.exporter_utils import list_to_csv_str

    from open_duck_rl.tasks import open_duck_export_metadata

    meta = {
        k: list_to_csv_str(v) if isinstance(v, list) else str(v)
        for k, v in open_duck_export_metadata(env, "test").items()
    }
    sim = sim2sim_mod.Sim2Sim(meta, sess=None)
    m, d = sim.model, sim.data
    rng = np.random.default_rng(0)

    # Random but plausible state: tilted, spinning, legs moved off HOME.
    q_rel = rng.uniform(-0.3, 0.3, len(C.JOINT_NAMES))
    qd = rng.uniform(-2, 2, len(C.JOINT_NAMES))
    quat = np.array([1.0, 0.15, -0.1, 0.3])
    quat /= np.linalg.norm(quat)
    lin, ang_local = rng.uniform(-0.5, 0.5, 3), rng.uniform(-2, 2, 3)

    def set_state(q_rel, qd, quat, lin, ang_local):
        sim.reset()
        d.qpos[3:7] = quat
        d.qpos[sim.qpos_adr] = sim.default_q + q_rel
        d.qvel[sim.qvel_adr] = qd
        d.qvel[0:3] = lin
        d.qvel[3:6] = ang_local
        mujoco.mj_forward(m, d)
        sim.command = np.array([0.1, 0.05, 0.3])
        return {n: sim.obs_term(n).copy() for n in ("base_ang_vel", "projected_gravity", "joint_pos", "command")}

    orig = set_state(q_rel, qd, quat, lin, ang_local)

    perm, sign = np.array(S._PERM), np.array(S._SIGN)
    w, x, y, z = quat
    mir = set_state(
        q_rel[perm] * sign,
        qd[perm] * sign,
        np.array([w, -x, y, -z]),
        M @ lin,
        np.array([-1.0, 1.0, -1.0]) * ang_local,
    )
    for name in ("base_ang_vel", "projected_gravity", "joint_pos"):
        p, s = S.TERM_MIRROR[name]
        np.testing.assert_allclose(mir[name], orig[name][p] * np.array(s), atol=1e-6, err_msg=name)


# --- 4: augmentation function on a built env ----------------------------------


def test_augmentation_on_env_obs(env):
    obs = env.observation_manager.compute()
    from tensordict import TensorDict

    td = TensorDict({g: obs[g] for g in ("actor", "critic")}, batch_size=[env.num_envs])
    actions = torch.randn(env.num_envs, env.action_manager.total_action_dim)

    obs_aug, act_aug = S.mirror_obs_and_actions(env, obs=td, actions=actions)
    assert obs_aug.batch_size[0] == 2 * env.num_envs and act_aug.shape[0] == 2 * env.num_envs
    assert torch.equal(obs_aug["actor"][: env.num_envs], td["actor"])
    for g in ("actor", "critic"):
        twice = S.mirror_group(env, g, S.mirror_group(env, g, td[g]))
        assert torch.allclose(twice, td[g]), g
    # The actor block inside the critic must be mirrored the same way as the actor group.
    n_actor = td["actor"].shape[1]
    assert torch.allclose(
        S.mirror_group(env, "critic", td["critic"])[:, :n_actor], S.mirror_group(env, "actor", td["actor"])
    )


def test_every_obs_term_has_a_rule(env):
    om = env.observation_manager
    for g in ("actor", "critic"):
        missing = [n for n in om.active_terms[g] if n not in S.TERM_MIRROR]
        assert not missing, (g, missing)


# --- 5: PPO cfg ---------------------------------------------------------------


def test_ppo_cfg_has_symmetry():
    from rsl_rl.utils import resolve_callable

    from open_duck_rl.rl_cfg import open_duck_ppo_runner_cfg

    alg = asdict(open_duck_ppo_runner_cfg())["algorithm"]
    sym = alg["symmetry_cfg"]
    assert sym["use_data_augmentation"] is True
    assert resolve_callable(sym["data_augmentation_func"]) is S.mirror_obs_and_actions
