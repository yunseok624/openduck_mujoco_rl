"""The sim <-> real-robot contract.

The actor observation order, the joint order and the HOME pose below are what
the real-robot runtime (Open_Duck_Mini_Runtime fork, guide Step 7) must
reproduce. If you change the obs on purpose, update EXPECTED_* here AND the
runtime obs builder in the same commit.

Tests:
  1. joint order / HOME == Open_Duck_Mini_Runtime HWI (fast, no sim)
  2. actor obs term order in the env cfg (fast, no sim)
  3. a real mjlab env (CPU) has those dims and that joint/actuator order
  4. scripts/sim2sim.py's obs builders, fed the mjlab state, reproduce mjlab's
     actor obs exactly -> the reference implementation for the runtime is right

3 and 4 build a mujoco_warp env on CPU; first run compiles kernels (~1 min).
Run: uv run pytest -v
"""

import importlib.util
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from open_duck_rl.robot import constants as C  # noqa: E402
from open_duck_rl.tasks import velocity_env_cfg as V  # noqa: E402

# Open_Duck_Mini_Runtime mini_bdx_runtime/rustypot_position_hwi.py: HWI.joints / init_pos
RUNTIME_JOINT_ORDER = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)  # fmt: skip
RUNTIME_INIT_POS = (0.0, 0.0, -0.63, 1.368, -0.784, 0.0, 0.0, 0.0, 0.0,
                    0.0, 0.0, 0.63, 1.368, -0.784)  # fmt: skip

N = len(RUNTIME_JOINT_ORDER)
EXPECTED_ACTOR_OBS = [
    ("base_ang_vel", 3),  # gyro, IMU frame, rad/s
    ("projected_gravity", 3),  # gravity unit vector in base frame, upright = (0, 0, -1)
    ("joint_pos", N),  # q - HOME, rad
    ("joint_vel", N),  # qd, rad/s (unscaled)
    ("actions", N),  # previous raw policy output (before * 0.25)
    ("command", 3),  # (vx, vy, wz)
]
GAIT_PHASE_OBS = ("gait_phase", 2)  # appended when USE_GAIT_PHASE


def expected_actor(gait: bool) -> list[tuple[str, int]]:
    return EXPECTED_ACTOR_OBS + ([GAIT_PHASE_OBS] if gait else [])


def load_sim2sim():
    path = Path(__file__).resolve().parents[1] / "scripts" / "sim2sim.py"
    spec = importlib.util.spec_from_file_location("sim2sim", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sim2sim"] = mod
    spec.loader.exec_module(mod)
    return mod


# --- 1, 2: config only --------------------------------------------------------


def test_joint_order_and_home_match_runtime():
    assert C.JOINT_NAMES == RUNTIME_JOINT_ORDER
    assert tuple(C.HOME_JOINT_POS[j] for j in C.JOINT_NAMES) == pytest.approx(RUNTIME_INIT_POS)


@pytest.mark.parametrize("gait", [False, True])
@pytest.mark.parametrize("stage", list(V.COMMAND_STAGES))
def test_actor_term_order_in_cfg(monkeypatch, stage, gait):
    monkeypatch.setattr(V, "USE_GAIT_PHASE", gait)
    for dr in (False, True):
        cfg = V.make_open_duck_env_cfg(stage=stage, enable_dr=dr)
        names = list(cfg.observations["actor"].terms)
        assert names == [n for n, _ in expected_actor(gait)], f"dr={dr}"


# --- 3, 4: built env ----------------------------------------------------------


@pytest.fixture(scope="module", params=[False, True], ids=["no_gait", "gait"])
def env(request):
    from mjlab.envs import ManagerBasedRlEnv

    mp = pytest.MonkeyPatch()
    mp.setattr(V, "USE_GAIT_PHASE", request.param)
    cfg = V.make_open_duck_env_cfg(stage="full")  # non-zero vx, vy, wz commands
    cfg.scene.num_envs = 2
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    yield e
    e.close()
    mp.undo()


def test_built_env_layout(env):
    om = env.observation_manager
    gait = "gait_phase" in om.active_terms["actor"]
    got = [(n, d[0]) for n, d in zip(om.active_terms["actor"], om.group_obs_term_dim["actor"])]
    assert got == expected_actor(gait)
    assert om.group_obs_dim["actor"] == (sum(d for _, d in expected_actor(gait)),)

    robot = env.scene["robot"]
    assert tuple(robot.joint_names) == RUNTIME_JOINT_ORDER
    # Action i drives joint i: actuator order must equal joint order.
    assert tuple(a.split("/")[-1] for a in robot.actuator_names) == RUNTIME_JOINT_ORDER
    assert robot.data.default_joint_pos[0].tolist() == pytest.approx(RUNTIME_INIT_POS)
    assert env.step_dt == pytest.approx(0.02)


def test_sim2sim_obs_builders_match_mjlab(env):
    """Copy the mjlab state into plain MuJoCo and rebuild the actor obs with
    sim2sim.py. Any frame, sign, order or offset mistake shows up here."""
    import mujoco
    from mjlab.rl.exporter_utils import list_to_csv_str

    from open_duck_rl.tasks import open_duck_export_metadata

    sim2sim = load_sim2sim()
    meta = {
        k: list_to_csv_str(v) if isinstance(v, list) else str(v)
        for k, v in open_duck_export_metadata(env, "test").items()
    }
    sim = sim2sim.Sim2Sim(meta, sess=None)

    torch.manual_seed(0)
    env.reset()
    # Training draws a random gait clock offset per episode; the runtime (and
    # sim2sim) start at offset 0. Check the runtime contract at offset 0.
    from open_duck_rl.tasks import mdp

    mdp.gait_phase_offset(env).zero_()
    for _ in range(25):  # small random actions: moving, but not falling
        env.step(0.3 * (2 * torch.rand(env.num_envs, N) - 1))
    assert not env.termination_manager.terminated.any(), "env reset mid-test; obs would not match"

    obs_mjlab = env.observation_manager.compute()["actor"][0].cpu().numpy()

    # Copy joint-by-joint, by name ("robot/<name>" in mjlab -> "<name>").
    mj_model = env.sim.mj_model
    qpos = env.sim.data.qpos[0].cpu().numpy()
    qvel = env.sim.data.qvel[0].cpu().numpy()
    for j in range(mj_model.njnt):
        name = mj_model.joint(j).name.split("/")[-1]
        src, dst = mj_model.joint(j), sim.model.joint(name)
        nq = 7 if src.type[0] == mujoco.mjtJoint.mjJNT_FREE else 1
        nv = 6 if nq == 7 else 1
        sim.data.qpos[dst.qposadr[0] : dst.qposadr[0] + nq] = qpos[src.qposadr[0] : src.qposadr[0] + nq]
        sim.data.qvel[dst.dofadr[0] : dst.dofadr[0] + nv] = qvel[src.dofadr[0] : src.dofadr[0] + nv]
    mujoco.mj_forward(sim.model, sim.data)
    sim.last_action = env.action_manager.action[0].cpu().numpy().astype(np.float64)
    sim.command = env.command_manager.get_command("twist")[0].cpu().numpy().astype(np.float64)
    sim.step_count = int(env.episode_length_buf[0])

    obs_sim2sim = sim.observation()
    offset = 0
    for name, dim in expected_actor("gait_phase" in sim.obs_names):
        a, b = obs_mjlab[offset : offset + dim], obs_sim2sim[offset : offset + dim]
        np.testing.assert_allclose(b, a, atol=1e-4, err_msg=f"obs term '{name}' differs")
        offset += dim
