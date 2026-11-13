"""sim2sim: training solver (not the Playground XML 1-iteration one) and heading hold.

Under the XML <option iterations="1" ls_iterations="5"> policies that walk straight
in mjlab turned up to -46 deg per 20 s; with the training solver they do not.

Run: uv run pytest tests/test_sim2sim_solver.py -v   (no env build, fast)
"""

import importlib.util
import math
from pathlib import Path

import mujoco
import pytest

from open_duck_rl.tasks import velocity_env_cfg as V

ROOT = Path(__file__).resolve().parents[1]


def load_sim2sim():
    spec = importlib.util.spec_from_file_location("sim2sim", ROOT / "scripts/sim2sim.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_train_solver_matches_env_cfg():
    s = load_sim2sim()
    mj = V.make_open_duck_env_cfg(stage="forward").sim.mujoco
    assert s.TRAIN_SOLVER["iterations"] == mj.iterations
    assert s.TRAIN_SOLVER["ls_iterations"] == mj.ls_iterations
    assert s.TRAIN_SOLVER["integrator"] == mj.integrator
    assert mj.disableflags == ()


def test_apply_solver_overrides_xml_option():
    s = load_sim2sim()
    m = mujoco.MjModel.from_xml_path(str(s.SCENE_XML))
    assert m.opt.iterations == 1  # the XML option this guards against
    s.apply_solver(m, "xml")
    assert m.opt.iterations == 1
    s.apply_solver(m, "train")
    assert (m.opt.iterations, m.opt.ls_iterations) == (10, 20)
    assert m.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    assert m.opt.disableflags == 0


def test_heading_wz_is_clipped_p_control():
    s = load_sim2sim()
    assert s.heading_wz(0.0, 0.0) == 0.0
    assert s.heading_wz(0.01, 0.0) == pytest.approx(s.HEADING_KP * 0.01)  # small error: proportional
    assert s.heading_wz(1.0, 0.0) == s.HEADING_WZ_MAX  # large error: clipped
    assert s.heading_wz(-1.0, 0.0) == -s.HEADING_WZ_MAX
    # wraps: target +179 deg, yaw -179 deg is a 2 deg error, turn negative (the short way)
    assert s.heading_wz(math.radians(179), math.radians(-179)) == pytest.approx(-math.radians(2), abs=1e-9)
    # forward-stage policies track at most ~0.05 rad/s; never ask for more
    assert s.HEADING_WZ_MAX <= 0.05
    assert s.MOVE_THRESHOLD == V.MOVE_THRESHOLD
