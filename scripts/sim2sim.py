"""Sim2sim: run an mjlab-exported ONNX policy in plain CPU MuJoCo (guide Step 3/5).

Different engine settings from training on purpose (mujoco C instead of
mujoco_warp, the Playground scene's own <option> and XML actuators). If the gait
survives this, obs order / normalization / dt / actuator setup are consistent.

Everything about the policy interface is read from the ONNX metadata that
mjlab attaches on export (joint_names, default_joint_pos, action_scale,
observation_names, step_dt, ...). This file's obs builders are the reference
implementation the real-robot runtime must reproduce, term by term.

Usage (local CPU):
  # Viewer, keyboard control
  uv run python scripts/sim2sim.py logs/rsl_rl/open_duck_velocity/<run>/<run>.onnx
  # Headless pass/fail (no display needed)
  uv run python scripts/sim2sim.py <policy.onnx> --headless --duration 10 --cmd 0.1 0 0
  # Also check ONNX == PyTorch checkpoint on real sim observations (Step 5)
  uv run python scripts/sim2sim.py <policy.onnx> --headless --compare-ckpt <run>/model_XXXX.pt

Viewer keys: Up/Down = +-vx, Left/Right = +-vy, Q/E = +-yaw, Space = stop,
             Backspace = reset pose.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import mujoco
import numpy as np
import onnx
import onnxruntime as ort

SCENE_XML = (
    Path(__file__).resolve().parents[1]
    / "src/open_duck_rl/robot/xmls/scene_flat_terrain.xml"
)
ROOT_BODY = "base"
# Start height = training reset (constants.HOME_BASE_HEIGHT). The XML keyframe
# has z=0.15, which starts the soles ~1.7 cm inside the floor and pops the robot.
START_BASE_HEIGHT = 0.16
GYRO_SENSOR = "gyro"

# Command ranges for keyboard control (Playground joystick ranges).
VX_MAX, VY_MAX, WZ_MAX = 0.15, 0.2, 1.0
FALL_ANGLE = math.radians(60.0)  # same as training termination


def load_policy(path: str) -> tuple[ort.InferenceSession, dict[str, str]]:
    meta = {p.key: p.value for p in onnx.load(path).metadata_props}
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return sess, meta


def csv_floats(s: str) -> np.ndarray:
    return np.array([float(x) for x in s.split(",")], dtype=np.float64)


class Sim2Sim:
    def __init__(
        self,
        meta: dict[str, str],
        sess: ort.InferenceSession | None = None,
        scene_xml: Path = SCENE_XML,
    ):
        """`meta` is the ONNX metadata dict. `sess` may be None to use only the
        obs builders (tests/test_obs_layout.py does this)."""
        self.sess, self.meta = sess, meta
        m = self.meta
        missing = {"joint_names", "default_joint_pos", "action_scale", "observation_names"} - m.keys()
        if missing:
            raise ValueError(f"policy lacks mjlab metadata {missing}; export it with mjlab.")
        hist = csv_floats(m.get("observation_terms_history_length", "0"))
        if np.any(hist > 0):
            raise NotImplementedError("Observation history is not supported by this script.")

        self.joint_names = m["joint_names"].split(",")
        self.default_q = csv_floats(m["default_joint_pos"])
        self.action_scale = csv_floats(m["action_scale"])  # scalar or per-joint
        self.obs_names = m["observation_names"].split(",")
        self.obs_scales = csv_floats(m.get("observation_terms_scale", ",".join(["1"] * len(self.obs_names))))
        self.step_dt = float(m.get("step_dt", 0.02))
        self.gait_period = float(m["gait_period"]) if "gait_period" in m else None
        if "gait_phase" in self.obs_names and self.gait_period is None:
            raise ValueError("Policy uses gait_phase but metadata has no gait_period.")

        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.data = mujoco.MjData(self.model)
        physics_dt = float(m.get("physics_dt", self.model.opt.timestep))
        self.model.opt.timestep = physics_dt
        self.decimation = int(round(self.step_dt / physics_dt))

        # Map by name; never assume the XML order equals the policy order.
        md = self.model
        self.qpos_adr = np.array([md.joint(n).qposadr[0] for n in self.joint_names])
        self.qvel_adr = np.array([md.joint(n).dofadr[0] for n in self.joint_names])
        act_by_joint = {md.joint(md.actuator_trnid[i, 0]).name: i for i in range(md.nu)}
        self.act_ids = np.array([act_by_joint[n] for n in self.joint_names])
        self.root_id = md.body(ROOT_BODY).id
        gyro = md.sensor(GYRO_SENSOR)
        self.gyro_slice = slice(gyro.adr[0], gyro.adr[0] + 3)

        self.input_name = sess.get_inputs()[0].name if sess else None
        self.obs_dim = sess.get_inputs()[0].shape[-1] if sess else None
        self.command = np.zeros(3)
        self.reset()

    @classmethod
    def from_onnx(cls, onnx_path: str, scene_xml: Path = SCENE_XML) -> "Sim2Sim":
        sess, meta = load_policy(onnx_path)
        return cls(meta, sess, scene_xml)

    # -- state ---------------------------------------------------------------

    def reset(self) -> None:
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        self.data.qpos[self.qpos_adr] = self.default_q
        self.data.qpos[2] = START_BASE_HEIGHT
        self.data.ctrl[self.act_ids] = self.default_q
        mujoco.mj_forward(self.model, self.data)
        self.last_action = np.zeros(len(self.joint_names))
        self.step_count = 0

    def projected_gravity(self) -> np.ndarray:
        rot = self.data.xmat[self.root_id].reshape(3, 3)  # body -> world
        return rot.T @ np.array([0.0, 0.0, -1.0])

    # -- observation: one builder per mjlab term name ---------------------------

    def obs_term(self, name: str) -> np.ndarray:
        d = self.data
        if name == "base_ang_vel":
            return d.sensordata[self.gyro_slice].copy()
        if name == "projected_gravity":
            return self.projected_gravity()
        if name == "joint_pos":
            return d.qpos[self.qpos_adr] - self.default_q
        if name == "joint_vel":
            return d.qvel[self.qvel_adr].copy()  # default joint vel is 0
        if name == "actions":
            return self.last_action.copy()
        if name == "command":
            return self.command.copy()
        if name == "gait_phase":
            phase = 2.0 * math.pi * self.step_count * self.step_dt / self.gait_period
            return np.array([math.sin(phase), math.cos(phase)])
        raise KeyError(f"No sim2sim builder for obs term '{name}'. Add one here AND in the runtime.")

    def observation(self) -> np.ndarray:
        parts = [self.obs_term(n) * s for n, s in zip(self.obs_names, self.obs_scales)]
        obs = np.concatenate(parts).astype(np.float32)
        if self.obs_dim is not None:
            assert obs.shape[0] == self.obs_dim, f"obs dim {obs.shape[0]} != policy input {self.obs_dim}"
        return obs

    # -- control ---------------------------------------------------------------

    def policy_step(self) -> np.ndarray:
        obs = self.observation()
        action = self.sess.run(None, {self.input_name: obs[None, :]})[0][0]
        self.last_action = action.astype(np.float64)
        self.data.ctrl[self.act_ids] = self.default_q + self.action_scale * self.last_action
        self.step_count += 1
        return obs

    def physics_step(self) -> None:
        for _ in range(self.decimation):
            mujoco.mj_step(self.model, self.data)

    def tilt(self) -> float:
        return math.acos(np.clip(-self.projected_gravity()[2], -1.0, 1.0))


def compare_with_checkpoint(sim: Sim2Sim, ckpt_path: str, observations: list[np.ndarray]) -> None:
    """Guide Step 5: same obs -> same action from ONNX and from the PyTorch
    checkpoint (normalizer + MLP rebuilt from the state dict)."""
    import torch

    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["actor_state_dict"]
    mean = sd["obs_normalizer._mean"].double()
    std = sd["obs_normalizer._std"].double()
    layers = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.")})
    obs = torch.tensor(np.stack(observations), dtype=torch.float64)
    x = (obs - mean) / (std + 1e-2)  # rsl_rl EmpiricalNormalization eps
    for i, li in enumerate(layers):
        x = x @ sd[f"mlp.{li}.weight"].double().T + sd[f"mlp.{li}.bias"].double()
        if i < len(layers) - 1:
            x = torch.nn.functional.elu(x)
    onnx_out = np.stack(
        [sim.sess.run(None, {sim.input_name: o[None, :]})[0][0] for o in observations]
    )
    err = np.abs(onnx_out - x.numpy()).max()
    no_norm = obs.clone()
    for i, li in enumerate(layers):
        no_norm = no_norm @ sd[f"mlp.{li}.weight"].double().T + sd[f"mlp.{li}.bias"].double()
        if i < len(layers) - 1:
            no_norm = torch.nn.functional.elu(no_norm)
    err_no_norm = np.abs(onnx_out - no_norm.numpy()).max()
    print(f"[compare] {len(observations)} obs | max|onnx - torch| = {err:.2e}"
          f" | without normalizer it would be {err_no_norm:.2e}")
    print("[compare] PASS: ONNX matches checkpoint, normalizer is inside the graph"
          if err < 1e-3 else "[compare] FAIL: ONNX and checkpoint disagree")


def run_headless(sim: Sim2Sim, duration: float, compare_ckpt: str | None) -> bool:
    n_steps = int(duration / sim.step_dt)
    start_xy = sim.data.qpos[:2].copy()
    recorded, vx, heights = [], [], []
    fell_at = None
    for i in range(n_steps):
        recorded.append(sim.policy_step())
        sim.physics_step()
        rot = sim.data.xmat[sim.root_id].reshape(3, 3)
        vx.append((rot.T @ sim.data.qvel[:3])[0])
        heights.append(sim.data.qpos[2])
        if sim.tilt() > FALL_ANGLE or sim.data.qpos[2] < 0.08:
            fell_at = (i + 1) * sim.step_dt
            break
    dist = np.linalg.norm(sim.data.qpos[:2] - start_xy)
    print(f"command (vx, vy, wz) = {tuple(float(c) for c in sim.command)}")
    print(f"survived      : {'NO, fell at %.2fs' % fell_at if fell_at else f'yes, {duration:.1f}s'}")
    print(f"mean vx (body): {np.mean(vx):+.3f} m/s   distance: {dist:.3f} m")
    print(f"base height   : mean {np.mean(heights):.3f}  min {np.min(heights):.3f}")
    if compare_ckpt:
        compare_with_checkpoint(sim, compare_ckpt, recorded[:200])
    return fell_at is None


def run_viewer(sim: Sim2Sim) -> None:
    import mujoco.viewer

    keys = {265: (0, VX_MAX), 264: (0, -VX_MAX), 263: (1, VY_MAX), 262: (1, -VY_MAX),
            81: (2, WZ_MAX), 69: (2, -WZ_MAX)}  # Up Down Left Right Q E

    def on_key(keycode: int) -> None:
        if keycode in keys:
            idx, val = keys[keycode]
            sim.command[:] = 0.0
            sim.command[idx] = val
        elif keycode == 32:  # Space
            sim.command[:] = 0.0
        elif keycode == 259:  # Backspace
            sim.reset()
        print(f"command (vx, vy, wz) = {np.round(sim.command, 3)}")

    with mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=on_key) as viewer:
        while viewer.is_running():
            t0 = time.time()
            sim.policy_step()
            sim.physics_step()
            viewer.sync()
            time.sleep(max(0.0, sim.step_dt - (time.time() - t0)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("onnx", help="policy exported by mjlab (logs/rsl_rl/<exp>/<run>/<run>.onnx)")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--duration", type=float, default=10.0)
    p.add_argument("--cmd", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("VX", "VY", "WZ"))
    p.add_argument("--compare-ckpt", help="model_*.pt from the same run (headless only)")
    p.add_argument("--scene", default=str(SCENE_XML))
    args = p.parse_args()

    sim = Sim2Sim.from_onnx(args.onnx, Path(args.scene))
    sim.command[:] = args.cmd
    print(f"obs terms : {list(zip(sim.obs_names, [sim.obs_term(n).shape[0] for n in sim.obs_names]))}")
    print(f"obs dim   : {sim.obs_dim}, step_dt {sim.step_dt}, decimation {sim.decimation}")
    if args.headless:
        ok = run_headless(sim, args.duration, args.compare_ckpt)
        raise SystemExit(0 if ok else 1)
    run_viewer(sim)


if __name__ == "__main__":
    main()
