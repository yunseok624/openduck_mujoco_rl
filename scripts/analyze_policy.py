"""Gait / foot-tilt / robustness report for an exported forward policy, in plain MuJoCo.

Usage:
  uv run python scripts/analyze_policy.py logs/rsl_rl/open_duck_velocity/<run>/<run>.onnx
  uv run python scripts/analyze_policy.py <policy.onnx> --no-robust   # skip the slow part
  uv run python scripts/analyze_policy.py <policy.onnx> --solver xml  # 1-iteration stress test

Sections:
  gait    per command vx: speed, steps, air time, lift, stride, double support,
          trunk roll p-p, foot lateral spacing, servo torque saturation.
          Steps / air time / double support come from sole HEIGHT (airborne above
          10 mm, hysteresis down to 6 mm), not the contact flag: the flag flickers
          while a tilted foot peels off and used to count phantom touchdowns.
  tilt    stance sole tilt split into roll (+ = outer edge) and pitch, hip_roll
          deviation from HOME; mid-stance excludes 2 steps around touchdown/liftoff
  robust  falls out of N at vx=0.1 under latency, encoder bias, IMU pitch bias, obs noise;
          IMU pitch / roll bias sweep (-3..+3 deg)
  yaw     measured yaw rate vs commanded wz, and 60 s heading / lateral drift at wz=0
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim2sim import FALL_ANGLE, SOLVERS, Sim2Sim  # noqa: E402

FEET = ("left_foot", "right_foot")
SOLVER = "train"  # set from --solver; see sim2sim.TRAIN_SOLVER
AIR_UP, AIR_DOWN = 0.010, 0.006  # sole-site height (m) to count a foot as airborne / grounded again
TORQUE_LIMIT = 3.23  # STS3215 forcerange, N*m


def airborne(h: np.ndarray) -> np.ndarray:
    """Airborne mask from sole-site height with hysteresis (robust to contact-flag flicker)."""
    out, up = np.zeros(len(h), bool), False
    for i, x in enumerate(h):
        up = (x > AIR_UP) if not up else (x > AIR_DOWN)
        out[i] = up
    return out


class Probe:
    def __init__(self, sim: Sim2Sim):
        m = sim.model
        self.sim = sim
        self.sites = [m.site(n).id for n in FEET]
        self.bodies = [m.site_bodyid[s] for s in self.sites]
        self.floor = m.geom("floor").id  # floor is its own body, not world
        self.hip_roll = [list(sim.joint_names).index(n) for n in ("left_hip_roll", "right_hip_roll")]
        self.hip_yaw = [list(sim.joint_names).index(n) for n in ("left_hip_yaw", "right_hip_yaw")]
        # Foot yaw relative to the trunk at HOME (sim is at HOME right after reset).
        self.yaw0 = [0.0, 0.0]
        self.yaw0 = self.foot_yaw_rel()

    def foot_yaw_rel(self) -> list[float]:
        """Per-foot yaw relative to trunk yaw, minus the HOME value, in degrees."""
        d = self.sim.data
        R = d.xmat[self.sim.root_id].reshape(3, 3)
        trunk = math.atan2(R[1, 0], R[0, 0])
        out = []
        for j, s in enumerate(self.sites):
            fx = d.site_xmat[s].reshape(3, 3)[:, 0]
            rel = math.atan2(fx[1], fx[0]) - trunk
            rel = math.atan2(math.sin(rel), math.cos(rel))
            out.append(math.degrees(rel) - self.yaw0[j])
        return out

    def contacts(self) -> list[bool]:
        m, d = self.sim.model, self.sim.data
        out = [False, False]
        for k in range(d.ncon):
            g1, g2 = d.contact[k].geom1, d.contact[k].geom2
            for j, b in enumerate(self.bodies):
                if (m.geom_bodyid[g1] == b and g2 == self.floor) or (m.geom_bodyid[g2] == b and g1 == self.floor):
                    out[j] = True
        return out

    def frame(self):
        R = self.sim.data.xmat[self.sim.root_id].reshape(3, 3)
        yaw = math.atan2(R[1, 0], R[0, 0])
        fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        lat = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        return R, fwd, lat

    def sample(self) -> dict:
        d = self.sim.data
        R, fwd, lat = self.frame()
        row = {"c": self.contacts(), "z": [], "x": [], "out": [], "pitch": []}
        for j, s in enumerate(self.sites):
            zax = d.site_xmat[s].reshape(3, 3)[:, 2]
            roll = math.degrees(math.atan2(zax @ lat, zax[2]))
            row["out"].append(roll if j == 0 else -roll)  # + = standing on the outer edge
            row["pitch"].append(math.degrees(math.atan2(zax @ fwd, zax[2])))
            row["z"].append(d.site_xpos[s][2])
            row["x"].append(d.site_xpos[s] @ fwd)
        row["spacing"] = (R.T @ (d.site_xpos[self.sites[0]] - d.site_xpos[self.sites[1]]))[1]
        row["vx"] = (R.T @ d.qvel[:3])[0]
        row["trunk_roll"] = math.degrees(math.atan2(R[2, 1], R[2, 2]))
        q = d.qpos[self.sim.qpos_adr] - self.sim.default_q
        row["hip_roll"] = [math.degrees(q[i]) for i in self.hip_roll]
        row["hip_yaw"] = [math.degrees(q[i]) for i in self.hip_yaw]
        row["tau"] = d.actuator_force[self.sim.act_ids].copy()
        fy = self.foot_yaw_rel()
        row["toe_in"] = [-fy[0], fy[1]]  # + = toe pointing inward (left foot is +y)
        return row


def rollout(path: str, vx: float, seconds: float = 10.0) -> tuple[list[dict], float]:
    sim = Sim2Sim.from_onnx(path, solver=SOLVER)
    probe = Probe(sim)
    sim.command[:] = (vx, 0.0, 0.0)
    rows = []
    for _ in range(int(seconds / sim.step_dt)):
        sim.policy_step()
        sim.physics_step()
        rows.append(probe.sample())
    return rows[len(rows) // 2:], sim.step_dt  # second half: steady state


def runs_of(mask: np.ndarray, value: bool) -> list[int]:
    out, cur = [], 0
    for v in mask:
        if v == value:
            cur += 1
        elif cur:
            out.append(cur)
            cur = 0
    return out


def gait_and_tilt(path: str, vx: float) -> None:
    rows, dt = rollout(path, vx)
    dur = len(rows) * dt
    cflag = np.array([r["c"] for r in rows])  # contact flag: only for the flicker count
    z = np.array([r["z"] for r in rows])
    x = np.array([r["x"] for r in rows])
    out = np.array([r["out"] for r in rows])
    pitch = np.array([r["pitch"] for r in rows])
    hip = np.array([r["hip_roll"] for r in rows])
    hyaw = np.array([r["hip_yaw"] for r in rows])
    toe = np.array([r["toe_in"] for r in rows])
    sp = np.array([r["spacing"] for r in rows]) * 1000
    vxs = np.array([r["vx"] for r in rows])
    roll = np.array([r["trunk_roll"] for r in rows])
    tau = np.array([r["tau"] for r in rows])
    air = np.stack([airborne(z[:, j]) for j in range(2)], 1)
    c = ~air  # grounded = not airborne (sole height), used everywhere below
    print(f"\n[vx cmd {vx:.2f}] actual {vxs.mean():+.3f} m/s | double support {np.mean(c.all(1))*100:.0f}%"
          f" | trunk roll p-p {np.ptp(roll):.1f} deg | foot spacing {sp.mean():.0f} mm (min {sp.min():.0f})")
    for j, nm in enumerate(("L", "R")):
        cj = c[:, j]
        td = np.where(cj[1:] & ~cj[:-1])[0] + 1
        airs = np.array(runs_of(cj, False)) * dt
        stride = np.diff(x[td, j]) * 1000 if len(td) > 1 else np.array([0.0])
        lift = np.percentile(z[:, j] - z[:, j].min(), 95) * 1000
        mid = np.array([cj[k] and cj[max(0, k - 2):k + 3].all() for k in range(len(cj))])
        o = out[:, j]
        flick = int(np.sum(cflag[1:, j] & ~cflag[:-1, j]))
        print(f"  {nm}: steps {len(td)/dur:.1f}/s  air {airs.mean() if len(airs) else 0:.3f}s"
              f" (max {airs.max() if len(airs) else 0:.2f})  lift {lift:4.1f} mm  stride {stride.mean():5.1f} mm"
              f"  [contact-flag touchdowns {flick/dur:.1f}/s]"
              f" | outer-edge roll {o[cj].mean() if cj.any() else float('nan'):+5.1f} (mid {o[mid].mean() if mid.any() else float('nan'):+5.1f})"
              f"  >5deg {np.mean(np.abs(o[cj]) > 5)*100 if cj.any() else 0:3.0f}%"
              f"  pitch {pitch[cj, j].mean() if cj.any() else float('nan'):+4.1f}"
              f" | hip_roll {hip[:, j].mean():+5.1f} ({hip[:, j].min():+.1f}..{hip[:, j].max():+.1f})"
              f" | toe-in stance {toe[cj, j].mean() if cj.any() else float('nan'):+5.1f}"
              f"  hip_yaw {hyaw[:, j].mean():+5.1f} ({hyaw[:, j].min():+.1f}..{hyaw[:, j].max():+.1f})")
    names = list(Sim2Sim.from_onnx(path, solver=SOLVER).joint_names)
    sat = []
    for jn in ("left_knee", "right_knee", "left_ankle", "right_ankle"):
        t = np.abs(tau[:, names.index(jn)])
        sat.append(f"{jn} {np.mean(t > 0.9 * TORQUE_LIMIT)*100:.0f}% (max {t.max():.2f})")
    print(f"  torque >90% of {TORQUE_LIMIT} Nm: " + " | ".join(sat))


def robust(path: str, n: int = 12, seconds: float = 10.0) -> None:
    def one(kind: str, seed: int) -> bool:
        sim = Sim2Sim.from_onnx(path, solver=SOLVER)
        rng = np.random.default_rng(seed)
        sim.command[:] = (0.1, 0.0, 0.0)
        base = sim.obs_term
        enc = rng.uniform(-0.03, 0.03, len(sim.joint_names))
        a3 = math.radians(3.0)

        def obs_term(name):
            v = base(name)
            if kind == "encoder bias 0.03" and name == "joint_pos":
                v = v + enc
            if kind == "IMU pitch +3deg" and name == "projected_gravity":
                c, s = math.cos(a3), math.sin(a3)
                v = np.array([c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]])
            if kind == "obs noise":
                sc = {"base_ang_vel": 0.2, "projected_gravity": 0.05, "joint_pos": 0.01, "joint_vel": 1.5}.get(name, 0)
                v = v + rng.uniform(-sc, sc, v.shape)
            return v

        sim.obs_term = obs_term
        lag = {"latency 20ms": 1, "latency 40ms": 2}.get(kind, 0)
        queue = []
        for _ in range(int(seconds / sim.step_dt)):
            obs = sim.observation()
            a = sim.sess.run(None, {sim.input_name: obs[None, :]})[0][0].astype(np.float64)
            sim.last_action = a
            queue.append(a)
            act = queue.pop(0) if len(queue) > lag else np.zeros_like(a)
            sim.data.ctrl[sim.act_ids] = sim.default_q + sim.action_scale * act
            sim.step_count += 1
            sim.physics_step()
            if sim.tilt() > FALL_ANGLE or sim.data.qpos[2] < 0.08:
                return True
        return False

    print(f"\n[robustness, vx 0.1, falls / {n}]")
    for kind in ("none", "latency 20ms", "latency 40ms", "encoder bias 0.03", "IMU pitch +3deg", "obs noise"):
        print(f"  {kind:18s} {sum(one(kind, s) for s in range(n))}/{n}")


def imu_sweep(path: str, secs: float = 10.0) -> None:
    """vx 0.1 with a constant IMU tilt added to projected_gravity: falls and speed shift."""

    def trial(axis: str, deg: float) -> str:
        sim = Sim2Sim.from_onnx(path, solver=SOLVER)
        sim.command[:] = (0.1, 0.0, 0.0)
        base, a = sim.obs_term, math.radians(deg)

        def obs_term(name):
            v = base(name)
            if name == "projected_gravity":
                c, s = math.cos(a), math.sin(a)
                if axis == "pitch":
                    v = np.array([c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]])
                else:
                    v = np.array([v[0], c * v[1] + s * v[2], -s * v[1] + c * v[2]])
            return v

        sim.obs_term = obs_term
        x0 = sim.data.qpos[0]
        for k in range(int(secs / sim.step_dt)):
            sim.policy_step()
            sim.physics_step()
            if sim.tilt() > FALL_ANGLE or sim.data.qpos[2] < 0.08:
                return f"FALL {k * sim.step_dt:.1f}s"
        return f"ok v{(sim.data.qpos[0] - x0) / secs:.3f}"

    print("\n[IMU bias sweep, vx 0.1: ok + mean speed, or fall time]")
    for axis in ("pitch", "roll"):
        print(f"  {axis:5s} " + " | ".join(f"{d:+d}: {trial(axis, d)}" for d in (-3, -2, -1, 1, 2, 3)))


def yaw_report(path: str, secs: float = 60.0) -> None:
    """Does a yaw command turn the right way, and how far does wz=0 drift."""

    def yaw(sim):
        R = sim.data.xmat[sim.root_id].reshape(3, 3)
        return math.atan2(R[1, 0], R[0, 0])

    print("\n[yaw] measured rate (rad/s, last half of 10 s) for commanded wz at vx 0.1")
    parts = []
    for wz in (-0.05, 0.05):
        sim = Sim2Sim.from_onnx(path, solver=SOLVER)
        sim.command[:] = (0.1, 0.0, wz)
        ys, fell = [yaw(sim)], None
        for k in range(500):
            sim.policy_step()
            sim.physics_step()
            ys.append(yaw(sim))
            if sim.tilt() > FALL_ANGLE or sim.data.qpos[2] < 0.08:
                fell = k * sim.step_dt
                break
        if fell is not None:  # a tumbling body spins; its yaw rate is meaningless
            parts.append(f"cmd {wz:+.2f} -> FALL at {fell:.1f}s")
            continue
        ys = np.unwrap(ys)
        r = (ys[-1] - ys[250]) / (250 * sim.step_dt)
        parts.append(f"cmd {wz:+.2f} -> {r:+.3f}" + ("  (WRONG SIGN)" if r * wz < 0 else ""))
    print("  " + " | ".join(parts))
    for vx in (0.1, 0.15):
        sim = Sim2Sim.from_onnx(path, solver=SOLVER)
        sim.command[:] = (vx, 0.0, 0.0)
        y0, xy0 = yaw(sim), sim.data.qpos[:2].copy()
        for _ in range(int(secs / sim.step_dt)):
            sim.policy_step()
            sim.physics_step()
            if sim.tilt() > FALL_ANGLE:
                break
        d = sim.data.qpos[:2] - xy0
        lat = -math.sin(y0) * d[0] + math.cos(y0) * d[1]
        print(f"  wz=0 vx {vx}: after {secs:.0f}s heading {math.degrees(np.unwrap([y0, yaw(sim)])[1] - y0):+.1f} deg, lateral {lat*100:+.0f} cm")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("onnx")
    p.add_argument("--vx", type=float, nargs="+", default=(0.0, 0.05, 0.1, 0.15))
    p.add_argument("--no-robust", action="store_true")
    p.add_argument("--solver", choices=SOLVERS, default="train")
    a = p.parse_args()
    global SOLVER
    SOLVER = a.solver
    print(f"{a.onnx}  [solver {a.solver}]")
    for vx in a.vx:
        gait_and_tilt(a.onnx, vx)
    if not a.no_robust:
        robust(a.onnx)
        imu_sweep(a.onnx)
        yaw_report(a.onnx)


if __name__ == "__main__":
    main()
