"""Record a scripted sim2sim demo as an mp4: forward, backward, left, right (5 s each), then one
full turn to the left and one full turn to the right.

Runs the same Sim2Sim loop as scripts/sim2sim.py (CPU MuJoCo, training solver, same ONNX
interface) but drives the command from a schedule and renders the viewer's view offscreen:
a camera tracking the base with sim2sim.py's CAM_DISTANCE / CAM_ELEVATION / CAM_AZIMUTH. The
interactive viewer window itself cannot be screen-captured from a script, so the frames are
rendered from the identical camera instead.

  MUJOCO_GL=egl uv run python scripts/record_sim2sim.py logs/rsl_rl/open_duck_omni/<run>/<run>.onnx
  ... --speed 0.1 --wz 1.0 --seconds 5 --pause 1.0 --out demo.mp4

Command sign convention (same as the viewer): +vx forward, +vy left, +wz counter-clockwise (left turn).
A turn ends when the unwrapped heading has changed by 360 deg (capped at --turn-max-seconds).
Between segments the command is zero for --pause seconds so each gait starts from standing.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from sim2sim import (  # noqa: E402
    CAM_AZIMUTH,
    CAM_DISTANCE,
    CAM_ELEVATION,
    FALL_ANGLE,
    SCENE_XML,
    SOLVERS,
    Sim2Sim,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("onnx", help="policy exported by mjlab (logs/rsl_rl/<exp>/<run>/<run>.onnx)")
    p.add_argument("--out", help="output mp4 (default: <onnx dir>/sim2sim_demo.mp4)")
    p.add_argument("--speed", type=float, default=0.1, help="|vx| and |vy| of the walking segments (m/s)")
    p.add_argument("--wz", type=float, default=1.0, help="|wz| of the turning segments (rad/s)")
    p.add_argument("--seconds", type=float, default=5.0, help="duration of each walking direction")
    p.add_argument("--pause", type=float, default=1.0, help="zero-command seconds before and between segments")
    p.add_argument("--turn-max-seconds", type=float, default=20.0, help="safety cap for one full turn")
    p.add_argument("--size", type=int, nargs=2, default=(960, 720), metavar=("W", "H"))
    p.add_argument("--fps", type=int, default=25, help="video fps; frames are rendered every step_dt * 50 / fps")
    p.add_argument("--solver", choices=SOLVERS, default="train")
    p.add_argument("--azimuth", type=float, default=CAM_AZIMUTH,
                   help="camera azimuth in deg (default = viewer: side view; 0 or 180 look along the robot's x axis)")
    p.add_argument("--elevation", type=float, default=CAM_ELEVATION)
    args = p.parse_args()

    out = Path(args.out) if args.out else Path(args.onnx).resolve().parent / "sim2sim_demo.mp4"
    sim = Sim2Sim.from_onnx(args.onnx, Path(SCENE_XML), args.solver)
    m, d = sim.model, sim.data
    width, height = args.size
    render_every = max(1, round(1.0 / (sim.step_dt * args.fps)))  # policy steps per video frame
    fps = 1.0 / (sim.step_dt * render_every)

    m.vis.global_.offwidth = max(m.vis.global_.offwidth, width)  # the scene XML's offscreen buffer is 640 wide
    m.vis.global_.offheight = max(m.vis.global_.offheight, height)
    renderer = mujoco.Renderer(m, height, width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = sim.root_id
    cam.distance, cam.elevation, cam.azimuth = CAM_DISTANCE, args.elevation, args.azimuth

    writer = imageio.get_writer(str(out), fps=fps, codec="libx264", quality=8, macro_block_size=1)
    state = {"step": 0, "label": "", "fell": None, "yaw0": sim.yaw(), "yaw_prev": sim.yaw(), "yaw_acc": 0.0}

    def step() -> None:
        sim.policy_step()
        sim.physics_step()
        y = sim.yaw()
        state["yaw_acc"] += (y - state["yaw_prev"] + math.pi) % (2 * math.pi) - math.pi
        state["yaw_prev"] = y
        if state["fell"] is None and (sim.tilt() > FALL_ANGLE or d.qpos[2] < 0.08):
            state["fell"] = state["step"] * sim.step_dt
        state["step"] += 1
        if state["step"] % render_every == 0:
            renderer.update_scene(d, cam)
            img = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(img)
            c = sim.command
            draw.rectangle((0, 0, 400, 56), fill=(0, 0, 0))
            draw.text((8, 6), f"{state['label']}   t = {state['step'] * sim.step_dt:5.1f} s", fill=(255, 255, 255))
            draw.text((8, 22), f"cmd vx {c[0]:+.2f}  vy {c[1]:+.2f}  wz {c[2]:+.2f}", fill=(255, 255, 255))
            if state["fell"] is not None:
                draw.text((8, 38), f"FELL at {state['fell']:.1f} s", fill=(255, 80, 80))
            writer.append_data(np.asarray(img))

    def hold(label: str, cmd: tuple[float, float, float], seconds: float) -> None:
        sim.command[:] = cmd
        state["label"] = label
        for _ in range(int(round(seconds / sim.step_dt))):
            step()

    def turn(label: str, wz: float) -> float:
        sim.command[:] = (0.0, 0.0, wz)
        state["label"] = label
        state["yaw_acc"] = 0.0
        n = 0
        while abs(state["yaw_acc"]) < 2 * math.pi and n * sim.step_dt < args.turn_max_seconds:
            step()
            n += 1
        return n * sim.step_dt

    v, w = args.speed, args.wz
    hold("stand", (0, 0, 0), args.pause)
    for label, cmd in [("forward", (v, 0, 0)), ("backward", (-v, 0, 0)), ("left (sidestep)", (0, v, 0)),
                       ("right (sidestep)", (0, -v, 0))]:
        hold(label, cmd, args.seconds)
        hold("stand", (0, 0, 0), args.pause)
    t_left = turn("turn left (CCW)", +w)
    hold("stand", (0, 0, 0), args.pause)
    t_right = turn("turn right (CW)", -w)
    hold("stand", (0, 0, 0), args.pause)
    writer.close()

    print(f"policy        : {args.onnx}")
    print(f"commands      : walk {v} m/s for {args.seconds} s each; turn |wz| {w} rad/s, "
          f"left turn {t_left:.1f} s, right turn {t_right:.1f} s")
    print(f"fell          : {'no' if state['fell'] is None else 'YES at %.1f s' % state['fell']}")
    print(f"video         : {out}  ({width}x{height}, {fps:.1f} fps, {state['step'] * sim.step_dt:.1f} s)")


if __name__ == "__main__":
    main()
