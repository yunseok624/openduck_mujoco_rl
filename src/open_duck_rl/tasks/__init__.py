"""Task registration. mjlab imports this module through the `mjlab.tasks`
entry point declared in pyproject.toml, so `uv run train <TASK_ID>` finds it."""

from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from open_duck_rl.rl_cfg import open_duck_ppo_runner_cfg
from open_duck_rl.tasks.velocity_env_cfg import make_open_duck_env_cfg

STAND_TASK = "Mjlab-Stand-Flat-OpenDuck"
VELOCITY_TASK = "Mjlab-Velocity-Flat-OpenDuck"
OMNI_TASK = "Mjlab-Velocity-Omni-OpenDuck"


def open_duck_extra_metadata(env) -> dict:
    """Timing and gait-clock info that mjlab's base metadata lacks."""
    md = {"step_dt": env.step_dt, "physics_dt": env.physics_dt}
    om = env.observation_manager
    if "gait_phase" in om.active_terms["actor"]:
        md["gait_period"] = om.get_term_cfg("actor", "gait_phase").params["period"]
    return md


def open_duck_export_metadata(env, run_name: str) -> dict:
    """mjlab's base ONNX metadata + the timing and gait-clock info sim2sim.py
    and the runtime need, so an .onnx file fully describes how to drive it."""
    return {**get_base_metadata(env, run_name), **open_duck_extra_metadata(env)}


class OpenDuckOnPolicyRunner(VelocityOnPolicyRunner):
    """Exports ONNX (with open_duck_export_metadata) on every checkpoint save.

    mjlab 1.6.0 VelocityOnPolicyRunner.save() calls get_base_metadata()
    directly and never asks the runner for metadata, so a get_export_metadata()
    override is dead code. Re-attach the full metadata after the parent save
    instead. Without this, gait_period / step_dt never reached the .onnx and
    sim2sim refused gait-phase policies (run 2026-11-22_05-56-57).
    """

    def save(self, path: str, infos=None):
        super().save(path, infos)
        _, _, onnx_path = self._get_export_paths(path)
        if not onnx_path.exists():
            return  # parent already printed the export failure
        try:
            # The parent already attached the base keys; add only ours.
            attach_metadata_to_onnx(str(onnx_path), open_duck_extra_metadata(self.env.unwrapped))
        except Exception as e:
            print(f"[WARN] ONNX metadata attach failed (training continues): {e}")


# Guide Step 3: all commands 0. Short run to validate train -> ONNX -> sim2sim.
register_mjlab_task(
    task_id=STAND_TASK,
    env_cfg=make_open_duck_env_cfg(stage="stand"),
    play_env_cfg=make_open_duck_env_cfg(stage="stand", play=True),
    rl_cfg=open_duck_ppo_runner_cfg("open_duck_stand"),
    runner_cls=OpenDuckOnPolicyRunner,
)

# Guide Step 4: forward only by default. Widen the ranges from the CLI and
# resume the previous run (tuples are Python literals, so quote them):
#   uv run train Mjlab-Velocity-Flat-OpenDuck --agent.resume True --agent.load-run <run> \
#     --env.commands.twist.ranges.lin-vel-x "(-0.15, 0.15)" \
#     --env.commands.twist.ranges.lin-vel-y "(-0.2, 0.2)"
register_mjlab_task(
    task_id=VELOCITY_TASK,
    env_cfg=make_open_duck_env_cfg(stage="forward"),
    play_env_cfg=make_open_duck_env_cfg(stage="forward", play=True),
    rl_cfg=open_duck_ppo_runner_cfg("open_duck_velocity"),
    runner_cls=OpenDuckOnPolicyRunner,
)

# Forward / backward / sideways / turning, trained from scratch in one run
# (do not resume a forward checkpoint: it restores the step counter, which jumps
# the action_rate curriculum to -1.0, and its policy std is ~0.05).
register_mjlab_task(
    task_id=OMNI_TASK,
    env_cfg=make_open_duck_env_cfg(stage="omni"),
    play_env_cfg=make_open_duck_env_cfg(stage="omni", play=True),
    rl_cfg=open_duck_ppo_runner_cfg("open_duck_omni"),
    runner_cls=OpenDuckOnPolicyRunner,
)
