"""Task registration. mjlab imports this module through the `mjlab.tasks`
entry point declared in pyproject.toml, so `uv run train <TASK_ID>` finds it."""

from mjlab.rl.exporter_utils import get_base_metadata
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from open_duck_rl.rl_cfg import open_duck_ppo_runner_cfg
from open_duck_rl.tasks.velocity_env_cfg import make_open_duck_env_cfg

STAND_TASK = "Mjlab-Stand-Flat-OpenDuck"
VELOCITY_TASK = "Mjlab-Velocity-Flat-OpenDuck"


def open_duck_export_metadata(env, run_name: str) -> dict:
    """mjlab's base ONNX metadata + the timing and gait-clock info sim2sim.py
    and the runtime need, so an .onnx file fully describes how to drive it."""
    md = get_base_metadata(env, run_name)
    md["step_dt"] = env.step_dt
    md["physics_dt"] = env.physics_dt
    om = env.observation_manager
    if "gait_phase" in om.active_terms["actor"]:
        md["gait_period"] = om.get_term_cfg("actor", "gait_phase").params["period"]
    return md


class OpenDuckOnPolicyRunner(VelocityOnPolicyRunner):
    """Exports ONNX (with open_duck_export_metadata) on every checkpoint save."""

    def get_export_metadata(self, run_name: str) -> dict:
        return open_duck_export_metadata(self.env.unwrapped, run_name)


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
