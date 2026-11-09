"""Guide Step 2 completion check, headless, runs on a CPU laptop.

Builds the task with a few envs, runs a zero agent and a random agent, and
prints:
  - joint / actuator order and the actor obs layout (the runtime contract)
  - mean weighted reward per term (weight * value, before * step_dt)
  - termination counts

What "sensible" looks like:
  zero agent:   should mostly survive (HOME is statically stable); positive terms
                > 0, penalties small, few or no fell_over.
  random agent: should fall a lot; action_rate_l2 / torques clearly negative.

Usage:
  uv run python scripts/check_env.py
  uv run python scripts/check_env.py --stage stand --dr
"""

import argparse
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU unless the caller says otherwise.

import torch  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

import open_duck_rl.tasks  # noqa: E402, F401  (registers tasks)
from open_duck_rl.tasks.velocity_env_cfg import COMMAND_STAGES, make_open_duck_env_cfg  # noqa: E402


def run(env: ManagerBasedRlEnv, agent: str, steps: int) -> None:
    rm, tm = env.reward_manager, env.termination_manager
    sums = torch.zeros(len(rm.active_terms))
    term_counts = {name: 0 for name in tm.active_terms}
    env.reset()
    act_dim = env.action_manager.total_action_dim
    for _ in range(steps):
        if agent == "zero":
            action = torch.zeros(env.num_envs, act_dim, device=env.device)
        else:
            action = 2.0 * torch.rand(env.num_envs, act_dim, device=env.device) - 1.0
        env.step(action)
        sums += rm._step_reward.mean(dim=0).cpu()
        for name in tm.active_terms:
            term_counts[name] += int(tm.get_term(name).sum().item())

    print(f"\n--- {agent} agent, {env.num_envs} envs x {steps} steps ---")
    print(f"{'reward term':<24}{'weight':>9}{'mean(w*value)':>16}")
    for i, name in enumerate(rm.active_terms):
        w = rm.get_term_cfg(name).weight
        print(f"{name:<24}{w:>9.3g}{(sums[i] / steps).item():>16.4f}")
    print("terminations:", term_counts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=list(COMMAND_STAGES), default="forward")
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--steps", type=int, default=250)  # 5 s at 50 Hz
    p.add_argument("--dr", action="store_true", help="build with ENABLE_DR=True")
    args = p.parse_args()

    cfg = make_open_duck_env_cfg(stage=args.stage, enable_dr=args.dr)
    cfg.scene.num_envs = args.num_envs
    device = "cuda:0" if os.environ["CUDA_VISIBLE_DEVICES"] else "cpu"
    env = ManagerBasedRlEnv(cfg=cfg, device=device)

    robot = env.scene["robot"]
    print(f"stage={args.stage} dr={args.dr} device={device}")
    print("step_dt:", env.step_dt, " physics dt:", env.physics_dt)
    print("joints   :", list(robot.joint_names))
    print("actuators:", [a.split("/")[-1] for a in robot.actuator_names])
    print("default q:", [round(x, 3) for x in robot.data.default_joint_pos[0].tolist()])
    om = env.observation_manager
    for group in ("actor", "critic"):
        layout = list(zip(om.active_terms[group], om.group_obs_term_dim[group]))
        print(f"{group} obs {om.group_obs_dim[group]}: {layout}")

    run(env, "zero", args.steps)
    run(env, "random", args.steps)
    env.close()


if __name__ == "__main__":
    main()
