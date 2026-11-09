"""RSL-RL PPO hyperparameters for Open Duck Mini v2.

Starts from mjlab's Unitree G1 velocity config (tasks/velocity/config/g1/rl_cfg.py),
which is the reference mjlab ships for bipeds.
"""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


def open_duck_ppo_runner_cfg(experiment_name: str = "open_duck_velocity") -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            # Running mean/std of the obs. Exported INSIDE the ONNX graph, so the
            # runtime feeds raw obs (verify in guide Step 3/5 with sim2sim.py --compare-ckpt).
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.01,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        experiment_name=experiment_name,
        # tensorboard needs no account (default for local runs). remote/train.sh
        # switches to wandb when the machine has a W&B key (remote/wandb_login.sh
        # or WANDB_API_KEY): metrics, videos, .pt and .onnx are then uploaded.
        logger="tensorboard",
        wandb_project="open_duck_rl",
        save_interval=100,
        num_steps_per_env=24,
        max_iterations=5_000,
    )
