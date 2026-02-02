"""
PPO Trainer for Dynamic Hedging Agent.

Uses Stable Baselines3 PPO implementation with custom callbacks
for monitoring and early stopping.
"""

import os
import logging
from pathlib import Path
from typing import Dict, Optional, Any, Callable
from datetime import datetime

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback,
    EvalCallback,
    CheckpointCallback,
    CallbackList,
)
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

from ..env import DynamicHedgingEnv
from ..config import Config, PPOConfig

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HedgingMetricsCallback(BaseCallback):
    """
    Custom callback for logging hedging-specific metrics.
    """

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.episode_hedge_errors = []
        self.episode_transaction_costs = []
        self.episode_pnls = []

    def _on_step(self) -> bool:
        # Get info from environment
        infos = self.locals.get("infos", [])

        for info in infos:
            if "episode" in info:
                # Episode finished
                reward_components = info.get("reward_components", {})
                self.episode_hedge_errors.append(
                    reward_components.get("hedge_error", 0)
                )
                self.episode_transaction_costs.append(
                    info.get("total_transaction_cost", 0)
                )
                self.episode_pnls.append(info.get("total_pnl", 0))

        return True

    def _on_rollout_end(self) -> None:
        if len(self.episode_hedge_errors) > 0:
            self.logger.record(
                "hedging/mean_hedge_error",
                np.mean(self.episode_hedge_errors[-10:])
            )
            self.logger.record(
                "hedging/mean_transaction_cost",
                np.mean(self.episode_transaction_costs[-10:])
            )
            self.logger.record(
                "hedging/mean_pnl",
                np.mean(self.episode_pnls[-10:])
            )


class PPOTrainer:
    """
    PPO Trainer for the Dynamic Hedging agent.

    Handles:
    - Environment setup and normalization
    - Model training with callbacks
    - Evaluation and checkpointing
    - Hyperparameter configuration
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        log_dir: Optional[str] = None,
        experiment_name: Optional[str] = None,
    ):
        """
        Initialize the PPO trainer.

        Args:
            config: Configuration object
            log_dir: Directory for logs and checkpoints
            experiment_name: Name for this experiment
        """
        self.config = config or Config()
        self.ppo_config = self.config.ppo

        # Set up directories
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_name = experiment_name or f"ppo_hedging_{timestamp}"

        self.log_dir = Path(log_dir or self.ppo_config.tensorboard_log)
        self.experiment_dir = self.log_dir / self.experiment_name
        self.models_dir = self.experiment_dir / "models"
        self.eval_dir = self.experiment_dir / "eval"

        # Create directories
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(exist_ok=True)
        self.eval_dir.mkdir(exist_ok=True)

        # Environment and model placeholders
        self.env = None
        self.eval_env = None
        self.model = None

        # Set random seed
        set_random_seed(self.config.seed)

        logger.info(f"Initialized PPO trainer: {self.experiment_name}")

    def _make_env(self, seed: int = 0) -> Callable:
        """
        Create environment factory function.

        Args:
            seed: Random seed for environment

        Returns:
            Environment factory function
        """
        def _init():
            env = DynamicHedgingEnv(config=self.config)
            env = Monitor(env)
            return env

        return _init

    def setup_environments(self, n_envs: int = 1) -> None:
        """
        Set up training and evaluation environments.

        Args:
            n_envs: Number of parallel environments
        """
        logger.info(f"Setting up {n_envs} training environment(s)")

        # Create vectorized training environment
        env_fns = [self._make_env(seed=self.config.seed + i) for i in range(n_envs)]
        self.env = DummyVecEnv(env_fns)

        # Optionally normalize observations
        self.env = VecNormalize(
            self.env,
            norm_obs=True,
            norm_reward=True,
            clip_obs=10.0,
            clip_reward=10.0,
        )

        # Create evaluation environment (separate)
        eval_env_fn = [self._make_env(seed=self.config.seed + 1000)]
        self.eval_env = DummyVecEnv(eval_env_fn)
        self.eval_env = VecNormalize(
            self.eval_env,
            norm_obs=True,
            norm_reward=False,  # Don't normalize reward for eval
            training=False,
            clip_obs=10.0,
        )

    def create_model(self, policy_kwargs: Optional[Dict] = None) -> PPO:
        """
        Create the PPO model.

        Args:
            policy_kwargs: Additional policy keyword arguments

        Returns:
            PPO model instance
        """
        if self.env is None:
            raise RuntimeError("Call setup_environments() before create_model()")

        # Default policy architecture
        default_policy_kwargs = {
            "net_arch": dict(
                pi=self.ppo_config.policy_net_arch,
                vf=self.ppo_config.value_net_arch,
            ),
            "activation_fn": self._get_activation_fn(self.ppo_config.activation),
        }

        if policy_kwargs:
            default_policy_kwargs.update(policy_kwargs)

        self.model = PPO(
            policy="MlpPolicy",
            env=self.env,
            learning_rate=self._get_lr_schedule(),
            n_steps=self.ppo_config.n_steps,
            batch_size=self.ppo_config.batch_size,
            n_epochs=self.ppo_config.n_epochs,
            gamma=self.ppo_config.gamma,
            gae_lambda=self.ppo_config.gae_lambda,
            clip_range=self.ppo_config.clip_range,
            clip_range_vf=self.ppo_config.clip_range_vf,
            normalize_advantage=self.ppo_config.normalize_advantage,
            ent_coef=self.ppo_config.ent_coef,
            vf_coef=self.ppo_config.vf_coef,
            max_grad_norm=self.ppo_config.max_grad_norm,
            tensorboard_log=str(self.experiment_dir),
            policy_kwargs=default_policy_kwargs,
            verbose=self.ppo_config.verbose,
            seed=self.config.seed,
        )

        logger.info(f"Created PPO model with {self._count_parameters()} parameters")

        return self.model

    def _get_activation_fn(self, name: str):
        """Get activation function by name."""
        import torch.nn as nn

        activations = {
            "tanh": nn.Tanh,
            "relu": nn.ReLU,
            "elu": nn.ELU,
            "leaky_relu": nn.LeakyReLU,
        }
        return activations.get(name.lower(), nn.Tanh)

    def _get_lr_schedule(self) -> Callable:
        """Get learning rate schedule."""
        if self.ppo_config.lr_schedule == "linear":
            def linear_schedule(progress: float) -> float:
                return self.ppo_config.learning_rate * progress
            return linear_schedule
        else:
            return self.ppo_config.learning_rate

    def _count_parameters(self) -> int:
        """Count model parameters."""
        if self.model is None:
            return 0
        return sum(p.numel() for p in self.model.policy.parameters())

    def setup_callbacks(self) -> CallbackList:
        """
        Set up training callbacks.

        Returns:
            Callback list
        """
        callbacks = []

        # Evaluation callback
        eval_callback = EvalCallback(
            self.eval_env,
            best_model_save_path=str(self.models_dir / "best"),
            log_path=str(self.eval_dir),
            eval_freq=self.ppo_config.eval_freq,
            n_eval_episodes=self.ppo_config.n_eval_episodes,
            deterministic=True,
            render=False,
        )
        callbacks.append(eval_callback)

        # Checkpoint callback
        checkpoint_callback = CheckpointCallback(
            save_freq=self.ppo_config.eval_freq * 2,
            save_path=str(self.models_dir / "checkpoints"),
            name_prefix="hedging_ppo",
        )
        callbacks.append(checkpoint_callback)

        # Custom hedging metrics callback
        metrics_callback = HedgingMetricsCallback(verbose=1)
        callbacks.append(metrics_callback)

        return CallbackList(callbacks)

    def train(
        self,
        total_timesteps: Optional[int] = None,
        callback: Optional[BaseCallback] = None,
        progress_bar: bool = True,
    ) -> PPO:
        """
        Train the PPO agent.

        Args:
            total_timesteps: Total training timesteps (uses config if None)
            callback: Additional callback (combined with defaults)
            progress_bar: Show progress bar

        Returns:
            Trained model
        """
        if self.model is None:
            raise RuntimeError("Call create_model() before train()")

        timesteps = total_timesteps or self.ppo_config.total_timesteps

        # Set up callbacks
        default_callbacks = self.setup_callbacks()

        if callback:
            callbacks = CallbackList([default_callbacks, callback])
        else:
            callbacks = default_callbacks

        logger.info(f"Starting training for {timesteps} timesteps")

        # Train
        self.model.learn(
            total_timesteps=timesteps,
            callback=callbacks,
            progress_bar=progress_bar,
            tb_log_name="PPO",
        )

        # Save final model
        final_path = self.models_dir / "final_model"
        self.model.save(str(final_path))
        logger.info(f"Saved final model to {final_path}")

        # Save normalization statistics
        if isinstance(self.env, VecNormalize):
            norm_path = self.models_dir / "vec_normalize.pkl"
            self.env.save(str(norm_path))
            logger.info(f"Saved normalization stats to {norm_path}")

        return self.model

    def evaluate(
        self,
        n_episodes: int = 100,
        deterministic: bool = True,
    ) -> Dict[str, Any]:
        """
        Evaluate the trained model.

        Args:
            n_episodes: Number of evaluation episodes
            deterministic: Use deterministic actions

        Returns:
            Evaluation results dictionary
        """
        if self.model is None:
            raise RuntimeError("No model to evaluate")

        logger.info(f"Evaluating for {n_episodes} episodes")

        # Sync normalization stats
        if isinstance(self.env, VecNormalize) and isinstance(self.eval_env, VecNormalize):
            self.eval_env.obs_rms = self.env.obs_rms

        all_rewards = []
        all_pnls = []
        all_costs = []
        all_errors = []
        all_rehedges = []

        for _ in range(n_episodes):
            obs = self.eval_env.reset()
            done = False
            episode_reward = 0
            episode_errors = []

            while not done:
                action, _ = self.model.predict(obs, deterministic=deterministic)
                obs, reward, done, info = self.eval_env.step(action)
                episode_reward += reward[0]

                if "reward_components" in info[0]:
                    episode_errors.append(info[0]["reward_components"].get("hedge_error", 0))

            all_rewards.append(episode_reward)
            if "total_pnl" in info[0]:
                all_pnls.append(info[0].get("total_pnl", 0))
                all_costs.append(info[0].get("total_transaction_cost", 0))
                all_rehedges.append(info[0].get("rehedge_count", 0))
            all_errors.append(np.mean(episode_errors) if episode_errors else 0)

        results = {
            "mean_reward": np.mean(all_rewards),
            "std_reward": np.std(all_rewards),
            "mean_pnl": np.mean(all_pnls) if all_pnls else 0,
            "std_pnl": np.std(all_pnls) if all_pnls else 0,
            "mean_cost": np.mean(all_costs) if all_costs else 0,
            "mean_hedge_error": np.mean(all_errors),
            "mean_rehedges": np.mean(all_rehedges) if all_rehedges else 0,
            "n_episodes": n_episodes,
        }

        logger.info(f"Evaluation results: {results}")

        return results

    def load_model(self, path: str) -> PPO:
        """
        Load a trained model.

        Args:
            path: Path to model file

        Returns:
            Loaded model
        """
        self.model = PPO.load(path, env=self.env)
        logger.info(f"Loaded model from {path}")

        # Load normalization stats if available
        norm_path = Path(path).parent / "vec_normalize.pkl"
        if norm_path.exists() and isinstance(self.env, VecNormalize):
            self.env = VecNormalize.load(str(norm_path), self.env.venv)
            logger.info(f"Loaded normalization stats from {norm_path}")

        return self.model

    def close(self) -> None:
        """Clean up resources."""
        if self.env is not None:
            self.env.close()
        if self.eval_env is not None:
            self.eval_env.close()


def train_hedging_agent(
    config: Optional[Config] = None,
    total_timesteps: int = 200_000,
    n_envs: int = 4,
    experiment_name: Optional[str] = None,
) -> PPOTrainer:
    """
    Convenience function to train a hedging agent.

    Args:
        config: Configuration object
        total_timesteps: Total training timesteps
        n_envs: Number of parallel environments
        experiment_name: Name for experiment

    Returns:
        Trained PPOTrainer instance
    """
    trainer = PPOTrainer(
        config=config,
        experiment_name=experiment_name,
    )

    trainer.setup_environments(n_envs=n_envs)
    trainer.create_model()
    trainer.train(total_timesteps=total_timesteps)

    return trainer


if __name__ == "__main__":
    # Example usage
    config = Config()
    config.ppo.total_timesteps = 100_000  # Quick test

    trainer = train_hedging_agent(
        config=config,
        n_envs=4,
        experiment_name="test_run",
    )

    # Evaluate
    results = trainer.evaluate(n_episodes=50)
    print(f"\nFinal Results:")
    for key, value in results.items():
        print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")

    trainer.close()
