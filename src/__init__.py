"""
Options Dynamic Hedging RL System.

A reinforcement learning system for optimal dynamic hedging of options portfolios.

Main Components:
- pricing: Black-Scholes engine and market simulator
- env: Gymnasium-compatible hedging environment
- agents: PPO trainer and evaluation utilities
- baselines: Classical hedging strategies
- analysis: Comparison and sensitivity analysis
- utils: Metrics and visualization tools

Example Usage:
    from src import Config, DynamicHedgingEnv, train_hedging_agent

    # Train agent
    config = Config()
    trainer = train_hedging_agent(config=config)

    # Evaluate
    results = trainer.evaluate(n_episodes=100)
"""

from .config import Config, default_config
from .env import DynamicHedgingEnv, register_env
from .pricing import (
    BlackScholesEngine,
    OptionGreeks,
    MarketSimulator,
    VolatilityRegime,
)
from .agents import (
    PPOTrainer,
    train_hedging_agent,
    HedgingEvaluator,
    run_full_evaluation,
)

__version__ = "1.0.0"

__all__ = [
    # Config
    "Config",
    "default_config",
    # Environment
    "DynamicHedgingEnv",
    "register_env",
    # Pricing
    "BlackScholesEngine",
    "OptionGreeks",
    "MarketSimulator",
    "VolatilityRegime",
    # Agents
    "PPOTrainer",
    "train_hedging_agent",
    "HedgingEvaluator",
    "run_full_evaluation",
]
