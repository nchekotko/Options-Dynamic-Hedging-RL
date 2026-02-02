"""
RL Agents module for dynamic hedging.

Provides:
- PPO trainer with custom callbacks
- Evaluation utilities
"""

from .ppo_trainer import (
    PPOTrainer,
    HedgingMetricsCallback,
    train_hedging_agent,
)
from .evaluation import (
    HedgingEvaluator,
    EvaluationScenario,
    EVALUATION_SCENARIOS,
    run_full_evaluation,
)

__all__ = [
    "PPOTrainer",
    "HedgingMetricsCallback",
    "train_hedging_agent",
    "HedgingEvaluator",
    "EvaluationScenario",
    "EVALUATION_SCENARIOS",
    "run_full_evaluation",
]
