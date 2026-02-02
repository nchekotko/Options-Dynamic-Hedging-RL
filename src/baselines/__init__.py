"""
Baseline strategies module for comparison with RL agents.

Provides classical hedging strategies:
- Delta hedging (daily, weekly, threshold)
- Gamma scalping
- Minimum variance hedging
"""

from .classical_hedging import (
    BaselineStrategy,
    DeltaHedgingDaily,
    DeltaHedgingWeekly,
    ThresholdHedging,
    GammaScalpingStrategy,
    MinVarianceHedging,
    NoHedgingStrategy,
    StaticHedgingStrategy,
    get_all_baselines,
    evaluate_baseline,
)

__all__ = [
    "BaselineStrategy",
    "DeltaHedgingDaily",
    "DeltaHedgingWeekly",
    "ThresholdHedging",
    "GammaScalpingStrategy",
    "MinVarianceHedging",
    "NoHedgingStrategy",
    "StaticHedgingStrategy",
    "get_all_baselines",
    "evaluate_baseline",
]
