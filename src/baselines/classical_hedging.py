"""
Classical hedging strategies for comparison with RL agent.

Implements:
- Delta hedging (daily, weekly, threshold-based)
- Delta-gamma hedging
- Minimum variance hedging
"""

import numpy as np
from typing import Dict, List, Optional, Literal
from abc import ABC, abstractmethod

from ..pricing import BlackScholesEngine


class BaselineStrategy(ABC):
    """Abstract base class for hedging strategies."""

    def __init__(self, name: str):
        """
        Initialize strategy.

        Args:
            name: Strategy name for identification
        """
        self.name = name
        self.rehedge_count = 0
        self.total_cost = 0.0
        self._step = 0

    @abstractmethod
    def get_target_hedge_ratio(
        self,
        spot: float,
        strike: float,
        ttm: float,
        sigma: float,
        option_type: str,
        current_ratio: float,
    ) -> float:
        """
        Calculate target hedge ratio.

        Args:
            spot: Current spot price
            strike: Option strike
            ttm: Time to expiry (years)
            sigma: Implied volatility
            option_type: "call" or "put"
            current_ratio: Current hedge ratio

        Returns:
            Target hedge ratio
        """
        pass

    def reset(self) -> None:
        """Reset strategy state."""
        self.rehedge_count = 0
        self.total_cost = 0.0
        self._step = 0

    def step(self) -> None:
        """Advance strategy by one time step."""
        self._step += 1


class DeltaHedgingDaily(BaselineStrategy):
    """
    Daily delta hedging strategy.

    Rehedges to delta every day.
    """

    def __init__(self):
        super().__init__("Delta Daily")
        self.pricing_engine = BlackScholesEngine()

    def get_target_hedge_ratio(
        self,
        spot: float,
        strike: float,
        ttm: float,
        sigma: float,
        option_type: str,
        current_ratio: float,
    ) -> float:
        """Always hedge to delta."""
        return 1.0  # Target 100% of delta


class DeltaHedgingWeekly(BaselineStrategy):
    """
    Weekly delta hedging strategy.

    Rehedges to delta once per week (every 5 trading days).
    """

    def __init__(self, rehedge_frequency: int = 5):
        super().__init__(f"Delta Weekly ({rehedge_frequency}d)")
        self.rehedge_frequency = rehedge_frequency
        self.pricing_engine = BlackScholesEngine()

    def get_target_hedge_ratio(
        self,
        spot: float,
        strike: float,
        ttm: float,
        sigma: float,
        option_type: str,
        current_ratio: float,
    ) -> float:
        """Hedge to delta every N days."""
        if self._step % self.rehedge_frequency == 0:
            return 1.0
        return current_ratio  # Keep current ratio


class ThresholdHedging(BaselineStrategy):
    """
    Threshold-based delta hedging.

    Only rehedges when delta deviation exceeds threshold.
    """

    def __init__(self, threshold: float = 0.05):
        """
        Initialize threshold hedging.

        Args:
            threshold: Rehedge when |delta - hedge_ratio| > threshold
        """
        super().__init__(f"Threshold ({threshold*100:.0f}%)")
        self.threshold = threshold
        self.pricing_engine = BlackScholesEngine()

    def get_target_hedge_ratio(
        self,
        spot: float,
        strike: float,
        ttm: float,
        sigma: float,
        option_type: str,
        current_ratio: float,
    ) -> float:
        """Hedge when delta deviates too much."""
        # Calculate current delta
        delta = self.pricing_engine.delta(
            S=spot,
            K=strike,
            T=max(ttm, 1e-6),
            sigma=sigma,
            option_type=option_type,
        )

        # Check if rehedge needed
        if abs(delta - current_ratio) > self.threshold:
            return 1.0  # Rehedge to delta

        return current_ratio  # Keep current ratio


class GammaScalpingStrategy(BaselineStrategy):
    """
    Gamma scalping / dynamic delta hedging.

    Adjusts hedge ratio based on gamma exposure and recent price movement.
    """

    def __init__(self, gamma_scale: float = 0.5):
        """
        Initialize gamma scalping strategy.

        Args:
            gamma_scale: Scale factor for gamma adjustment
        """
        super().__init__(f"Gamma Scalping ({gamma_scale})")
        self.gamma_scale = gamma_scale
        self.pricing_engine = BlackScholesEngine()
        self._prev_spot: Optional[float] = None

    def get_target_hedge_ratio(
        self,
        spot: float,
        strike: float,
        ttm: float,
        sigma: float,
        option_type: str,
        current_ratio: float,
    ) -> float:
        """Adjust based on gamma and price movement."""
        delta = self.pricing_engine.delta(
            S=spot,
            K=strike,
            T=max(ttm, 1e-6),
            sigma=sigma,
            option_type=option_type,
        )

        gamma = self.pricing_engine.gamma(
            S=spot,
            K=strike,
            T=max(ttm, 1e-6),
            sigma=sigma,
        )

        # If we have previous spot, adjust for gamma
        if self._prev_spot is not None:
            price_move = (spot - self._prev_spot) / self._prev_spot
            gamma_adjustment = gamma * spot * price_move * self.gamma_scale

            # Target slightly under-hedged when expecting mean reversion
            target_ratio = 1.0 - gamma_adjustment
        else:
            target_ratio = 1.0

        self._prev_spot = spot

        return np.clip(target_ratio, 0.5, 1.5)

    def reset(self) -> None:
        super().reset()
        self._prev_spot = None


class MinVarianceHedging(BaselineStrategy):
    """
    Minimum variance hedging strategy.

    Adjusts hedge ratio to minimize portfolio variance based on
    historical correlation between option and stock returns.
    """

    def __init__(self, lookback: int = 20, smoothing: float = 0.1):
        """
        Initialize minimum variance hedging.

        Args:
            lookback: Number of periods for variance estimation
            smoothing: Exponential smoothing factor
        """
        super().__init__(f"Min Variance ({lookback}d)")
        self.lookback = lookback
        self.smoothing = smoothing
        self.pricing_engine = BlackScholesEngine()

        self._price_history: List[float] = []
        self._delta_history: List[float] = []
        self._optimal_ratio: float = 1.0

    def get_target_hedge_ratio(
        self,
        spot: float,
        strike: float,
        ttm: float,
        sigma: float,
        option_type: str,
        current_ratio: float,
    ) -> float:
        """Calculate minimum variance hedge ratio."""
        delta = self.pricing_engine.delta(
            S=spot,
            K=strike,
            T=max(ttm, 1e-6),
            sigma=sigma,
            option_type=option_type,
        )

        self._price_history.append(spot)
        self._delta_history.append(delta)

        # Need enough history
        if len(self._price_history) < self.lookback:
            return 1.0

        # Calculate optimal ratio based on historical data
        # Using delta changes and price changes
        prices = np.array(self._price_history[-self.lookback:])
        deltas = np.array(self._delta_history[-self.lookback:])

        price_returns = np.diff(prices) / prices[:-1]
        delta_changes = np.diff(deltas)

        # Minimum variance ratio
        if len(price_returns) > 1 and np.var(price_returns) > 1e-10:
            covariance = np.cov(delta_changes, price_returns)[0, 1]
            variance = np.var(price_returns)
            adjustment = covariance / variance if variance > 1e-10 else 0.0

            # Smooth the ratio
            self._optimal_ratio = (
                (1 - self.smoothing) * self._optimal_ratio +
                self.smoothing * (1.0 + adjustment)
            )

        return np.clip(self._optimal_ratio, 0.8, 1.2)

    def reset(self) -> None:
        super().reset()
        self._price_history = []
        self._delta_history = []
        self._optimal_ratio = 1.0


class NoHedgingStrategy(BaselineStrategy):
    """No hedging (naked position) for comparison."""

    def __init__(self):
        super().__init__("No Hedging")

    def get_target_hedge_ratio(
        self,
        spot: float,
        strike: float,
        ttm: float,
        sigma: float,
        option_type: str,
        current_ratio: float,
    ) -> float:
        """No hedge."""
        return 0.0


class StaticHedgingStrategy(BaselineStrategy):
    """
    Static hedge - set initial delta hedge and don't adjust.
    """

    def __init__(self):
        super().__init__("Static Hedge")
        self.pricing_engine = BlackScholesEngine()
        self._initial_set = False

    def get_target_hedge_ratio(
        self,
        spot: float,
        strike: float,
        ttm: float,
        sigma: float,
        option_type: str,
        current_ratio: float,
    ) -> float:
        """Set initial hedge and maintain."""
        if not self._initial_set:
            self._initial_set = True
            return 1.0  # Start with delta hedge

        return current_ratio  # Never change

    def reset(self) -> None:
        super().reset()
        self._initial_set = False


def get_all_baselines() -> List[BaselineStrategy]:
    """
    Get list of all baseline strategies.

    Returns:
        List of baseline strategy instances
    """
    return [
        DeltaHedgingDaily(),
        DeltaHedgingWeekly(rehedge_frequency=5),
        ThresholdHedging(threshold=0.05),
        ThresholdHedging(threshold=0.10),
        GammaScalpingStrategy(gamma_scale=0.5),
        MinVarianceHedging(lookback=20),
        NoHedgingStrategy(),
        StaticHedgingStrategy(),
    ]


def evaluate_baseline(
    strategy: BaselineStrategy,
    env,
    n_episodes: int = 100,
    seed: int = 42,
) -> Dict:
    """
    Evaluate a baseline strategy.

    Args:
        strategy: Strategy to evaluate
        env: DynamicHedgingEnv instance
        n_episodes: Number of evaluation episodes
        seed: Random seed

    Returns:
        Dictionary with evaluation metrics
    """
    rng = np.random.default_rng(seed)

    all_pnls = []
    all_costs = []
    all_errors = []
    all_rehedges = []

    for ep in range(n_episodes):
        strategy.reset()
        obs, info = env.reset(seed=int(rng.integers(0, 2**31)))

        done = False
        episode_errors = []

        while not done:
            # Get strategy action
            target_ratio = strategy.get_target_hedge_ratio(
                spot=info.get("spot_price", env.market.current_price),
                strike=env._strike,
                ttm=env._ttm,
                sigma=env._implied_vol,
                option_type=env._option_type,
                current_ratio=env._hedge_ratio,
            )

            # Convert to action
            if env.action_type == "adjustment":
                action = np.array([target_ratio - env._hedge_ratio], dtype=np.float32)
            else:
                action = np.array([target_ratio], dtype=np.float32)

            obs, reward, terminated, truncated, info = env.step(action)
            strategy.step()

            episode_errors.append(info.get("reward_components", {}).get("hedge_error", 0))
            done = terminated or truncated

        # Collect statistics
        stats = env.get_episode_statistics()
        all_pnls.append(stats["total_pnl"])
        all_costs.append(stats["total_transaction_cost"])
        all_errors.append(np.mean(episode_errors) if episode_errors else 0)
        all_rehedges.append(stats["rehedge_count"])

    return {
        "strategy": strategy.name,
        "mean_pnl": np.mean(all_pnls),
        "std_pnl": np.std(all_pnls),
        "mean_cost": np.mean(all_costs),
        "mean_hedge_error": np.mean(all_errors),
        "mean_rehedges": np.mean(all_rehedges),
        "sharpe": np.mean(all_pnls) / (np.std(all_pnls) + 1e-6),
        "n_episodes": n_episodes,
    }
