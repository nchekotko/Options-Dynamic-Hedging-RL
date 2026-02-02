"""
Market Simulator for underlying price dynamics.

Simulates stock price evolution using GBM with optional:
- Volatility regime switching
- Jump diffusion
- Stochastic volatility
"""

import numpy as np
from typing import Dict, List, Optional, Literal, Tuple
from dataclasses import dataclass, field
from enum import Enum


class VolatilityRegime(Enum):
    """Volatility regime states."""
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    CRISIS = "crisis"


@dataclass
class MarketState:
    """Container for market state."""

    spot_price: float
    volatility: float
    volatility_regime: VolatilityRegime
    time: float
    log_return: float = 0.0
    realized_vol_20d: float = 0.0


class MarketSimulator:
    """
    Market simulator for underlying price dynamics.

    Supports multiple price processes:
    - Geometric Brownian Motion (GBM)
    - GBM with regime switching
    - Jump diffusion (Merton model)
    """

    def __init__(
        self,
        initial_price: float = 100.0,
        mu: float = 0.05,
        sigma: float = 0.20,
        dt: float = 1/252,
        seed: Optional[int] = None,
        # Regime switching parameters
        use_regime_switching: bool = True,
        sigma_low: float = 0.10,
        sigma_normal: float = 0.20,
        sigma_high: float = 0.40,
        sigma_crisis: float = 0.60,
        regime_transition_prob: float = 0.02,
        # Jump parameters
        use_jumps: bool = False,
        jump_intensity: float = 0.05,
        jump_mean: float = 0.0,
        jump_std: float = 0.05,
    ):
        """
        Initialize the market simulator.

        Args:
            initial_price: Starting price
            mu: Drift (annual)
            sigma: Base volatility (annual)
            dt: Time step (fraction of year)
            seed: Random seed
            use_regime_switching: Enable volatility regimes
            sigma_*: Volatility for each regime
            regime_transition_prob: Transition probability per step
            use_jumps: Enable jump diffusion
            jump_intensity: Poisson intensity (per dt)
            jump_mean: Mean jump size
            jump_std: Std of jump size
        """
        self.rng = np.random.default_rng(seed)

        # Price parameters
        self.initial_price = initial_price
        self.mu = mu
        self.sigma = sigma
        self.dt = dt

        # Regime switching
        self.use_regime_switching = use_regime_switching
        self.sigma_regimes = {
            VolatilityRegime.LOW: sigma_low,
            VolatilityRegime.NORMAL: sigma_normal,
            VolatilityRegime.HIGH: sigma_high,
            VolatilityRegime.CRISIS: sigma_crisis,
        }
        self.regime_transition_prob = regime_transition_prob

        # Jump diffusion
        self.use_jumps = use_jumps
        self.jump_intensity = jump_intensity
        self.jump_mean = jump_mean
        self.jump_std = jump_std

        # State
        self._price = initial_price
        self._regime = VolatilityRegime.NORMAL
        self._time = 0.0
        self._price_history: List[float] = [initial_price]
        self._return_history: List[float] = []

    @property
    def current_price(self) -> float:
        """Get current spot price."""
        return self._price

    @property
    def current_volatility(self) -> float:
        """Get current volatility."""
        if self.use_regime_switching:
            return self.sigma_regimes[self._regime]
        return self.sigma

    @property
    def current_regime(self) -> VolatilityRegime:
        """Get current volatility regime."""
        return self._regime

    def _update_regime(self) -> None:
        """Update volatility regime with Markov transitions."""
        if not self.use_regime_switching:
            return

        if self.rng.random() < self.regime_transition_prob:
            # Transition probabilities depend on current regime
            if self._regime == VolatilityRegime.LOW:
                # Low -> Normal (high prob), High (low prob)
                probs = [0.0, 0.8, 0.15, 0.05]
            elif self._regime == VolatilityRegime.NORMAL:
                # Normal -> Low or High
                probs = [0.3, 0.0, 0.5, 0.2]
            elif self._regime == VolatilityRegime.HIGH:
                # High -> Normal (high), Crisis (low)
                probs = [0.1, 0.6, 0.0, 0.3]
            else:  # CRISIS
                # Crisis -> High (high prob), Normal (lower)
                probs = [0.0, 0.2, 0.7, 0.1]

            regimes = list(VolatilityRegime)
            self._regime = self.rng.choice(regimes, p=probs)

    def _simulate_gbm_step(self) -> float:
        """
        Simulate one GBM step.

        Returns:
            Log return for this step
        """
        sigma = self.current_volatility
        z = self.rng.standard_normal()

        # GBM: dS/S = mu*dt + sigma*dW
        # Log form: d(log S) = (mu - sigma^2/2)*dt + sigma*sqrt(dt)*z
        log_return = (self.mu - 0.5 * sigma**2) * self.dt + sigma * np.sqrt(self.dt) * z

        return log_return

    def _simulate_jump(self) -> float:
        """
        Simulate potential jump.

        Returns:
            Jump log return (0 if no jump)
        """
        if not self.use_jumps:
            return 0.0

        # Poisson jump arrival
        if self.rng.random() < self.jump_intensity:
            jump = self.rng.normal(self.jump_mean, self.jump_std)
            return jump

        return 0.0

    def step(self) -> MarketState:
        """
        Advance simulation by one time step.

        Returns:
            MarketState with current market conditions
        """
        # Update regime
        self._update_regime()

        # GBM component
        log_return = self._simulate_gbm_step()

        # Jump component
        jump = self._simulate_jump()
        log_return += jump

        # Update price
        self._price = self._price * np.exp(log_return)
        self._time += self.dt

        # Track history
        self._price_history.append(self._price)
        self._return_history.append(log_return)

        # Calculate realized volatility (20-day)
        if len(self._return_history) >= 20:
            recent_returns = self._return_history[-20:]
            realized_vol = np.std(recent_returns) * np.sqrt(252)
        else:
            realized_vol = self.current_volatility

        return MarketState(
            spot_price=self._price,
            volatility=self.current_volatility,
            volatility_regime=self._regime,
            time=self._time,
            log_return=log_return,
            realized_vol_20d=realized_vol,
        )

    def simulate_path(
        self,
        n_steps: int,
        return_states: bool = False,
    ) -> Tuple[np.ndarray, Optional[List[MarketState]]]:
        """
        Simulate a price path.

        Args:
            n_steps: Number of steps to simulate
            return_states: Whether to return full state objects

        Returns:
            Tuple of (price array, optional list of states)
        """
        prices = np.zeros(n_steps + 1)
        prices[0] = self._price

        states = [] if return_states else None

        for i in range(n_steps):
            state = self.step()
            prices[i + 1] = state.spot_price

            if return_states:
                states.append(state)

        return prices, states

    def inject_gap(self, magnitude: float) -> MarketState:
        """
        Inject a price gap (overnight move).

        Args:
            magnitude: Gap as fraction (e.g., -0.1 = 10% down)

        Returns:
            New market state after gap
        """
        log_return = np.log(1 + magnitude)
        self._price = self._price * np.exp(log_return)
        self._price_history.append(self._price)
        self._return_history.append(log_return)

        return MarketState(
            spot_price=self._price,
            volatility=self.current_volatility,
            volatility_regime=self._regime,
            time=self._time,
            log_return=log_return,
            realized_vol_20d=self._calculate_realized_vol(),
        )

    def set_regime(self, regime: VolatilityRegime) -> None:
        """
        Force a specific volatility regime.

        Args:
            regime: Target volatility regime
        """
        self._regime = regime

    def _calculate_realized_vol(self) -> float:
        """Calculate 20-day realized volatility."""
        if len(self._return_history) >= 20:
            recent_returns = self._return_history[-20:]
            return np.std(recent_returns) * np.sqrt(252)
        return self.current_volatility

    def get_price_history(self) -> np.ndarray:
        """Get historical prices."""
        return np.array(self._price_history)

    def get_return_history(self) -> np.ndarray:
        """Get historical returns."""
        return np.array(self._return_history)

    def reset(
        self,
        initial_price: Optional[float] = None,
        regime: Optional[VolatilityRegime] = None,
        seed: Optional[int] = None,
    ) -> MarketState:
        """
        Reset simulator to initial state.

        Args:
            initial_price: New initial price (uses default if None)
            regime: Starting regime (uses NORMAL if None)
            seed: New random seed (uses current if None)

        Returns:
            Initial market state
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self._price = initial_price if initial_price is not None else self.initial_price
        self._regime = regime if regime is not None else VolatilityRegime.NORMAL
        self._time = 0.0
        self._price_history = [self._price]
        self._return_history = []

        return MarketState(
            spot_price=self._price,
            volatility=self.current_volatility,
            volatility_regime=self._regime,
            time=self._time,
            log_return=0.0,
            realized_vol_20d=self.current_volatility,
        )
