"""
Unit tests for Black-Scholes pricing engine.
"""

import pytest
import numpy as np
from scipy.stats import norm

from src.pricing import BlackScholesEngine, OptionGreeks


class TestBlackScholesEngine:
    """Test cases for BlackScholesEngine."""

    def test_initialization(self, pricing_engine):
        """Test engine initialization."""
        assert pricing_engine.r == 0.05
        assert pricing_engine.q == 0.0

    def test_call_price_atm(self, pricing_engine):
        """Test ATM call pricing."""
        # ATM option with 1 year to expiry
        S, K, T, sigma = 100.0, 100.0, 1.0, 0.20

        price = pricing_engine.price(S, K, T, sigma, "call")

        # ATM call should be positive
        assert price > 0

        # ATM call price should be approximately S * N(d1) - K * e^(-rT) * N(d2)
        # For ATM, this should be around 10-12 for these parameters
        assert 8 < price < 15

    def test_put_price_atm(self, pricing_engine):
        """Test ATM put pricing."""
        S, K, T, sigma = 100.0, 100.0, 1.0, 0.20

        price = pricing_engine.price(S, K, T, sigma, "put")

        # ATM put should be positive
        assert price > 0

        # Put should be less than call for positive rates (put-call parity)
        call_price = pricing_engine.price(S, K, T, sigma, "call")
        # Put = Call - S + K * exp(-rT)
        expected_put = call_price - S + K * np.exp(-0.05)
        assert np.isclose(price, expected_put, rtol=1e-6)

    def test_put_call_parity(self, pricing_engine):
        """Test put-call parity holds."""
        S, K, T, sigma = 100.0, 105.0, 0.5, 0.25

        call = pricing_engine.price(S, K, T, sigma, "call")
        put = pricing_engine.price(S, K, T, sigma, "put")

        # C - P = S - K * exp(-rT)
        lhs = call - put
        rhs = S - K * np.exp(-pricing_engine.r * T)

        assert np.isclose(lhs, rhs, rtol=1e-6)

    def test_delta_call_bounds(self, pricing_engine):
        """Test call delta is in [0, 1]."""
        S, K, T, sigma = 100.0, 100.0, 0.25, 0.20

        delta = pricing_engine.delta(S, K, T, sigma, "call")

        assert 0 <= delta <= 1

    def test_delta_put_bounds(self, pricing_engine):
        """Test put delta is in [-1, 0]."""
        S, K, T, sigma = 100.0, 100.0, 0.25, 0.20

        delta = pricing_engine.delta(S, K, T, sigma, "put")

        assert -1 <= delta <= 0

    def test_delta_call_itm(self, pricing_engine):
        """Test deep ITM call has delta close to 1."""
        S, K, T, sigma = 150.0, 100.0, 0.25, 0.20

        delta = pricing_engine.delta(S, K, T, sigma, "call")

        assert delta > 0.95

    def test_delta_call_otm(self, pricing_engine):
        """Test deep OTM call has delta close to 0."""
        S, K, T, sigma = 50.0, 100.0, 0.25, 0.20

        delta = pricing_engine.delta(S, K, T, sigma, "call")

        assert delta < 0.05

    def test_gamma_positive(self, pricing_engine):
        """Test gamma is always positive."""
        S, K, T, sigma = 100.0, 100.0, 0.25, 0.20

        gamma = pricing_engine.gamma(S, K, T, sigma)

        assert gamma > 0

    def test_gamma_max_atm(self, pricing_engine):
        """Test gamma is maximum near ATM."""
        T, sigma = 0.25, 0.20

        # Test various strikes
        strikes = [80, 90, 100, 110, 120]
        gammas = [pricing_engine.gamma(100.0, K, T, sigma) for K in strikes]

        # ATM (K=100) should have highest gamma
        max_gamma_idx = np.argmax(gammas)
        assert strikes[max_gamma_idx] == 100

    def test_theta_negative_call(self, pricing_engine):
        """Test call theta is typically negative (time decay)."""
        S, K, T, sigma = 100.0, 100.0, 0.25, 0.20

        theta = pricing_engine.theta(S, K, T, sigma, "call")

        # Call theta should be negative (options lose value over time)
        assert theta < 0

    def test_vega_positive(self, pricing_engine):
        """Test vega is always positive."""
        S, K, T, sigma = 100.0, 100.0, 0.25, 0.20

        vega = pricing_engine.vega(S, K, T, sigma)

        assert vega > 0

    def test_greeks_calculation(self, pricing_engine):
        """Test all Greeks are calculated."""
        S, K, T, sigma = 100.0, 100.0, 0.25, 0.20

        greeks = pricing_engine.greeks(S, K, T, sigma, "call")

        assert isinstance(greeks, OptionGreeks)
        assert hasattr(greeks, "delta")
        assert hasattr(greeks, "gamma")
        assert hasattr(greeks, "theta")
        assert hasattr(greeks, "vega")
        assert hasattr(greeks, "rho")

    def test_vectorized_pricing(self, pricing_engine):
        """Test vectorized pricing works."""
        S = np.array([95, 100, 105])
        K = 100.0
        T = 0.25
        sigma = 0.20

        prices = pricing_engine.price(S, K, T, sigma, "call")

        assert len(prices) == 3
        # Higher spot should mean higher call price
        assert prices[2] > prices[1] > prices[0]

    def test_implied_volatility(self, pricing_engine):
        """Test implied volatility calculation."""
        S, K, T = 100.0, 100.0, 0.25
        true_sigma = 0.25

        # Get price with known volatility
        market_price = pricing_engine.price(S, K, T, true_sigma, "call")

        # Calculate implied vol
        implied_vol = pricing_engine.implied_volatility(
            market_price, S, K, T, "call"
        )

        assert np.isclose(implied_vol, true_sigma, rtol=0.01)

    def test_near_expiry_behavior(self, pricing_engine):
        """Test behavior near expiry."""
        S, K, sigma = 100.0, 100.0, 0.20

        # Very short time to expiry
        T = 1/365  # 1 day

        # Should still compute without errors
        price = pricing_engine.price(S, K, T, sigma, "call")
        delta = pricing_engine.delta(S, K, T, sigma, "call")
        gamma = pricing_engine.gamma(S, K, T, sigma)

        assert price >= 0
        assert 0 <= delta <= 1
        assert gamma >= 0

    def test_zero_time_to_expiry(self, pricing_engine):
        """Test at expiry (T=0)."""
        S_itm, S_otm, K, sigma = 110.0, 90.0, 100.0, 0.20
        T = 0.0

        # ITM call at expiry should be intrinsic value
        price_itm = pricing_engine.price(S_itm, K, T, sigma, "call")
        assert np.isclose(price_itm, max(S_itm - K, 0), atol=0.1)

        # OTM call at expiry should be 0
        price_otm = pricing_engine.price(S_otm, K, T, sigma, "call")
        assert price_otm < 0.1  # Essentially 0


class TestMarketSimulator:
    """Test cases for MarketSimulator."""

    def test_initialization(self, market_simulator):
        """Test simulator initialization."""
        assert market_simulator.current_price == 100.0
        assert market_simulator.sigma == 0.20

    def test_step_returns_state(self, market_simulator):
        """Test step returns MarketState."""
        from src.pricing import MarketState

        state = market_simulator.step()

        assert isinstance(state, MarketState)
        assert hasattr(state, "spot_price")
        assert hasattr(state, "volatility")
        assert hasattr(state, "volatility_regime")

    def test_price_positive(self, market_simulator):
        """Test price stays positive."""
        for _ in range(100):
            market_simulator.step()

        assert market_simulator.current_price > 0

    def test_reset(self, market_simulator):
        """Test reset functionality."""
        # Run some steps
        for _ in range(10):
            market_simulator.step()

        # Reset
        state = market_simulator.reset()

        assert market_simulator.current_price == 100.0
        assert state.spot_price == 100.0

    def test_simulate_path(self, market_simulator):
        """Test path simulation."""
        prices, states = market_simulator.simulate_path(50, return_states=True)

        assert len(prices) == 51  # Including initial price
        assert len(states) == 50
        assert prices[0] == 100.0

    def test_inject_gap(self, market_simulator):
        """Test gap injection."""
        initial_price = market_simulator.current_price

        # Inject 10% down gap
        state = market_simulator.inject_gap(-0.10)

        assert state.spot_price < initial_price
        assert np.isclose(state.spot_price, initial_price * 0.90, rtol=0.01)

    def test_regime_switching(self, market_simulator):
        """Test regime can change."""
        market_simulator.reset()

        # Run many steps to allow regime transitions
        regimes_seen = set()
        for _ in range(500):
            state = market_simulator.step()
            regimes_seen.add(state.volatility_regime)

        # Should see at least 2 different regimes
        assert len(regimes_seen) >= 2

    def test_reproducibility(self):
        """Test same seed gives same results."""
        sim1 = MarketSimulator(seed=123)
        sim2 = MarketSimulator(seed=123)

        prices1 = [sim1.step().spot_price for _ in range(10)]
        prices2 = [sim2.step().spot_price for _ in range(10)]

        assert prices1 == prices2
