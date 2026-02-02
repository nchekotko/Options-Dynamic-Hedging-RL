"""
Pytest configuration and fixtures for Options Dynamic Hedging tests.
"""

import pytest
import numpy as np

from src.config import Config
from src.pricing import BlackScholesEngine, MarketSimulator
from src.env import DynamicHedgingEnv


@pytest.fixture
def config():
    """Default configuration fixture."""
    return Config()


@pytest.fixture
def pricing_engine():
    """Black-Scholes pricing engine fixture."""
    return BlackScholesEngine(
        risk_free_rate=0.05,
        dividend_yield=0.0,
    )


@pytest.fixture
def market_simulator():
    """Market simulator fixture."""
    return MarketSimulator(
        initial_price=100.0,
        mu=0.05,
        sigma=0.20,
        dt=1/252,
        seed=42,
    )


@pytest.fixture
def hedging_env(config):
    """Hedging environment fixture."""
    return DynamicHedgingEnv(config=config)


@pytest.fixture
def random_seed():
    """Fixed random seed for reproducibility."""
    return 42
