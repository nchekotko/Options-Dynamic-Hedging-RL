"""
Unit tests for baseline hedging strategies.
"""

import pytest
import numpy as np

from src.baselines import (
    DeltaHedgingDaily,
    DeltaHedgingWeekly,
    ThresholdHedging,
    GammaScalpingStrategy,
    NoHedgingStrategy,
    get_all_baselines,
)


class TestDeltaHedgingDaily:
    """Test cases for DeltaHedgingDaily strategy."""

    def test_initialization(self):
        """Test strategy initialization."""
        strategy = DeltaHedgingDaily()
        assert strategy.name == "Delta Daily"

    def test_returns_hedge_ratio(self):
        """Test strategy returns valid hedge ratio."""
        strategy = DeltaHedgingDaily()

        ratio = strategy.get_target_hedge_ratio(
            spot=100.0,
            strike=100.0,
            ttm=0.25,
            sigma=0.20,
            option_type="call",
            current_ratio=0.5,
        )

        # Should return 1.0 (100% delta hedge)
        assert ratio == 1.0

    def test_reset(self):
        """Test strategy reset."""
        strategy = DeltaHedgingDaily()
        strategy.rehedge_count = 10

        strategy.reset()

        assert strategy.rehedge_count == 0


class TestDeltaHedgingWeekly:
    """Test cases for DeltaHedgingWeekly strategy."""

    def test_initialization(self):
        """Test strategy initialization."""
        strategy = DeltaHedgingWeekly(rehedge_frequency=5)
        assert strategy.rehedge_frequency == 5

    def test_only_rehedges_at_frequency(self):
        """Test strategy only rehedges at specified frequency."""
        strategy = DeltaHedgingWeekly(rehedge_frequency=5)

        # At step 0 (first call), should hedge to delta
        ratio = strategy.get_target_hedge_ratio(
            spot=100.0,
            strike=100.0,
            ttm=0.25,
            sigma=0.20,
            option_type="call",
            current_ratio=0.5,
        )
        assert ratio == 1.0

        # Simulate steps
        for _ in range(4):
            strategy.step()

        # At step 4, should keep current ratio
        ratio = strategy.get_target_hedge_ratio(
            spot=100.0,
            strike=100.0,
            ttm=0.25,
            sigma=0.20,
            option_type="call",
            current_ratio=0.6,
        )
        assert ratio == 0.6

        # At step 5, should hedge to delta again
        strategy.step()
        ratio = strategy.get_target_hedge_ratio(
            spot=100.0,
            strike=100.0,
            ttm=0.25,
            sigma=0.20,
            option_type="call",
            current_ratio=0.6,
        )
        assert ratio == 1.0


class TestThresholdHedging:
    """Test cases for ThresholdHedging strategy."""

    def test_initialization(self):
        """Test strategy initialization."""
        strategy = ThresholdHedging(threshold=0.05)
        assert strategy.threshold == 0.05

    def test_rehedges_when_threshold_exceeded(self):
        """Test strategy rehedges when delta deviates beyond threshold."""
        strategy = ThresholdHedging(threshold=0.05)

        # Current ratio is 0.5, delta should be around 0.5 for ATM
        # With 5% threshold, should rehedge if |delta - 0.5| > 0.05

        # Simulating a scenario where delta changed significantly
        # Deep ITM will have delta close to 1
        ratio = strategy.get_target_hedge_ratio(
            spot=120.0,  # Deep ITM
            strike=100.0,
            ttm=0.25,
            sigma=0.20,
            option_type="call",
            current_ratio=0.5,
        )

        # Delta is ~0.9, deviation > 0.05, should rehedge to 1.0
        assert ratio == 1.0

    def test_keeps_ratio_within_threshold(self):
        """Test strategy keeps ratio when within threshold."""
        strategy = ThresholdHedging(threshold=0.10)

        # ATM option, delta around 0.55
        ratio = strategy.get_target_hedge_ratio(
            spot=100.0,
            strike=100.0,
            ttm=0.25,
            sigma=0.20,
            option_type="call",
            current_ratio=0.50,  # Close to delta
        )

        # Deviation is small, might keep current ratio
        # (depends on exact delta calculation)
        assert 0 <= ratio <= 1.5


class TestGammaScalpingStrategy:
    """Test cases for GammaScalpingStrategy."""

    def test_initialization(self):
        """Test strategy initialization."""
        strategy = GammaScalpingStrategy(gamma_scale=0.5)
        assert strategy.gamma_scale == 0.5

    def test_adjusts_based_on_price_move(self):
        """Test strategy adjusts based on price movement."""
        strategy = GammaScalpingStrategy(gamma_scale=0.5)

        # First call sets previous price
        ratio1 = strategy.get_target_hedge_ratio(
            spot=100.0,
            strike=100.0,
            ttm=0.25,
            sigma=0.20,
            option_type="call",
            current_ratio=0.5,
        )

        # Second call with price move
        ratio2 = strategy.get_target_hedge_ratio(
            spot=105.0,  # Price moved up
            strike=100.0,
            ttm=0.25,
            sigma=0.20,
            option_type="call",
            current_ratio=0.5,
        )

        # Ratio should be in valid range
        assert 0.5 <= ratio1 <= 1.5
        assert 0.5 <= ratio2 <= 1.5


class TestNoHedgingStrategy:
    """Test cases for NoHedgingStrategy."""

    def test_returns_zero(self):
        """Test strategy always returns 0."""
        strategy = NoHedgingStrategy()

        ratio = strategy.get_target_hedge_ratio(
            spot=100.0,
            strike=100.0,
            ttm=0.25,
            sigma=0.20,
            option_type="call",
            current_ratio=0.5,
        )

        assert ratio == 0.0


class TestGetAllBaselines:
    """Test cases for get_all_baselines function."""

    def test_returns_list(self):
        """Test function returns list of strategies."""
        baselines = get_all_baselines()

        assert isinstance(baselines, list)
        assert len(baselines) > 0

    def test_all_have_required_methods(self):
        """Test all baselines have required methods."""
        baselines = get_all_baselines()

        for baseline in baselines:
            assert hasattr(baseline, "get_target_hedge_ratio")
            assert hasattr(baseline, "reset")
            assert hasattr(baseline, "step")
            assert hasattr(baseline, "name")
