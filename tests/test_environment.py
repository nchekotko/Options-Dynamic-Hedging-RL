"""
Unit tests for Dynamic Hedging Environment.
"""

import pytest
import numpy as np
import gymnasium as gym

from src.config import Config
from src.env import DynamicHedgingEnv


class TestDynamicHedgingEnv:
    """Test cases for DynamicHedgingEnv."""

    def test_initialization(self, hedging_env):
        """Test environment initialization."""
        assert hedging_env is not None
        assert hedging_env.observation_space is not None
        assert hedging_env.action_space is not None

    def test_observation_space_shape(self, hedging_env):
        """Test observation space has correct shape."""
        obs, _ = hedging_env.reset()

        assert obs.shape == hedging_env.observation_space.shape
        assert obs.shape == (32,)  # 32-dimensional state

    def test_action_space_bounds(self, hedging_env):
        """Test action space bounds."""
        assert hedging_env.action_space.shape == (1,)

        # For adjustment action type
        assert hedging_env.action_space.low[0] == -0.5
        assert hedging_env.action_space.high[0] == 0.5

    def test_reset_returns_observation(self, hedging_env):
        """Test reset returns valid observation."""
        obs, info = hedging_env.reset()

        assert isinstance(obs, np.ndarray)
        assert isinstance(info, dict)
        assert "step" in info
        assert info["step"] == 0

    def test_step_returns_correct_types(self, hedging_env):
        """Test step returns correct types."""
        obs, info = hedging_env.reset()
        action = hedging_env.action_space.sample()

        obs, reward, terminated, truncated, info = hedging_env.step(action)

        assert isinstance(obs, np.ndarray)
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_episode_terminates(self, hedging_env):
        """Test episode eventually terminates."""
        obs, _ = hedging_env.reset()

        done = False
        steps = 0
        max_steps = 1000  # Safety limit

        while not done and steps < max_steps:
            action = hedging_env.action_space.sample()
            obs, reward, terminated, truncated, info = hedging_env.step(action)
            done = terminated or truncated
            steps += 1

        assert done, "Episode should terminate"
        assert steps <= hedging_env.episode_length + 1

    def test_reward_is_finite(self, hedging_env):
        """Test rewards are finite."""
        obs, _ = hedging_env.reset()

        for _ in range(10):
            action = hedging_env.action_space.sample()
            obs, reward, terminated, truncated, info = hedging_env.step(action)

            assert np.isfinite(reward), f"Reward should be finite, got {reward}"

            if terminated or truncated:
                break

    def test_observation_is_finite(self, hedging_env):
        """Test observations are finite."""
        obs, _ = hedging_env.reset()
        assert np.all(np.isfinite(obs)), "Initial observation should be finite"

        for _ in range(10):
            action = hedging_env.action_space.sample()
            obs, _, terminated, truncated, _ = hedging_env.step(action)

            assert np.all(np.isfinite(obs)), "Observation should be finite"

            if terminated or truncated:
                break

    def test_info_contains_expected_keys(self, hedging_env):
        """Test info dict contains expected keys."""
        obs, _ = hedging_env.reset()
        action = hedging_env.action_space.sample()
        _, _, _, _, info = hedging_env.step(action)

        expected_keys = [
            "step",
            "spot_price",
            "ttm",
            "delta",
            "hedge_ratio",
            "stock_position",
            "realized_pnl",
        ]

        for key in expected_keys:
            assert key in info, f"Info should contain '{key}'"

    def test_reset_with_options(self, hedging_env):
        """Test reset with custom options."""
        options = {
            "strike": 105.0,
            "ttm_days": 20,
            "implied_vol": 0.30,
        }

        obs, info = hedging_env.reset(options=options)

        assert hedging_env._strike == 105.0
        assert hedging_env._ttm == pytest.approx(20 / 365, rel=0.01)
        assert hedging_env._implied_vol == 0.30

    def test_hedge_ratio_updates(self, hedging_env):
        """Test hedge ratio changes with action."""
        obs, _ = hedging_env.reset()
        initial_ratio = hedging_env._hedge_ratio

        # Take a non-zero action
        action = np.array([0.3], dtype=np.float32)
        hedging_env.step(action)

        # Hedge ratio should have changed
        assert hedging_env._hedge_ratio != initial_ratio

    def test_stock_position_changes(self, hedging_env):
        """Test stock position changes with trading."""
        obs, _ = hedging_env.reset()
        initial_position = hedging_env._stock_position

        # Take action to change hedge
        action = np.array([0.5], dtype=np.float32)
        hedging_env.step(action)

        # Position should have changed
        assert hedging_env._stock_position != initial_position

    def test_time_decays(self, hedging_env):
        """Test time to expiry decays."""
        obs, _ = hedging_env.reset()
        initial_ttm = hedging_env._ttm

        action = hedging_env.action_space.sample()
        hedging_env.step(action)

        # TTM should have decreased
        assert hedging_env._ttm < initial_ttm

    def test_statistics_available(self, hedging_env):
        """Test episode statistics are available."""
        obs, _ = hedging_env.reset()

        # Run a few steps
        for _ in range(5):
            action = hedging_env.action_space.sample()
            hedging_env.step(action)

        stats = hedging_env.get_episode_statistics()

        assert isinstance(stats, dict)
        assert "total_steps" in stats
        assert "total_pnl" in stats
        assert "rehedge_count" in stats

    def test_gymnasium_compatibility(self, config):
        """Test environment is Gymnasium compatible."""
        env = DynamicHedgingEnv(config=config)

        # Check required attributes
        assert hasattr(env, "observation_space")
        assert hasattr(env, "action_space")
        assert hasattr(env, "reset")
        assert hasattr(env, "step")
        assert hasattr(env, "render")
        assert hasattr(env, "close")

    def test_seed_reproducibility(self, config):
        """Test seeding produces reproducible results."""
        env1 = DynamicHedgingEnv(config=config)
        env2 = DynamicHedgingEnv(config=config)

        obs1, _ = env1.reset(seed=42)
        obs2, _ = env2.reset(seed=42)

        np.testing.assert_array_equal(obs1, obs2)

        # Take same action
        action = np.array([0.1], dtype=np.float32)

        obs1, reward1, _, _, _ = env1.step(action)
        obs2, reward2, _, _, _ = env2.step(action)

        np.testing.assert_array_almost_equal(obs1, obs2)
        assert reward1 == pytest.approx(reward2)

    def test_action_clipping(self, hedging_env):
        """Test actions are clipped to valid range."""
        obs, _ = hedging_env.reset()

        # Action outside bounds
        action = np.array([10.0], dtype=np.float32)  # Way out of bounds
        obs, reward, terminated, truncated, info = hedging_env.step(action)

        # Should not crash and hedge ratio should be in valid range
        assert hedging_env._hedge_ratio <= hedging_env.env_config.hedge_ratio_max
        assert hedging_env._hedge_ratio >= hedging_env.env_config.hedge_ratio_min


class TestDynamicHedgingEnvScenarios:
    """Test environment behavior in different scenarios."""

    def test_high_volatility_scenario(self, config):
        """Test environment handles high volatility."""
        config.market.base_implied_vol = 0.60
        env = DynamicHedgingEnv(config=config)

        obs, _ = env.reset()

        # Should run without errors
        for _ in range(10):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)

            assert np.all(np.isfinite(obs))
            assert np.isfinite(reward)

            if terminated or truncated:
                break

    def test_short_ttm_scenario(self, config):
        """Test environment handles short time to expiry."""
        config.option.time_to_expiry_days = 5
        env = DynamicHedgingEnv(config=config)

        obs, _ = env.reset()

        # Run to expiry
        done = False
        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        # Should terminate successfully
        assert done

    def test_deep_itm_option(self, config):
        """Test environment with deep ITM option."""
        config.option.strike_price = 80.0  # Deep ITM for 100 spot
        env = DynamicHedgingEnv(config=config)

        obs, info = env.reset()

        # Delta should be close to 1 for deep ITM call
        action = np.array([0.0], dtype=np.float32)
        _, _, _, _, info = env.step(action)

        assert info["delta"] > 0.8

    def test_deep_otm_option(self, config):
        """Test environment with deep OTM option."""
        config.option.strike_price = 120.0  # Deep OTM for 100 spot
        env = DynamicHedgingEnv(config=config)

        obs, info = env.reset()

        # Delta should be close to 0 for deep OTM call
        action = np.array([0.0], dtype=np.float32)
        _, _, _, _, info = env.step(action)

        assert info["delta"] < 0.3
