"""
Sensitivity analysis for hedging strategies.

Analyzes performance sensitivity to:
- Option parameters (strike, TTM)
- Market conditions (volatility, transaction costs)
- Agent hyperparameters
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
from itertools import product

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from ..env import DynamicHedgingEnv
from ..pricing import BlackScholesEngine
from ..baselines import DeltaHedgingDaily
from ..config import Config


class SensitivityAnalyzer:
    """
    Sensitivity analyzer for hedging strategies.

    Tests performance across parameter variations to understand
    robustness and identify optimal operating conditions.
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        results_dir: Optional[str] = None,
    ):
        """
        Initialize the analyzer.

        Args:
            config: Base configuration
            results_dir: Directory for results
        """
        self.config = config or Config()
        self.results_dir = Path(results_dir or "./results/sensitivity")
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def analyze_strike_sensitivity(
        self,
        model_path: Optional[str] = None,
        strike_range: Tuple[float, float] = (90, 110),
        n_strikes: int = 5,
        n_episodes: int = 50,
        seed: int = 42,
    ) -> pd.DataFrame:
        """
        Analyze sensitivity to option strike price.

        Args:
            model_path: Path to RL model (uses baseline if None)
            strike_range: Range of strikes to test
            n_strikes: Number of strike levels
            n_episodes: Episodes per strike
            seed: Random seed

        Returns:
            DataFrame with results
        """
        strikes = np.linspace(strike_range[0], strike_range[1], n_strikes)
        results = []

        for strike in strikes:
            print(f"Testing strike: {strike:.1f}")

            metrics = self._evaluate_with_params(
                model_path=model_path,
                strike=strike,
                n_episodes=n_episodes,
                seed=seed,
            )

            results.append({
                "Strike": strike,
                "Moneyness": strike / self.config.market.initial_spot_price,
                **metrics,
            })

        return pd.DataFrame(results)

    def analyze_ttm_sensitivity(
        self,
        model_path: Optional[str] = None,
        ttm_range: Tuple[int, int] = (7, 60),
        n_ttms: int = 5,
        n_episodes: int = 50,
        seed: int = 42,
    ) -> pd.DataFrame:
        """
        Analyze sensitivity to time to maturity.

        Args:
            model_path: Path to RL model
            ttm_range: Range of TTMs in days
            n_ttms: Number of TTM levels
            n_episodes: Episodes per TTM
            seed: Random seed

        Returns:
            DataFrame with results
        """
        ttms = np.linspace(ttm_range[0], ttm_range[1], n_ttms, dtype=int)
        results = []

        for ttm in ttms:
            print(f"Testing TTM: {ttm} days")

            metrics = self._evaluate_with_params(
                model_path=model_path,
                ttm_days=int(ttm),
                n_episodes=n_episodes,
                seed=seed,
            )

            results.append({
                "TTM (days)": ttm,
                **metrics,
            })

        return pd.DataFrame(results)

    def analyze_volatility_sensitivity(
        self,
        model_path: Optional[str] = None,
        vol_range: Tuple[float, float] = (0.10, 0.50),
        n_vols: int = 5,
        n_episodes: int = 50,
        seed: int = 42,
    ) -> pd.DataFrame:
        """
        Analyze sensitivity to implied volatility.

        Args:
            model_path: Path to RL model
            vol_range: Range of volatilities
            n_vols: Number of volatility levels
            n_episodes: Episodes per volatility
            seed: Random seed

        Returns:
            DataFrame with results
        """
        vols = np.linspace(vol_range[0], vol_range[1], n_vols)
        results = []

        for vol in vols:
            print(f"Testing volatility: {vol*100:.1f}%")

            metrics = self._evaluate_with_params(
                model_path=model_path,
                implied_vol=vol,
                n_episodes=n_episodes,
                seed=seed,
            )

            results.append({
                "Implied Vol": vol,
                "Vol %": vol * 100,
                **metrics,
            })

        return pd.DataFrame(results)

    def analyze_transaction_cost_sensitivity(
        self,
        model_path: Optional[str] = None,
        cost_multipliers: List[float] = [0.5, 1.0, 2.0, 5.0, 10.0],
        n_episodes: int = 50,
        seed: int = 42,
    ) -> pd.DataFrame:
        """
        Analyze sensitivity to transaction costs.

        Args:
            model_path: Path to RL model
            cost_multipliers: Multipliers for base transaction cost
            n_episodes: Episodes per cost level
            seed: Random seed

        Returns:
            DataFrame with results
        """
        results = []
        base_spread = self.config.market.stock_bid_ask_spread

        for mult in cost_multipliers:
            print(f"Testing cost multiplier: {mult}x")

            # Modify config
            test_config = Config()
            test_config.market.stock_bid_ask_spread = base_spread * mult

            env = DynamicHedgingEnv(config=test_config)

            metrics = self._evaluate_env(
                model_path=model_path,
                env=env,
                n_episodes=n_episodes,
                seed=seed,
            )

            results.append({
                "Cost Multiplier": mult,
                "Spread (bps)": base_spread * mult * 10000,
                **metrics,
            })

        return pd.DataFrame(results)

    def run_full_sensitivity(
        self,
        model_path: Optional[str] = None,
        n_episodes: int = 50,
        seed: int = 42,
    ) -> Dict[str, pd.DataFrame]:
        """
        Run all sensitivity analyses.

        Args:
            model_path: Path to RL model
            n_episodes: Episodes per configuration
            seed: Random seed

        Returns:
            Dictionary of DataFrames
        """
        results = {}

        print("\n=== Strike Sensitivity ===")
        results["strike"] = self.analyze_strike_sensitivity(
            model_path=model_path,
            n_episodes=n_episodes,
            seed=seed,
        )

        print("\n=== TTM Sensitivity ===")
        results["ttm"] = self.analyze_ttm_sensitivity(
            model_path=model_path,
            n_episodes=n_episodes,
            seed=seed,
        )

        print("\n=== Volatility Sensitivity ===")
        results["volatility"] = self.analyze_volatility_sensitivity(
            model_path=model_path,
            n_episodes=n_episodes,
            seed=seed,
        )

        print("\n=== Transaction Cost Sensitivity ===")
        results["cost"] = self.analyze_transaction_cost_sensitivity(
            model_path=model_path,
            n_episodes=n_episodes,
            seed=seed,
        )

        # Save results
        for name, df in results.items():
            df.to_csv(self.results_dir / f"sensitivity_{name}.csv", index=False)

        return results

    def _evaluate_with_params(
        self,
        model_path: Optional[str],
        strike: Optional[float] = None,
        ttm_days: Optional[int] = None,
        implied_vol: Optional[float] = None,
        n_episodes: int = 50,
        seed: int = 42,
    ) -> Dict[str, float]:
        """
        Evaluate with specific option parameters.

        Returns:
            Dictionary of metrics
        """
        config = Config()

        if strike is not None:
            config.option.strike_price = strike
        if ttm_days is not None:
            config.option.time_to_expiry_days = ttm_days
        if implied_vol is not None:
            config.market.base_implied_vol = implied_vol

        env = DynamicHedgingEnv(config=config)

        return self._evaluate_env(
            model_path=model_path,
            env=env,
            n_episodes=n_episodes,
            seed=seed,
        )

    def _evaluate_env(
        self,
        model_path: Optional[str],
        env: DynamicHedgingEnv,
        n_episodes: int,
        seed: int,
    ) -> Dict[str, float]:
        """
        Evaluate on given environment.

        Returns:
            Dictionary of metrics
        """
        rng = np.random.default_rng(seed)

        all_pnls = []
        all_costs = []
        all_errors = []
        all_rehedges = []

        # Use RL model if provided, otherwise use baseline
        if model_path is not None:
            model = PPO.load(model_path)
            use_rl = True
        else:
            baseline = DeltaHedgingDaily()
            use_rl = False

        for _ in range(n_episodes):
            obs, info = env.reset(seed=int(rng.integers(0, 2**31)))
            done = False

            if not use_rl:
                baseline.reset()

            while not done:
                if use_rl:
                    action, _ = model.predict(obs, deterministic=True)
                else:
                    target = baseline.get_target_hedge_ratio(
                        spot=env.market.current_price,
                        strike=env._strike,
                        ttm=env._ttm,
                        sigma=env._implied_vol,
                        option_type=env._option_type,
                        current_ratio=env._hedge_ratio,
                    )
                    action = np.array([target - env._hedge_ratio], dtype=np.float32)
                    baseline.step()

                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

            stats = env.get_episode_statistics()
            all_pnls.append(stats["total_pnl"])
            all_costs.append(stats["total_transaction_cost"])
            all_errors.append(stats["mean_hedge_error"])
            all_rehedges.append(stats["rehedge_count"])

        return {
            "Mean P&L": np.mean(all_pnls),
            "Std P&L": np.std(all_pnls),
            "Sharpe": np.mean(all_pnls) / (np.std(all_pnls) + 1e-6),
            "Mean Error": np.mean(all_errors),
            "Mean Cost": np.mean(all_costs),
            "Mean Rehedges": np.mean(all_rehedges),
        }


if __name__ == "__main__":
    analyzer = SensitivityAnalyzer()

    # Run with baseline (no model)
    print("Running sensitivity analysis with delta hedging baseline...")
    results = analyzer.run_full_sensitivity(n_episodes=30)

    for name, df in results.items():
        print(f"\n=== {name.upper()} SENSITIVITY ===")
        print(df.to_string(index=False))
