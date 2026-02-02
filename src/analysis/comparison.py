"""
Comparison analysis module for hedging strategies.

Generates comprehensive comparison reports and visualizations
between RL agent and baseline strategies.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..env import DynamicHedgingEnv
from ..baselines import get_all_baselines, evaluate_baseline
from ..config import Config


@dataclass
class ComparisonMetrics:
    """Container for comparison metrics."""

    strategy_name: str
    mean_pnl: float
    std_pnl: float
    sharpe_ratio: float
    mean_hedge_error: float
    mean_transaction_cost: float
    mean_rehedges: float
    win_rate: float
    max_drawdown: float


def run_comparison(
    config: Optional[Config] = None,
    n_episodes: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Run comparison of all baseline strategies.

    Args:
        config: Configuration
        n_episodes: Number of episodes per strategy
        seed: Random seed

    Returns:
        DataFrame with comparison results
    """
    config = config or Config()

    # Create environment
    env = DynamicHedgingEnv(config=config)

    # Get all baselines
    baselines = get_all_baselines()

    results = []

    for baseline in baselines:
        print(f"Evaluating {baseline.name}...")

        baseline_result = evaluate_baseline(
            strategy=baseline,
            env=env,
            n_episodes=n_episodes,
            seed=seed,
        )

        results.append({
            "Strategy": baseline_result["strategy"],
            "Mean P&L": baseline_result["mean_pnl"],
            "Std P&L": baseline_result["std_pnl"],
            "Sharpe": baseline_result["sharpe"],
            "Mean Hedge Error (bps)": baseline_result["mean_hedge_error"] * 10000,
            "Mean Cost": baseline_result["mean_cost"],
            "Mean Rehedges": baseline_result["mean_rehedges"],
        })

    df = pd.DataFrame(results)
    df = df.sort_values("Sharpe", ascending=False)

    return df


def compare_scenarios(
    config: Optional[Config] = None,
    scenarios: Optional[List[Dict]] = None,
    n_episodes: int = 50,
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """
    Compare strategies across different market scenarios.

    Args:
        config: Configuration
        scenarios: List of scenario configurations
        n_episodes: Episodes per scenario
        seed: Random seed

    Returns:
        Dictionary mapping scenario names to result DataFrames
    """
    config = config or Config()

    if scenarios is None:
        scenarios = [
            {"name": "normal", "vol_regime": "normal", "implied_vol": 0.20},
            {"name": "low_vol", "vol_regime": "low", "implied_vol": 0.10},
            {"name": "high_vol", "vol_regime": "high", "implied_vol": 0.40},
        ]

    results = {}

    for scenario in scenarios:
        print(f"\n=== Scenario: {scenario['name']} ===")

        # Create environment with scenario settings
        env = DynamicHedgingEnv(config=config)

        # Evaluate baselines
        baselines = get_all_baselines()
        scenario_results = []

        for baseline in baselines:
            baseline.reset()

            # Custom evaluation with scenario options
            rng = np.random.default_rng(seed)
            all_pnls = []
            all_costs = []
            all_errors = []

            for _ in range(n_episodes):
                baseline.reset()

                options = {
                    "vol_regime": scenario.get("vol_regime", "normal"),
                    "implied_vol": scenario.get("implied_vol", 0.20),
                }

                obs, info = env.reset(options=options)
                done = False

                while not done:
                    target_ratio = baseline.get_target_hedge_ratio(
                        spot=env.market.current_price,
                        strike=env._strike,
                        ttm=env._ttm,
                        sigma=env._implied_vol,
                        option_type=env._option_type,
                        current_ratio=env._hedge_ratio,
                    )

                    action = np.array([target_ratio - env._hedge_ratio], dtype=np.float32)
                    obs, reward, terminated, truncated, info = env.step(action)
                    baseline.step()
                    done = terminated or truncated

                stats = env.get_episode_statistics()
                all_pnls.append(stats["total_pnl"])
                all_costs.append(stats["total_transaction_cost"])
                all_errors.append(stats["mean_hedge_error"])

            scenario_results.append({
                "Strategy": baseline.name,
                "Mean P&L": np.mean(all_pnls),
                "Std P&L": np.std(all_pnls),
                "Sharpe": np.mean(all_pnls) / (np.std(all_pnls) + 1e-6),
                "Mean Error": np.mean(all_errors),
                "Mean Cost": np.mean(all_costs),
            })

        results[scenario["name"]] = pd.DataFrame(scenario_results).sort_values(
            "Sharpe", ascending=False
        )

    return results


def generate_latex_table(df: pd.DataFrame, caption: str = "Strategy Comparison") -> str:
    """
    Generate LaTeX table from results DataFrame.

    Args:
        df: Results DataFrame
        caption: Table caption

    Returns:
        LaTeX table string
    """
    latex = df.to_latex(
        index=False,
        float_format="%.3f",
        caption=caption,
        label="tab:comparison",
    )

    return latex


def save_comparison_results(
    results: Dict[str, pd.DataFrame],
    output_dir: str = "./results/analysis",
) -> None:
    """
    Save comparison results to files.

    Args:
        results: Dictionary of DataFrames
        output_dir: Output directory
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for scenario_name, df in results.items():
        # Save CSV
        csv_path = output_path / f"comparison_{scenario_name}.csv"
        df.to_csv(csv_path, index=False)

        # Save LaTeX
        latex_path = output_path / f"comparison_{scenario_name}.tex"
        latex = generate_latex_table(df, caption=f"Strategy Comparison - {scenario_name}")
        with open(latex_path, "w") as f:
            f.write(latex)

    print(f"Results saved to {output_dir}")


if __name__ == "__main__":
    # Run basic comparison
    print("Running baseline comparison...")
    df = run_comparison(n_episodes=100)

    print("\n" + "=" * 60)
    print("COMPARISON RESULTS")
    print("=" * 60)
    print(df.to_string(index=False))

    # Run scenario comparison
    print("\n\nRunning scenario comparison...")
    scenario_results = compare_scenarios(n_episodes=50)

    for scenario_name, scenario_df in scenario_results.items():
        print(f"\n=== {scenario_name.upper()} ===")
        print(scenario_df.to_string(index=False))

    # Save results
    save_comparison_results(scenario_results)
