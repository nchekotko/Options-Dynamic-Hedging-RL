"""
Evaluation module for trained hedging agents.

Provides comprehensive evaluation across multiple scenarios:
- Normal market conditions
- High volatility
- Crisis conditions
- Gap risk
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import json

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from ..env import DynamicHedgingEnv
from ..pricing import VolatilityRegime
from ..baselines import get_all_baselines, evaluate_baseline
from ..config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class EvaluationScenario:
    """Configuration for an evaluation scenario."""

    name: str
    vol_regime: Optional[str] = None
    implied_vol: float = 0.20
    n_episodes: int = 100
    inject_gap: bool = False
    gap_magnitude: float = 0.0
    gap_step: int = 10
    description: str = ""


# Predefined scenarios
EVALUATION_SCENARIOS = [
    EvaluationScenario(
        name="normal",
        vol_regime="normal",
        implied_vol=0.20,
        n_episodes=100,
        description="Normal market conditions with moderate volatility",
    ),
    EvaluationScenario(
        name="low_vol",
        vol_regime="low",
        implied_vol=0.10,
        n_episodes=100,
        description="Low volatility environment",
    ),
    EvaluationScenario(
        name="high_vol",
        vol_regime="high",
        implied_vol=0.40,
        n_episodes=100,
        description="High volatility environment",
    ),
    EvaluationScenario(
        name="crisis",
        vol_regime="crisis",
        implied_vol=0.60,
        n_episodes=100,
        description="Crisis conditions with extreme volatility",
    ),
    EvaluationScenario(
        name="gap_down",
        vol_regime="normal",
        implied_vol=0.20,
        n_episodes=50,
        inject_gap=True,
        gap_magnitude=-0.10,  # 10% down
        gap_step=10,
        description="Normal conditions with 10% gap down mid-episode",
    ),
    EvaluationScenario(
        name="gap_up",
        vol_regime="normal",
        implied_vol=0.20,
        n_episodes=50,
        inject_gap=True,
        gap_magnitude=0.10,  # 10% up
        gap_step=10,
        description="Normal conditions with 10% gap up mid-episode",
    ),
]


class HedgingEvaluator:
    """
    Comprehensive evaluator for hedging agents.

    Supports:
    - RL model evaluation
    - Baseline strategy comparison
    - Multiple scenario testing
    - Detailed metrics collection
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        results_dir: Optional[str] = None,
    ):
        """
        Initialize the evaluator.

        Args:
            config: Configuration object
            results_dir: Directory for saving results
        """
        self.config = config or Config()
        self.results_dir = Path(results_dir or self.config.evaluation.results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def evaluate_rl_agent(
        self,
        model_path: str,
        scenarios: Optional[List[EvaluationScenario]] = None,
        seed: int = 42,
    ) -> Dict[str, Dict]:
        """
        Evaluate RL agent across scenarios.

        Args:
            model_path: Path to trained model
            scenarios: List of scenarios (uses defaults if None)
            seed: Random seed

        Returns:
            Dictionary mapping scenario names to results
        """
        scenarios = scenarios or EVALUATION_SCENARIOS

        # Load model
        model = PPO.load(model_path)
        logger.info(f"Loaded model from {model_path}")

        # Load normalization stats if available
        norm_path = Path(model_path).parent / "vec_normalize.pkl"

        results = {}

        for scenario in scenarios:
            logger.info(f"Evaluating scenario: {scenario.name}")

            scenario_results = self._evaluate_scenario(
                model=model,
                scenario=scenario,
                norm_path=norm_path if norm_path.exists() else None,
                seed=seed,
            )

            results[scenario.name] = scenario_results

        return results

    def _evaluate_scenario(
        self,
        model: PPO,
        scenario: EvaluationScenario,
        norm_path: Optional[Path] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Evaluate model on a single scenario.

        Args:
            model: PPO model
            scenario: Scenario configuration
            norm_path: Path to normalization stats
            seed: Random seed

        Returns:
            Scenario results
        """
        rng = np.random.default_rng(seed)

        # Create environment
        env = DynamicHedgingEnv(config=self.config)

        # Wrap for model compatibility
        vec_env = DummyVecEnv([lambda: env])

        if norm_path:
            vec_env = VecNormalize.load(str(norm_path), vec_env)
            vec_env.training = False
            vec_env.norm_reward = False

        # Collect metrics
        all_rewards = []
        all_pnls = []
        all_costs = []
        all_errors = []
        all_rehedges = []
        all_final_positions = []

        for ep in range(scenario.n_episodes):
            # Reset with scenario options
            reset_options = {
                "vol_regime": scenario.vol_regime,
                "implied_vol": scenario.implied_vol,
            }

            obs = vec_env.reset()
            if hasattr(vec_env, 'envs'):
                vec_env.envs[0].reset(options=reset_options)
                obs = vec_env.envs[0]._get_observation()
                obs = vec_env.normalize_obs(obs.reshape(1, -1))

            done = False
            step = 0
            episode_reward = 0
            episode_errors = []

            while not done:
                # Inject gap if configured
                if scenario.inject_gap and step == scenario.gap_step:
                    if hasattr(vec_env, 'envs'):
                        vec_env.envs[0].market.inject_gap(scenario.gap_magnitude)

                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, info = vec_env.step(action)

                episode_reward += reward[0]
                step += 1

                if "reward_components" in info[0]:
                    episode_errors.append(info[0]["reward_components"].get("hedge_error", 0))

            # Collect episode statistics
            all_rewards.append(episode_reward)

            if hasattr(vec_env, 'envs'):
                stats = vec_env.envs[0].get_episode_statistics()
                all_pnls.append(stats["total_pnl"])
                all_costs.append(stats["total_transaction_cost"])
                all_rehedges.append(stats["rehedge_count"])
                all_final_positions.append(stats["final_hedge_ratio"])

            all_errors.append(np.mean(episode_errors) if episode_errors else 0)

        vec_env.close()

        return {
            "scenario": scenario.name,
            "description": scenario.description,
            "n_episodes": scenario.n_episodes,
            "mean_reward": float(np.mean(all_rewards)),
            "std_reward": float(np.std(all_rewards)),
            "mean_pnl": float(np.mean(all_pnls)) if all_pnls else 0,
            "std_pnl": float(np.std(all_pnls)) if all_pnls else 0,
            "mean_cost": float(np.mean(all_costs)) if all_costs else 0,
            "mean_hedge_error": float(np.mean(all_errors)),
            "std_hedge_error": float(np.std(all_errors)),
            "mean_rehedges": float(np.mean(all_rehedges)) if all_rehedges else 0,
            "sharpe": float(np.mean(all_pnls) / (np.std(all_pnls) + 1e-6)) if all_pnls else 0,
        }

    def evaluate_baselines(
        self,
        scenarios: Optional[List[EvaluationScenario]] = None,
        seed: int = 42,
    ) -> Dict[str, List[Dict]]:
        """
        Evaluate all baseline strategies.

        Args:
            scenarios: List of scenarios
            seed: Random seed

        Returns:
            Dictionary mapping scenario names to baseline results
        """
        scenarios = scenarios or EVALUATION_SCENARIOS
        baselines = get_all_baselines()

        results = {}

        for scenario in scenarios:
            logger.info(f"Evaluating baselines on scenario: {scenario.name}")

            scenario_results = []

            # Create environment
            env = DynamicHedgingEnv(config=self.config)

            for baseline in baselines:
                baseline.reset()

                baseline_result = evaluate_baseline(
                    strategy=baseline,
                    env=env,
                    n_episodes=scenario.n_episodes,
                    seed=seed,
                )

                scenario_results.append(baseline_result)
                logger.info(f"  {baseline.name}: Sharpe={baseline_result['sharpe']:.3f}")

            results[scenario.name] = scenario_results

        return results

    def compare_rl_vs_baselines(
        self,
        model_path: str,
        scenarios: Optional[List[EvaluationScenario]] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Compare RL agent against all baselines.

        Args:
            model_path: Path to trained model
            scenarios: List of scenarios
            seed: Random seed

        Returns:
            Comparison results
        """
        scenarios = scenarios or EVALUATION_SCENARIOS

        # Evaluate RL agent
        rl_results = self.evaluate_rl_agent(model_path, scenarios, seed)

        # Evaluate baselines
        baseline_results = self.evaluate_baselines(scenarios, seed)

        # Compile comparison
        comparison = {}

        for scenario in scenarios:
            scenario_name = scenario.name

            rl_data = rl_results[scenario_name]

            # Find best baseline
            baselines = baseline_results[scenario_name]
            best_baseline = max(baselines, key=lambda x: x["sharpe"])

            comparison[scenario_name] = {
                "rl_agent": {
                    "sharpe": rl_data["sharpe"],
                    "mean_pnl": rl_data["mean_pnl"],
                    "mean_cost": rl_data["mean_cost"],
                    "mean_hedge_error": rl_data["mean_hedge_error"],
                    "mean_rehedges": rl_data["mean_rehedges"],
                },
                "best_baseline": {
                    "name": best_baseline["strategy"],
                    "sharpe": best_baseline["sharpe"],
                    "mean_pnl": best_baseline["mean_pnl"],
                    "mean_cost": best_baseline["mean_cost"],
                    "mean_hedge_error": best_baseline["mean_hedge_error"],
                    "mean_rehedges": best_baseline["mean_rehedges"],
                },
                "rl_improvement": {
                    "sharpe_delta": rl_data["sharpe"] - best_baseline["sharpe"],
                    "pnl_delta": rl_data["mean_pnl"] - best_baseline["mean_pnl"],
                    "cost_delta": rl_data["mean_cost"] - best_baseline["mean_cost"],
                    "error_delta": rl_data["mean_hedge_error"] - best_baseline["mean_hedge_error"],
                },
                "all_baselines": baselines,
            }

        return comparison

    def save_results(
        self,
        results: Dict,
        filename: str = "evaluation_results.json",
    ) -> Path:
        """
        Save results to JSON file.

        Args:
            results: Results dictionary
            filename: Output filename

        Returns:
            Path to saved file
        """
        output_path = self.results_dir / filename

        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

        logger.info(f"Saved results to {output_path}")

        return output_path

    def generate_report(
        self,
        comparison: Dict[str, Any],
    ) -> str:
        """
        Generate text report from comparison results.

        Args:
            comparison: Comparison results from compare_rl_vs_baselines

        Returns:
            Formatted report string
        """
        lines = []
        lines.append("=" * 60)
        lines.append("DYNAMIC HEDGING EVALUATION REPORT")
        lines.append("=" * 60)
        lines.append("")

        for scenario_name, data in comparison.items():
            lines.append(f"\n### Scenario: {scenario_name.upper()}")
            lines.append("-" * 40)

            rl = data["rl_agent"]
            best = data["best_baseline"]
            improvement = data["rl_improvement"]

            lines.append(f"\nRL Agent:")
            lines.append(f"  Sharpe Ratio:     {rl['sharpe']:>8.3f}")
            lines.append(f"  Mean P&L:         {rl['mean_pnl']:>8.2f}")
            lines.append(f"  Mean Cost:        {rl['mean_cost']:>8.2f}")
            lines.append(f"  Mean Hedge Error: {rl['mean_hedge_error']:>8.4f}")
            lines.append(f"  Mean Rehedges:    {rl['mean_rehedges']:>8.1f}")

            lines.append(f"\nBest Baseline ({best['name']}):")
            lines.append(f"  Sharpe Ratio:     {best['sharpe']:>8.3f}")
            lines.append(f"  Mean P&L:         {best['mean_pnl']:>8.2f}")
            lines.append(f"  Mean Cost:        {best['mean_cost']:>8.2f}")
            lines.append(f"  Mean Hedge Error: {best['mean_hedge_error']:>8.4f}")
            lines.append(f"  Mean Rehedges:    {best['mean_rehedges']:>8.1f}")

            lines.append(f"\nRL Improvement:")
            lines.append(f"  Sharpe Delta:     {improvement['sharpe_delta']:>+8.3f}")
            lines.append(f"  P&L Delta:        {improvement['pnl_delta']:>+8.2f}")
            lines.append(f"  Cost Delta:       {improvement['cost_delta']:>+8.2f}")
            lines.append(f"  Error Delta:      {improvement['error_delta']:>+8.4f}")

        lines.append("\n" + "=" * 60)

        report = "\n".join(lines)

        # Save report
        report_path = self.results_dir / "evaluation_report.txt"
        with open(report_path, "w") as f:
            f.write(report)

        return report


def run_full_evaluation(
    model_path: str,
    config: Optional[Config] = None,
    output_dir: Optional[str] = None,
) -> Dict:
    """
    Run full evaluation pipeline.

    Args:
        model_path: Path to trained model
        config: Configuration
        output_dir: Output directory

    Returns:
        Complete evaluation results
    """
    evaluator = HedgingEvaluator(config=config, results_dir=output_dir)

    # Run comparison
    comparison = evaluator.compare_rl_vs_baselines(model_path)

    # Save results
    evaluator.save_results(comparison, "comparison_results.json")

    # Generate report
    report = evaluator.generate_report(comparison)
    print(report)

    return comparison


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate hedging agent")
    parser.add_argument("--model", type=str, required=True, help="Path to model")
    parser.add_argument("--output", type=str, default="./results/evaluation")

    args = parser.parse_args()

    results = run_full_evaluation(
        model_path=args.model,
        output_dir=args.output,
    )
