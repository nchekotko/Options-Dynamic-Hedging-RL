#!/usr/bin/env python3
"""
Main entry point for Options Dynamic Hedging RL system.

Usage:
    python run.py train           # Train the RL agent
    python run.py evaluate        # Evaluate trained model
    python run.py compare         # Compare with baselines
    python run.py sensitivity     # Run sensitivity analysis
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))


def train(args):
    """Train the RL hedging agent."""
    from src import Config, train_hedging_agent

    print("=" * 60)
    print("TRAINING RL HEDGING AGENT")
    print("=" * 60)

    config = Config()

    if args.timesteps:
        config.ppo.total_timesteps = args.timesteps

    trainer = train_hedging_agent(
        config=config,
        total_timesteps=config.ppo.total_timesteps,
        n_envs=args.n_envs,
        experiment_name=args.name,
    )

    # Evaluate
    print("\nRunning final evaluation...")
    results = trainer.evaluate(n_episodes=args.eval_episodes)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    for key, value in results.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")

    trainer.close()
    return trainer


def evaluate(args):
    """Evaluate a trained model."""
    from src import Config, HedgingEvaluator
    from src.agents import run_full_evaluation

    print("=" * 60)
    print("EVALUATING MODEL")
    print("=" * 60)

    if not args.model:
        print("Error: --model path is required for evaluation")
        return

    results = run_full_evaluation(
        model_path=args.model,
        output_dir=args.output,
    )

    return results


def compare(args):
    """Compare baseline strategies."""
    from src.analysis import run_comparison, compare_scenarios

    print("=" * 60)
    print("COMPARING BASELINE STRATEGIES")
    print("=" * 60)

    # Basic comparison
    df = run_comparison(n_episodes=args.n_episodes)

    print("\n" + "=" * 60)
    print("COMPARISON RESULTS")
    print("=" * 60)
    print(df.to_string(index=False))

    # Save results
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "baseline_comparison.csv", index=False)

    print(f"\nResults saved to {args.output}")


def sensitivity(args):
    """Run sensitivity analysis."""
    from src.analysis import SensitivityAnalyzer

    print("=" * 60)
    print("RUNNING SENSITIVITY ANALYSIS")
    print("=" * 60)

    analyzer = SensitivityAnalyzer(results_dir=args.output)

    results = analyzer.run_full_sensitivity(
        model_path=args.model if args.model else None,
        n_episodes=args.n_episodes,
    )

    print("\n" + "=" * 60)
    print("SENSITIVITY ANALYSIS COMPLETE")
    print("=" * 60)

    for name, df in results.items():
        print(f"\n=== {name.upper()} ===")
        print(df.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(
        description="Options Dynamic Hedging RL System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train RL agent")
    train_parser.add_argument(
        "--timesteps", type=int, default=200000,
        help="Total training timesteps"
    )
    train_parser.add_argument(
        "--n-envs", type=int, default=4,
        help="Number of parallel environments"
    )
    train_parser.add_argument(
        "--name", type=str, default=None,
        help="Experiment name"
    )
    train_parser.add_argument(
        "--eval-episodes", type=int, default=50,
        help="Number of evaluation episodes"
    )

    # Evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate trained model")
    eval_parser.add_argument(
        "--model", type=str, required=True,
        help="Path to trained model"
    )
    eval_parser.add_argument(
        "--output", type=str, default="./results/evaluation",
        help="Output directory"
    )

    # Compare command
    compare_parser = subparsers.add_parser("compare", help="Compare baselines")
    compare_parser.add_argument(
        "--n-episodes", type=int, default=100,
        help="Episodes per strategy"
    )
    compare_parser.add_argument(
        "--output", type=str, default="./results/comparison",
        help="Output directory"
    )

    # Sensitivity command
    sens_parser = subparsers.add_parser("sensitivity", help="Run sensitivity analysis")
    sens_parser.add_argument(
        "--model", type=str, default=None,
        help="Path to trained model (uses baseline if not provided)"
    )
    sens_parser.add_argument(
        "--n-episodes", type=int, default=30,
        help="Episodes per configuration"
    )
    sens_parser.add_argument(
        "--output", type=str, default="./results/sensitivity",
        help="Output directory"
    )

    args = parser.parse_args()

    if args.command == "train":
        train(args)
    elif args.command == "evaluate":
        evaluate(args)
    elif args.command == "compare":
        compare(args)
    elif args.command == "sensitivity":
        sensitivity(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
