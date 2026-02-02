"""
Visualization utilities for hedging analysis.

Provides plotting functions for:
- Training curves
- Hedging performance
- Greeks evolution
- Comparison charts
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

# Check if matplotlib is available
try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def check_matplotlib():
    """Raise error if matplotlib not available."""
    if not HAS_MATPLOTLIB:
        raise ImportError(
            "matplotlib is required for visualization. "
            "Install with: pip install matplotlib"
        )


def plot_training_curves(
    log_dir: str,
    output_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    Plot training curves from tensorboard logs.

    Args:
        log_dir: Directory containing tensorboard logs
        output_path: Path to save figure
        show: Whether to display the plot
    """
    check_matplotlib()

    # This would require tensorboard or pandas to read the logs
    # For now, provide a placeholder implementation
    print(f"Training curves visualization from {log_dir}")
    print("Note: Implement tensorboard log parsing for full functionality")


def plot_hedging_episode(
    spot_prices: Union[List[float], np.ndarray],
    hedge_ratios: Union[List[float], np.ndarray],
    deltas: Union[List[float], np.ndarray],
    pnls: Union[List[float], np.ndarray],
    title: str = "Hedging Episode",
    output_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    Plot a single hedging episode.

    Args:
        spot_prices: Underlying prices
        hedge_ratios: Agent's hedge ratios
        deltas: Option deltas
        pnls: Cumulative P&L
        title: Plot title
        output_path: Path to save figure
        show: Whether to display
    """
    check_matplotlib()

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    # Spot price
    ax1 = axes[0]
    ax1.plot(spot_prices, "b-", linewidth=1.5, label="Spot Price")
    ax1.set_ylabel("Spot Price ($)")
    ax1.set_title(title)
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    # Hedge ratio vs delta
    ax2 = axes[1]
    ax2.plot(deltas, "g-", linewidth=1.5, label="Delta", alpha=0.7)
    ax2.plot(hedge_ratios, "r--", linewidth=1.5, label="Hedge Ratio")
    ax2.set_ylabel("Ratio")
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0, color="k", linestyle="-", alpha=0.3)

    # P&L
    ax3 = axes[2]
    ax3.plot(pnls, "m-", linewidth=1.5, label="Cumulative P&L")
    ax3.fill_between(
        range(len(pnls)),
        pnls,
        0,
        where=np.array(pnls) >= 0,
        color="green",
        alpha=0.3,
    )
    ax3.fill_between(
        range(len(pnls)),
        pnls,
        0,
        where=np.array(pnls) < 0,
        color="red",
        alpha=0.3,
    )
    ax3.set_ylabel("P&L ($)")
    ax3.set_xlabel("Time Step")
    ax3.legend(loc="upper left")
    ax3.grid(True, alpha=0.3)
    ax3.axhline(y=0, color="k", linestyle="-", alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


def plot_comparison_bars(
    strategies: List[str],
    metrics: Dict[str, List[float]],
    title: str = "Strategy Comparison",
    output_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    Plot bar chart comparing strategies.

    Args:
        strategies: List of strategy names
        metrics: Dict mapping metric names to values for each strategy
        title: Plot title
        output_path: Path to save figure
        show: Whether to display
    """
    check_matplotlib()

    n_strategies = len(strategies)
    n_metrics = len(metrics)

    fig, axes = plt.subplots(1, n_metrics, figsize=(4 * n_metrics, 5))

    if n_metrics == 1:
        axes = [axes]

    colors = plt.cm.Set2(np.linspace(0, 1, n_strategies))

    for ax, (metric_name, values) in zip(axes, metrics.items()):
        bars = ax.bar(strategies, values, color=colors)
        ax.set_ylabel(metric_name)
        ax.set_title(metric_name)
        ax.tick_params(axis="x", rotation=45)
        ax.grid(True, axis="y", alpha=0.3)

        # Add value labels
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.annotate(
                f"{val:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


def plot_pnl_distribution(
    pnls: Dict[str, List[float]],
    title: str = "P&L Distribution",
    output_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    Plot P&L distributions for multiple strategies.

    Args:
        pnls: Dict mapping strategy names to P&L arrays
        title: Plot title
        output_path: Path to save figure
        show: Whether to display
    """
    check_matplotlib()

    fig, ax = plt.subplots(figsize=(10, 6))

    for name, values in pnls.items():
        ax.hist(values, bins=30, alpha=0.5, label=name, density=True)

    ax.set_xlabel("P&L ($)")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axvline(x=0, color="k", linestyle="--", alpha=0.5)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


def plot_sensitivity_heatmap(
    data: np.ndarray,
    x_labels: List[str],
    y_labels: List[str],
    x_name: str,
    y_name: str,
    metric_name: str = "Sharpe Ratio",
    output_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    Plot sensitivity heatmap.

    Args:
        data: 2D array of metric values
        x_labels: Labels for x-axis
        y_labels: Labels for y-axis
        x_name: X-axis variable name
        y_name: Y-axis variable name
        metric_name: Name of the metric
        output_path: Path to save figure
        show: Whether to display
    """
    check_matplotlib()

    fig, ax = plt.subplots(figsize=(10, 8))

    im = ax.imshow(data, cmap="RdYlGn", aspect="auto")

    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_xticklabels(x_labels)
    ax.set_yticklabels(y_labels)

    ax.set_xlabel(x_name)
    ax.set_ylabel(y_name)
    ax.set_title(f"{metric_name} Sensitivity")

    # Add colorbar
    cbar = plt.colorbar(im)
    cbar.set_label(metric_name)

    # Add value annotations
    for i in range(len(y_labels)):
        for j in range(len(x_labels)):
            text = ax.text(
                j, i, f"{data[i, j]:.2f}",
                ha="center", va="center",
                color="white" if abs(data[i, j]) > 0.5 * np.max(np.abs(data)) else "black",
                fontsize=8,
            )

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


def plot_greeks_evolution(
    time_steps: Union[List[float], np.ndarray],
    delta: Union[List[float], np.ndarray],
    gamma: Union[List[float], np.ndarray],
    theta: Union[List[float], np.ndarray],
    vega: Union[List[float], np.ndarray],
    title: str = "Greeks Evolution",
    output_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    Plot Greeks evolution over time.

    Args:
        time_steps: Time points
        delta, gamma, theta, vega: Greek values
        title: Plot title
        output_path: Path to save figure
        show: Whether to display
    """
    check_matplotlib()

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    greeks = [
        ("Delta", delta, "b"),
        ("Gamma", gamma, "g"),
        ("Theta", theta, "r"),
        ("Vega", vega, "purple"),
    ]

    for ax, (name, values, color) in zip(axes.flatten(), greeks):
        ax.plot(time_steps, values, color=color, linewidth=1.5)
        ax.set_xlabel("Time")
        ax.set_ylabel(name)
        ax.set_title(name)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color="k", linestyle="--", alpha=0.3)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


def create_summary_figure(
    results: Dict[str, Dict],
    output_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    Create comprehensive summary figure.

    Args:
        results: Dictionary with scenario results
        output_path: Path to save figure
        show: Whether to display
    """
    check_matplotlib()

    scenarios = list(results.keys())
    n_scenarios = len(scenarios)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Sharpe ratios
    ax1 = axes[0, 0]
    sharpes_rl = [results[s]["rl_agent"]["sharpe"] for s in scenarios]
    sharpes_baseline = [results[s]["best_baseline"]["sharpe"] for s in scenarios]

    x = np.arange(n_scenarios)
    width = 0.35

    ax1.bar(x - width/2, sharpes_rl, width, label="RL Agent", color="steelblue")
    ax1.bar(x + width/2, sharpes_baseline, width, label="Best Baseline", color="coral")
    ax1.set_ylabel("Sharpe Ratio")
    ax1.set_title("Sharpe Ratio Comparison")
    ax1.set_xticks(x)
    ax1.set_xticklabels(scenarios, rotation=45)
    ax1.legend()
    ax1.grid(True, axis="y", alpha=0.3)

    # Mean P&L
    ax2 = axes[0, 1]
    pnls_rl = [results[s]["rl_agent"]["mean_pnl"] for s in scenarios]
    pnls_baseline = [results[s]["best_baseline"]["mean_pnl"] for s in scenarios]

    ax2.bar(x - width/2, pnls_rl, width, label="RL Agent", color="steelblue")
    ax2.bar(x + width/2, pnls_baseline, width, label="Best Baseline", color="coral")
    ax2.set_ylabel("Mean P&L ($)")
    ax2.set_title("Mean P&L Comparison")
    ax2.set_xticks(x)
    ax2.set_xticklabels(scenarios, rotation=45)
    ax2.legend()
    ax2.grid(True, axis="y", alpha=0.3)

    # Hedge Error
    ax3 = axes[1, 0]
    errors_rl = [results[s]["rl_agent"]["mean_hedge_error"] for s in scenarios]
    errors_baseline = [results[s]["best_baseline"]["mean_hedge_error"] for s in scenarios]

    ax3.bar(x - width/2, errors_rl, width, label="RL Agent", color="steelblue")
    ax3.bar(x + width/2, errors_baseline, width, label="Best Baseline", color="coral")
    ax3.set_ylabel("Mean Hedge Error")
    ax3.set_title("Hedge Error Comparison")
    ax3.set_xticks(x)
    ax3.set_xticklabels(scenarios, rotation=45)
    ax3.legend()
    ax3.grid(True, axis="y", alpha=0.3)

    # Improvement summary
    ax4 = axes[1, 1]
    improvements = [results[s]["rl_improvement"]["sharpe_delta"] for s in scenarios]
    colors = ["green" if imp > 0 else "red" for imp in improvements]

    ax4.bar(scenarios, improvements, color=colors)
    ax4.set_ylabel("Sharpe Improvement")
    ax4.set_title("RL Improvement over Baseline")
    ax4.axhline(y=0, color="k", linestyle="-", alpha=0.5)
    ax4.tick_params(axis="x", rotation=45)
    ax4.grid(True, axis="y", alpha=0.3)

    plt.suptitle("Hedging Performance Summary", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()
