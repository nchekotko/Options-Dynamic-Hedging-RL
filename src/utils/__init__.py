"""
Utilities module for options dynamic hedging.

Provides:
- Performance metrics calculation
- Visualization tools
"""

from .metrics import (
    PerformanceMetrics,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
    calculate_max_drawdown,
    calculate_win_rate,
    calculate_profit_factor,
    calculate_hedge_efficiency,
    calculate_performance_metrics,
    format_metrics_table,
)
from .visualization import (
    plot_training_curves,
    plot_hedging_episode,
    plot_comparison_bars,
    plot_pnl_distribution,
    plot_sensitivity_heatmap,
    plot_greeks_evolution,
    create_summary_figure,
)

__all__ = [
    # Metrics
    "PerformanceMetrics",
    "calculate_sharpe_ratio",
    "calculate_sortino_ratio",
    "calculate_max_drawdown",
    "calculate_win_rate",
    "calculate_profit_factor",
    "calculate_hedge_efficiency",
    "calculate_performance_metrics",
    "format_metrics_table",
    # Visualization
    "plot_training_curves",
    "plot_hedging_episode",
    "plot_comparison_bars",
    "plot_pnl_distribution",
    "plot_sensitivity_heatmap",
    "plot_greeks_evolution",
    "create_summary_figure",
]
