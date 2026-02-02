"""
Metrics calculation utilities for hedging evaluation.

Provides financial metrics and risk measures.
"""

import numpy as np
from typing import List, Optional, Union
from dataclasses import dataclass


@dataclass
class PerformanceMetrics:
    """Container for performance metrics."""

    total_return: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    win_rate: float
    profit_factor: float
    mean_pnl: float
    std_pnl: float
    n_trades: int


def calculate_sharpe_ratio(
    returns: Union[List[float], np.ndarray],
    risk_free_rate: float = 0.0,
    annualization_factor: float = 252.0,
) -> float:
    """
    Calculate Sharpe ratio.

    Args:
        returns: Array of returns
        risk_free_rate: Risk-free rate (annualized)
        annualization_factor: Factor to annualize (252 for daily)

    Returns:
        Sharpe ratio
    """
    returns = np.array(returns)

    if len(returns) == 0 or np.std(returns) == 0:
        return 0.0

    excess_returns = returns - risk_free_rate / annualization_factor
    return np.sqrt(annualization_factor) * np.mean(excess_returns) / np.std(excess_returns)


def calculate_sortino_ratio(
    returns: Union[List[float], np.ndarray],
    risk_free_rate: float = 0.0,
    annualization_factor: float = 252.0,
) -> float:
    """
    Calculate Sortino ratio (downside risk adjusted).

    Args:
        returns: Array of returns
        risk_free_rate: Risk-free rate (annualized)
        annualization_factor: Annualization factor

    Returns:
        Sortino ratio
    """
    returns = np.array(returns)

    if len(returns) == 0:
        return 0.0

    excess_returns = returns - risk_free_rate / annualization_factor
    downside_returns = excess_returns[excess_returns < 0]

    if len(downside_returns) == 0 or np.std(downside_returns) == 0:
        return np.inf if np.mean(excess_returns) > 0 else 0.0

    downside_std = np.std(downside_returns)
    return np.sqrt(annualization_factor) * np.mean(excess_returns) / downside_std


def calculate_max_drawdown(
    equity_curve: Union[List[float], np.ndarray],
) -> float:
    """
    Calculate maximum drawdown.

    Args:
        equity_curve: Cumulative P&L or equity values

    Returns:
        Maximum drawdown as positive fraction
    """
    equity = np.array(equity_curve)

    if len(equity) == 0:
        return 0.0

    # Calculate running maximum
    running_max = np.maximum.accumulate(equity)

    # Calculate drawdowns
    drawdowns = (running_max - equity) / (np.abs(running_max) + 1e-10)

    return float(np.max(drawdowns))


def calculate_win_rate(
    pnls: Union[List[float], np.ndarray],
) -> float:
    """
    Calculate win rate (fraction of profitable trades).

    Args:
        pnls: Array of P&L values

    Returns:
        Win rate [0, 1]
    """
    pnls = np.array(pnls)

    if len(pnls) == 0:
        return 0.0

    return np.mean(pnls > 0)


def calculate_profit_factor(
    pnls: Union[List[float], np.ndarray],
) -> float:
    """
    Calculate profit factor (gross profits / gross losses).

    Args:
        pnls: Array of P&L values

    Returns:
        Profit factor (> 1 is profitable)
    """
    pnls = np.array(pnls)

    gross_profit = np.sum(pnls[pnls > 0])
    gross_loss = np.abs(np.sum(pnls[pnls < 0]))

    if gross_loss == 0:
        return np.inf if gross_profit > 0 else 0.0

    return gross_profit / gross_loss


def calculate_hedge_efficiency(
    option_pnls: Union[List[float], np.ndarray],
    hedge_pnls: Union[List[float], np.ndarray],
) -> float:
    """
    Calculate hedge efficiency (variance reduction).

    Args:
        option_pnls: Option position P&L
        hedge_pnls: Hedge position P&L

    Returns:
        Hedge efficiency (1 = perfect hedge)
    """
    option_pnls = np.array(option_pnls)
    hedge_pnls = np.array(hedge_pnls)

    total_pnls = option_pnls + hedge_pnls

    option_var = np.var(option_pnls)
    total_var = np.var(total_pnls)

    if option_var == 0:
        return 1.0

    # Variance reduction ratio
    return 1.0 - (total_var / option_var)


def calculate_performance_metrics(
    pnls: Union[List[float], np.ndarray],
    risk_free_rate: float = 0.0,
) -> PerformanceMetrics:
    """
    Calculate comprehensive performance metrics.

    Args:
        pnls: Array of episode P&L values
        risk_free_rate: Annual risk-free rate

    Returns:
        PerformanceMetrics dataclass
    """
    pnls = np.array(pnls)

    if len(pnls) == 0:
        return PerformanceMetrics(
            total_return=0.0,
            sharpe_ratio=0.0,
            sortino_ratio=0.0,
            max_drawdown=0.0,
            win_rate=0.0,
            profit_factor=0.0,
            mean_pnl=0.0,
            std_pnl=0.0,
            n_trades=0,
        )

    # Calculate equity curve
    equity_curve = np.cumsum(pnls)

    return PerformanceMetrics(
        total_return=float(np.sum(pnls)),
        sharpe_ratio=calculate_sharpe_ratio(pnls, risk_free_rate),
        sortino_ratio=calculate_sortino_ratio(pnls, risk_free_rate),
        max_drawdown=calculate_max_drawdown(equity_curve),
        win_rate=calculate_win_rate(pnls),
        profit_factor=calculate_profit_factor(pnls),
        mean_pnl=float(np.mean(pnls)),
        std_pnl=float(np.std(pnls)),
        n_trades=len(pnls),
    )


def format_metrics_table(metrics: PerformanceMetrics) -> str:
    """
    Format metrics as a readable table.

    Args:
        metrics: PerformanceMetrics object

    Returns:
        Formatted string
    """
    lines = [
        "=" * 40,
        "PERFORMANCE METRICS",
        "=" * 40,
        f"Total Return:    {metrics.total_return:>12.2f}",
        f"Sharpe Ratio:    {metrics.sharpe_ratio:>12.3f}",
        f"Sortino Ratio:   {metrics.sortino_ratio:>12.3f}",
        f"Max Drawdown:    {metrics.max_drawdown:>12.1%}",
        f"Win Rate:        {metrics.win_rate:>12.1%}",
        f"Profit Factor:   {metrics.profit_factor:>12.2f}",
        f"Mean P&L:        {metrics.mean_pnl:>12.2f}",
        f"Std P&L:         {metrics.std_pnl:>12.2f}",
        f"N Trades:        {metrics.n_trades:>12d}",
        "=" * 40,
    ]

    return "\n".join(lines)
