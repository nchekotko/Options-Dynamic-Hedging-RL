"""
Analysis module for hedging strategies.

Provides:
- Strategy comparison tools
- Sensitivity analysis
- Performance visualization
"""

from .comparison import (
    run_comparison,
    compare_scenarios,
    save_comparison_results,
    generate_latex_table,
)
from .sensitivity import SensitivityAnalyzer

__all__ = [
    "run_comparison",
    "compare_scenarios",
    "save_comparison_results",
    "generate_latex_table",
    "SensitivityAnalyzer",
]
