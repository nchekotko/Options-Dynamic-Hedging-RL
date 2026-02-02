"""
Configuration module for Options Dynamic Hedging RL system.

Contains all hyperparameters, environment settings, and training configurations.
All values can be overridden via YAML config files or environment variables.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Literal
from pathlib import Path
import yaml


@dataclass
class OptionConfig:
    """Option contract configuration."""

    # Option parameters
    option_type: Literal["call", "put"] = "call"
    strike_price: float = 100.0
    time_to_expiry_days: int = 30  # Initial TTM in days

    # Ranges for training randomization
    strike_range: tuple = (90.0, 110.0)
    ttm_range_days: tuple = (7, 60)

    # Contract specifications
    contract_multiplier: float = 100.0  # 1 option = 100 shares


@dataclass
class MarketConfig:
    """Market dynamics configuration."""

    # Initial conditions
    initial_spot_price: float = 100.0
    risk_free_rate: float = 0.05  # 5% annual
    dividend_yield: float = 0.0

    # Volatility settings
    base_implied_vol: float = 0.20  # 20% annual
    vol_range: tuple = (0.10, 0.50)

    # GBM parameters for spot price
    gbm_mu: float = 0.05  # Drift
    gbm_sigma: float = 0.20  # Base volatility

    # Volatility regime switching
    vol_low: float = 0.10
    vol_normal: float = 0.20
    vol_high: float = 0.40
    regime_transition_prob: float = 0.02  # Per step

    # Price dynamics
    dt: float = 1/252  # One trading day

    # Transaction costs
    stock_bid_ask_spread: float = 0.001  # 10 bps
    stock_commission: float = 0.0001  # 1 bp per share

    # Price jump settings (for stress testing)
    jump_intensity: float = 0.05  # 5% chance per day
    jump_mean: float = 0.0
    jump_std: float = 0.05  # 5% jump size std


@dataclass
class EnvConfig:
    """RL Environment configuration."""

    # Episode settings
    episode_length_days: int = 30
    steps_per_day: int = 1  # Daily rebalancing

    # State space settings
    price_history_window: int = 20  # Log returns history

    # Action space
    hedge_ratio_min: float = -2.0  # Can go short more than delta
    hedge_ratio_max: float = 2.0

    # Rehedging constraints
    min_rehedge_interval: int = 1  # Steps between rehedges
    rehedge_threshold: float = 0.0  # No threshold (can always rehedge)

    # Reward function weights
    hedge_error_weight: float = 1.0
    transaction_cost_weight: float = 1.0
    gamma_penalty_weight: float = 0.1  # Penalty for gamma exposure
    terminal_pnl_weight: float = 1.0
    reward_scaling: float = 1000.0

    # Position limits
    max_stock_position: float = 10000.0  # In shares


@dataclass
class PPOConfig:
    """PPO algorithm configuration."""

    # Core hyperparameters
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95

    # Policy settings
    clip_range: float = 0.2
    clip_range_vf: Optional[float] = None
    normalize_advantage: bool = True

    # Entropy and value function
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5

    # Learning rate schedule
    lr_schedule: Literal["constant", "linear"] = "constant"

    # Network architecture
    policy_net_arch: List[int] = field(default_factory=lambda: [128, 128])
    value_net_arch: List[int] = field(default_factory=lambda: [128, 128])
    activation: str = "tanh"

    # Training settings
    total_timesteps: int = 200_000
    eval_freq: int = 5_000
    n_eval_episodes: int = 20

    # Logging
    tensorboard_log: str = "./results/logs/tensorboard"
    verbose: int = 1


@dataclass
class EvaluationConfig:
    """Evaluation and comparison configuration."""

    # Test scenarios
    n_episodes_per_scenario: int = 100

    # Scenario settings
    normal_vol: float = 0.20
    high_vol: float = 0.40
    crisis_vol: float = 0.60

    # Gap risk scenario
    gap_magnitude: float = 0.10  # 10% overnight gap

    # Output paths
    results_dir: str = "./results/evaluation"
    figures_dir: str = "./results/figures"


@dataclass
class Config:
    """Main configuration container."""

    option: OptionConfig = field(default_factory=OptionConfig)
    market: MarketConfig = field(default_factory=MarketConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    # Paths
    project_root: Path = field(default_factory=lambda: Path(__file__).parent.parent)
    models_dir: Path = field(default_factory=lambda: Path("./results/trained_models"))
    logs_dir: Path = field(default_factory=lambda: Path("./results/logs"))

    # Random seed
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        """Load configuration from YAML file."""
        with open(path, "r") as f:
            data = yaml.safe_load(f)

        config = cls()

        if "option" in data:
            config.option = OptionConfig(**data["option"])
        if "market" in data:
            config.market = MarketConfig(**data["market"])
        if "env" in data:
            config.env = EnvConfig(**data["env"])
        if "ppo" in data:
            config.ppo = PPOConfig(**data["ppo"])
        if "evaluation" in data:
            config.evaluation = EvaluationConfig(**data["evaluation"])
        if "seed" in data:
            config.seed = data["seed"]

        return config

    def to_yaml(self, path: str) -> None:
        """Save configuration to YAML file."""
        import dataclasses

        def config_to_dict(obj):
            if dataclasses.is_dataclass(obj):
                return {k: config_to_dict(v) for k, v in dataclasses.asdict(obj).items()}
            elif isinstance(obj, Path):
                return str(obj)
            elif isinstance(obj, list):
                return [config_to_dict(v) for v in obj]
            elif isinstance(obj, tuple):
                return list(obj)
            return obj

        data = config_to_dict(self)

        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)


# Global default configuration instance
default_config = Config()
