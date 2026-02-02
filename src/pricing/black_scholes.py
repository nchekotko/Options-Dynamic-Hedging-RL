"""
Black-Scholes Option Pricing Engine.

Provides analytical pricing and Greeks calculation for European options.
Includes vectorized implementations for efficient batch pricing.
"""

import numpy as np
from scipy.stats import norm
from typing import Dict, Literal, Optional, Union
from dataclasses import dataclass


@dataclass
class OptionGreeks:
    """Container for option Greeks."""

    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            "delta": self.delta,
            "gamma": self.gamma,
            "theta": self.theta,
            "vega": self.vega,
            "rho": self.rho,
        }


class BlackScholesEngine:
    """
    Black-Scholes Option Pricing Engine.

    Calculates theoretical prices and Greeks for European options.

    Formulas:
        d1 = (ln(S/K) + (r - q + sigma^2/2) * T) / (sigma * sqrt(T))
        d2 = d1 - sigma * sqrt(T)

        Call: S * exp(-q*T) * N(d1) - K * exp(-r*T) * N(d2)
        Put:  K * exp(-r*T) * N(-d2) - S * exp(-q*T) * N(-d1)
    """

    def __init__(
        self,
        risk_free_rate: float = 0.05,
        dividend_yield: float = 0.0,
    ):
        """
        Initialize the pricing engine.

        Args:
            risk_free_rate: Annual risk-free interest rate
            dividend_yield: Annual continuous dividend yield
        """
        self.r = risk_free_rate
        self.q = dividend_yield

    def _d1_d2(
        self,
        S: Union[float, np.ndarray],
        K: Union[float, np.ndarray],
        T: Union[float, np.ndarray],
        sigma: Union[float, np.ndarray],
    ) -> tuple:
        """
        Calculate d1 and d2 parameters.

        Args:
            S: Spot price
            K: Strike price
            T: Time to expiry (years)
            sigma: Volatility (annual)

        Returns:
            Tuple of (d1, d2)
        """
        # Handle edge case of T = 0
        T = np.maximum(T, 1e-10)

        sqrt_T = np.sqrt(T)
        d1 = (np.log(S / K) + (self.r - self.q + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
        d2 = d1 - sigma * sqrt_T

        return d1, d2

    def price(
        self,
        S: Union[float, np.ndarray],
        K: Union[float, np.ndarray],
        T: Union[float, np.ndarray],
        sigma: Union[float, np.ndarray],
        option_type: Literal["call", "put"] = "call",
    ) -> Union[float, np.ndarray]:
        """
        Calculate option price using Black-Scholes formula.

        Args:
            S: Spot price
            K: Strike price
            T: Time to expiry (years)
            sigma: Volatility (annual)
            option_type: "call" or "put"

        Returns:
            Option price
        """
        d1, d2 = self._d1_d2(S, K, T, sigma)

        discount = np.exp(-self.r * T)
        dividend_discount = np.exp(-self.q * T)

        if option_type == "call":
            price = S * dividend_discount * norm.cdf(d1) - K * discount * norm.cdf(d2)
        else:
            price = K * discount * norm.cdf(-d2) - S * dividend_discount * norm.cdf(-d1)

        return price

    def delta(
        self,
        S: Union[float, np.ndarray],
        K: Union[float, np.ndarray],
        T: Union[float, np.ndarray],
        sigma: Union[float, np.ndarray],
        option_type: Literal["call", "put"] = "call",
    ) -> Union[float, np.ndarray]:
        """
        Calculate option delta.

        Delta = dV/dS (sensitivity to underlying price)

        Args:
            S: Spot price
            K: Strike price
            T: Time to expiry (years)
            sigma: Volatility (annual)
            option_type: "call" or "put"

        Returns:
            Delta value
        """
        d1, _ = self._d1_d2(S, K, T, sigma)
        dividend_discount = np.exp(-self.q * T)

        if option_type == "call":
            return dividend_discount * norm.cdf(d1)
        else:
            return dividend_discount * (norm.cdf(d1) - 1)

    def gamma(
        self,
        S: Union[float, np.ndarray],
        K: Union[float, np.ndarray],
        T: Union[float, np.ndarray],
        sigma: Union[float, np.ndarray],
    ) -> Union[float, np.ndarray]:
        """
        Calculate option gamma.

        Gamma = d^2V/dS^2 (delta's sensitivity to underlying price)
        Same for both calls and puts.

        Args:
            S: Spot price
            K: Strike price
            T: Time to expiry (years)
            sigma: Volatility (annual)

        Returns:
            Gamma value
        """
        T = np.maximum(T, 1e-10)
        d1, _ = self._d1_d2(S, K, T, sigma)
        dividend_discount = np.exp(-self.q * T)

        return dividend_discount * norm.pdf(d1) / (S * sigma * np.sqrt(T))

    def theta(
        self,
        S: Union[float, np.ndarray],
        K: Union[float, np.ndarray],
        T: Union[float, np.ndarray],
        sigma: Union[float, np.ndarray],
        option_type: Literal["call", "put"] = "call",
    ) -> Union[float, np.ndarray]:
        """
        Calculate option theta.

        Theta = -dV/dT (time decay, per year)

        Args:
            S: Spot price
            K: Strike price
            T: Time to expiry (years)
            sigma: Volatility (annual)
            option_type: "call" or "put"

        Returns:
            Theta value (per year, divide by 365 for daily)
        """
        T = np.maximum(T, 1e-10)
        d1, d2 = self._d1_d2(S, K, T, sigma)

        discount = np.exp(-self.r * T)
        dividend_discount = np.exp(-self.q * T)

        # Common term
        first_term = -dividend_discount * S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))

        if option_type == "call":
            second_term = -self.r * K * discount * norm.cdf(d2)
            third_term = self.q * S * dividend_discount * norm.cdf(d1)
        else:
            second_term = self.r * K * discount * norm.cdf(-d2)
            third_term = -self.q * S * dividend_discount * norm.cdf(-d1)

        return first_term + second_term + third_term

    def vega(
        self,
        S: Union[float, np.ndarray],
        K: Union[float, np.ndarray],
        T: Union[float, np.ndarray],
        sigma: Union[float, np.ndarray],
    ) -> Union[float, np.ndarray]:
        """
        Calculate option vega.

        Vega = dV/d(sigma) (sensitivity to volatility)
        Same for both calls and puts.

        Args:
            S: Spot price
            K: Strike price
            T: Time to expiry (years)
            sigma: Volatility (annual)

        Returns:
            Vega value (per 1% vol change, divide by 100)
        """
        T = np.maximum(T, 1e-10)
        d1, _ = self._d1_d2(S, K, T, sigma)
        dividend_discount = np.exp(-self.q * T)

        return S * dividend_discount * norm.pdf(d1) * np.sqrt(T)

    def rho(
        self,
        S: Union[float, np.ndarray],
        K: Union[float, np.ndarray],
        T: Union[float, np.ndarray],
        sigma: Union[float, np.ndarray],
        option_type: Literal["call", "put"] = "call",
    ) -> Union[float, np.ndarray]:
        """
        Calculate option rho.

        Rho = dV/dr (sensitivity to interest rate)

        Args:
            S: Spot price
            K: Strike price
            T: Time to expiry (years)
            sigma: Volatility (annual)
            option_type: "call" or "put"

        Returns:
            Rho value (per 1% rate change, divide by 100)
        """
        T = np.maximum(T, 1e-10)
        _, d2 = self._d1_d2(S, K, T, sigma)
        discount = np.exp(-self.r * T)

        if option_type == "call":
            return K * T * discount * norm.cdf(d2)
        else:
            return -K * T * discount * norm.cdf(-d2)

    def greeks(
        self,
        S: float,
        K: float,
        T: float,
        sigma: float,
        option_type: Literal["call", "put"] = "call",
    ) -> OptionGreeks:
        """
        Calculate all Greeks at once.

        Args:
            S: Spot price
            K: Strike price
            T: Time to expiry (years)
            sigma: Volatility (annual)
            option_type: "call" or "put"

        Returns:
            OptionGreeks dataclass with all values
        """
        return OptionGreeks(
            delta=float(self.delta(S, K, T, sigma, option_type)),
            gamma=float(self.gamma(S, K, T, sigma)),
            theta=float(self.theta(S, K, T, sigma, option_type)),
            vega=float(self.vega(S, K, T, sigma)),
            rho=float(self.rho(S, K, T, sigma, option_type)),
        )

    def implied_volatility(
        self,
        market_price: float,
        S: float,
        K: float,
        T: float,
        option_type: Literal["call", "put"] = "call",
        initial_guess: float = 0.20,
        max_iterations: int = 100,
        tolerance: float = 1e-6,
    ) -> float:
        """
        Calculate implied volatility using Newton-Raphson method.

        Args:
            market_price: Observed market price
            S: Spot price
            K: Strike price
            T: Time to expiry (years)
            option_type: "call" or "put"
            initial_guess: Starting volatility guess
            max_iterations: Maximum iterations
            tolerance: Convergence tolerance

        Returns:
            Implied volatility
        """
        sigma = initial_guess

        for _ in range(max_iterations):
            price = self.price(S, K, T, sigma, option_type)
            vega = self.vega(S, K, T, sigma)

            # Avoid division by zero
            if abs(vega) < 1e-10:
                break

            diff = price - market_price

            if abs(diff) < tolerance:
                break

            sigma = sigma - diff / vega

            # Keep sigma in reasonable bounds
            sigma = max(0.01, min(5.0, sigma))

        return sigma

    def put_call_parity(
        self,
        call_price: float,
        S: float,
        K: float,
        T: float,
    ) -> float:
        """
        Calculate put price from call price using put-call parity.

        Put-Call Parity: C - P = S*exp(-q*T) - K*exp(-r*T)

        Args:
            call_price: Call option price
            S: Spot price
            K: Strike price
            T: Time to expiry (years)

        Returns:
            Put option price
        """
        discount = np.exp(-self.r * T)
        dividend_discount = np.exp(-self.q * T)

        return call_price - S * dividend_discount + K * discount


def create_option_portfolio(
    engine: BlackScholesEngine,
    S: float,
    options: list[Dict],
) -> Dict:
    """
    Calculate portfolio-level Greeks and values.

    Args:
        engine: BlackScholesEngine instance
        S: Current spot price
        options: List of option dicts with keys:
            - strike: Strike price
            - T: Time to expiry
            - sigma: Implied volatility
            - option_type: "call" or "put"
            - position: Number of contracts (negative for short)

    Returns:
        Dictionary with portfolio values and Greeks
    """
    total_value = 0.0
    total_delta = 0.0
    total_gamma = 0.0
    total_theta = 0.0
    total_vega = 0.0

    for opt in options:
        K = opt["strike"]
        T = opt["T"]
        sigma = opt["sigma"]
        opt_type = opt["option_type"]
        position = opt["position"]

        price = engine.price(S, K, T, sigma, opt_type)
        greeks = engine.greeks(S, K, T, sigma, opt_type)

        total_value += price * position
        total_delta += greeks.delta * position
        total_gamma += greeks.gamma * position
        total_theta += greeks.theta * position
        total_vega += greeks.vega * position

    return {
        "value": total_value,
        "delta": total_delta,
        "gamma": total_gamma,
        "theta": total_theta,
        "vega": total_vega,
    }
