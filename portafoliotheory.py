"""Portfolio return and risk calculations for a long-only portfolio.

Use simple periodic returns and constant weights (periodic rebalancing).
"""

import numpy as np
import pandas as pd

from maths import covariance_matrix, expected_return


def _validate_inputs(returns, weights):
    """Validate the data and align weights with the asset columns."""
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("Returns must be a pandas DataFrame")
    if returns.empty or not returns.columns.is_unique:
        raise ValueError("Returns must contain assets with unique names")
    if not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("Returns must not contain NaN or infinite values")

    if not isinstance(weights, pd.Series):
        raise TypeError("Weights must be a pandas Series")
    if not weights.index.is_unique:
        raise ValueError("Asset weights must have unique names")
    if set(weights.index) != set(returns.columns):
        raise ValueError("Weights must match the assets in returns")

    weights = weights.reindex(returns.columns).astype(float)

    if not np.isfinite(weights.to_numpy()).all():
        raise ValueError("Weights must be finite")
    if (weights < 0).any():
        raise ValueError("Negative weights are not allowed")
    if not np.isclose(weights.sum(), 1.0, rtol=0, atol=1e-8):
        raise ValueError("Weights must sum to 1")

    return weights


def portfolio_returns(returns, weights):
    """Return the portfolio return series: R_p = R @ w."""
    weights = _validate_inputs(returns, weights)
    return (returns @ weights).rename("Portfolio")


def portfolio_expected_return(returns, weights):
    """Estimate the mean portfolio return per period: E[R_p]."""
    r_p = portfolio_returns(returns, weights)
    return expected_return(r_p)


def portfolio_variance(returns, weights):
    """Estimate sample portfolio variance: w.T @ Sigma @ w."""
    weights = _validate_inputs(returns, weights)
    sigma = covariance_matrix(returns)
    w = weights.to_numpy()
    return float(w.T @ sigma.to_numpy() @ w)


def portfolio_volatility(returns, weights):
    """Estimate portfolio volatility per period: sqrt(variance)."""
    var_p = portfolio_variance(returns, weights)
    return np.sqrt(max(var_p, 0.0))


def portfolio_annualized_volatility(returns, weights, periods=252):
    """Annualize volatility assuming stable variance and no autocorrelation."""
    if not np.isfinite(periods) or periods <= 0:
        raise ValueError("Periods must be positive and finite")
    sigma_p = portfolio_volatility(returns, weights)
    return sigma_p * np.sqrt(periods)