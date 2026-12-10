"""Econometric diagnostics and JSON payload assembly for the workbench."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable

import numpy as np

from neutral_rate.filters import KalmanFilterResult, LocalLevelKalmanFilter, hp_filter
from neutral_rate.synthetic import MacroSeries


@dataclass(frozen=True)
class LjungBoxResult:
    """Result of a Ljung-Box portmanteau autocorrelation test."""

    statistic: float
    lags: int
    p_value: float


def _as_1d(values: Iterable[float] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def rmse(actual: Iterable[float] | np.ndarray, estimated: Iterable[float] | np.ndarray) -> float:
    """Compute root mean squared error between actual and estimated arrays."""
    y = _as_1d(actual, "actual")
    y_hat = _as_1d(estimated, "estimated")
    if y.shape != y_hat.shape:
        raise ValueError(f"Shape mismatch: {y.shape} vs {y_hat.shape}")
    return float(np.sqrt(np.mean((y - y_hat) ** 2)))


def mae(actual: Iterable[float] | np.ndarray, estimated: Iterable[float] | np.ndarray) -> float:
    """Compute mean absolute error between actual and estimated arrays."""
    y = _as_1d(actual, "actual")
    y_hat = _as_1d(estimated, "estimated")
    if y.shape != y_hat.shape:
        raise ValueError(f"Shape mismatch: {y.shape} vs {y_hat.shape}")
    return float(np.mean(np.abs(y - y_hat)))


def lag1_autocorrelation(series: Iterable[float] | np.ndarray) -> float:
    """Compute sample lag-1 autocorrelation of a 1D series."""
    x = _as_1d(series, "series")
    if x.size < 2:
        return 0.0
    centered = x - np.mean(x)
    denom = float(np.dot(centered, centered))
    if denom == 0.0:
        return 0.0
    num = float(np.dot(centered[1:], centered[:-1]))
    return num / denom


def _chi2_survival(x: float, df: int) -> float:
    """Upper-tail survival probability P(Chi2(df) >= x) using incomplete gamma."""
    if x <= 0.0:
        return 1.0
    a = 0.5 * df
    z = 0.5 * x
    if z < a + 1.0:
        # Series representation for regularized lower incomplete gamma P(a, z).
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(200):
            ap += 1.0
            term *= z / ap
            total += term
            if abs(term) <= abs(total) * 1e-14:
                break
        p_val = total * math.exp(-z + a * math.log(z) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - p_val))

    # Lentz continued fraction for regularized upper incomplete gamma Q(a, z).
    tiny = 1e-300
    b = z + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b if b != 0.0 else 1.0 / tiny
    h = d
    for i in range(1, 201):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1e-14:
            break
    q_val = h * math.exp(-z + a * math.log(z) - math.lgamma(a))
    return max(0.0, min(1.0, q_val))


def ljung_box_q(
    residuals: Iterable[float] | np.ndarray,
    lags: int = 8,
) -> LjungBoxResult:
    """Compute the Ljung-Box Q portmanteau statistic and chi-squared p-value."""
    x = _as_1d(residuals, "residuals")
    n = x.size
    if lags < 1:
        raise ValueError(f"lags must be >= 1, got {lags}")
    effective_lags = min(lags, n - 1)
    if effective_lags < 1:
        return LjungBoxResult(statistic=0.0, lags=0, p_value=1.0)

    centered = x - np.mean(x)
    denom = float(np.dot(centered, centered))
    if denom == 0.0:
        return LjungBoxResult(statistic=0.0, lags=effective_lags, p_value=1.0)

    q_sum = 0.0
    for k in range(1, effective_lags + 1):
        rho_k = float(np.dot(centered[k:], centered[:-k])) / denom
        q_sum += (rho_k * rho_k) / (n - k)

    q_stat = float(n * (n + 2) * q_sum)
    p_value = _chi2_survival(q_stat, effective_lags)
    return LjungBoxResult(statistic=q_stat, lags=effective_lags, p_value=float(p_value))


def compute_diagnostics(
    series: MacroSeries,
    hp_cycle: np.ndarray,
    kf_result: KalmanFilterResult,
    *,
    lags: int = 8,
) -> dict[str, Any]:
    """Compute econometric accuracy and innovation diagnostics against ground truth."""
    real_rate = series.real_rate
    true_r_star = series.true_r_star
    true_gap = series.true_output_gap

    # Exclude the diffuse initialization step t=0 from raw innovation moments.
    post_init_innov = kf_result.v[1:] if kf_result.n_obs > 1 else kf_result.v
    lb = ljung_box_q(post_init_innov, lags=lags)
    real_rate_gap = real_rate - kf_result.a_filt

    return {
        "r_star_rmse": rmse(true_r_star, kf_result.a_filt),
        "r_star_mae": mae(true_r_star, kf_result.a_filt),
        "output_gap_rmse": rmse(true_gap, hp_cycle),
        "output_gap_mae": mae(true_gap, hp_cycle),
        "log_likelihood": kf_result.log_likelihood,
        "concentrated_log_likelihood": kf_result.concentrated_log_likelihood,
        "innovation_mean": float(np.mean(post_init_innov)),
        "innovation_std": float(np.std(post_init_innov, ddof=1)) if post_init_innov.size > 1 else 0.0,
        "innovation_lag1_autocorr": lag1_autocorrelation(post_init_innov),
        "ljung_box_q": lb.statistic,
        "ljung_box_lags": lb.lags,
        "ljung_box_p_value": lb.p_value,
        "mean_real_rate_gap": float(np.mean(real_rate_gap)),
    }


def build_estimate_payload(
    series: MacroSeries,
    *,
    lamb: float = 1600.0,
    q: float = 0.04,
    r: float = 0.35,
) -> dict[str, Any]:
    """Run HP + local-level Kalman filter on a MacroSeries and build JSON output."""
    hp_trend, hp_cycle = hp_filter(series.log_gdp, lamb=lamb)
    kf = LocalLevelKalmanFilter(state_var=q, obs_var=r)
    kf_result = kf.filter(series.real_rate)

    filt_std = np.sqrt(kf_result.p_filt)
    innov_band = 1.96 * np.sqrt(kf_result.f)
    real_rate_gap = series.real_rate - kf_result.a_filt
    diagnostics = compute_diagnostics(series, hp_cycle, kf_result)

    return {
        "params": {
            "lamb": float(lamb),
            "q": float(q),
            "r": float(r),
            "seed": series.metadata.get("seed"),
            "n_quarters": len(series),
        },
        "quarters": series.quarters,
        "series": {
            "log_gdp": [float(x) for x in series.log_gdp],
            "core_inflation": [float(x) for x in series.core_inflation],
            "nominal_rate": [float(x) for x in series.nominal_rate],
            "real_rate": [float(x) for x in series.real_rate],
            "true_r_star": [float(x) for x in series.true_r_star],
            "true_y_star": [float(x) for x in series.true_y_star],
            "true_output_gap": [float(x) for x in series.true_output_gap],
            "hp_trend": [float(x) for x in hp_trend],
            "hp_cycle": [float(x) for x in hp_cycle],
            "filtered_r_star": [float(x) for x in kf_result.a_filt],
            "filtered_r_star_std": [float(x) for x in filt_std],
            "filtered_r_star_upper": [float(x) for x in (kf_result.a_filt + 1.96 * filt_std)],
            "filtered_r_star_lower": [float(x) for x in (kf_result.a_filt - 1.96 * filt_std)],
            "innovations": [float(x) for x in kf_result.v],
            "innovation_band": [float(x) for x in innov_band],
            "real_rate_gap": [float(x) for x in real_rate_gap],
        },
        "diagnostics": diagnostics,
    }
