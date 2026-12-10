"""Hodrick-Prescott and univariate local-level Kalman filtering algorithms."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np


def _validate_1d_finite(series: Iterable[float] | np.ndarray, name: str = "series") -> np.ndarray:
    arr = np.asarray(series, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def hp_filter(
    series: Iterable[float] | np.ndarray,
    lamb: float = 1600.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the exact Hodrick-Prescott trend-cycle decomposition.

    Solves ``(I + lamb * K^T K) trend = y`` where ``K`` is the second-difference
    operator matrix of shape ``(n - 2, n)``, returning ``(trend, cycle)`` with
    ``cycle = y - trend``.
    """
    y = _validate_1d_finite(series, "series")
    if not math.isfinite(lamb) or lamb < 0.0:
        raise ValueError(f"lamb must be finite and non-negative, got {lamb}")

    n = y.size
    if n < 3 or lamb == 0.0:
        trend = y.copy()
        cycle = np.zeros_like(y)
        return trend, cycle

    eye = np.eye(n, dtype=np.float64)
    k_mat = np.zeros((n - 2, n), dtype=np.float64)
    idx = np.arange(n - 2)
    k_mat[idx, idx] = 1.0
    k_mat[idx, idx + 1] = -2.0
    k_mat[idx, idx + 2] = 1.0

    system_matrix = eye + lamb * (k_mat.T @ k_mat)
    trend = np.linalg.solve(system_matrix, y)
    cycle = y - trend
    return trend, cycle


@dataclass(frozen=True)
class KalmanFilterResult:
    """Output arrays and likelihood summary from LocalLevelKalmanFilter."""

    a_pred: np.ndarray
    p_pred: np.ndarray
    a_filt: np.ndarray
    p_filt: np.ndarray
    v: np.ndarray
    f: np.ndarray
    k: np.ndarray
    log_likelihood: float
    concentrated_log_likelihood: float

    @property
    def n_obs(self) -> int:
        return int(self.v.size)

    @property
    def standardized_innovations(self) -> np.ndarray:
        return self.v / np.sqrt(self.f)


class LocalLevelKalmanFilter:
    """Univariate local-level (random walk plus noise) Kalman filter.

    Model specification:
        y_t     = alpha_t + eps_t,   eps_t ~ N(0, obs_var)
        alpha_{t+1} = alpha_t + eta_t, eta_t ~ N(0, state_var)
    """

    def __init__(
        self,
        state_var: float,
        obs_var: float,
        initial_mean: float = 0.0,
        initial_var: float = 1e6,
    ) -> None:
        if not math.isfinite(state_var) or state_var < 0.0:
            raise ValueError(f"state_var must be finite and non-negative, got {state_var}")
        if not math.isfinite(obs_var) or obs_var <= 0.0:
            raise ValueError(f"obs_var must be finite and strictly positive, got {obs_var}")
        if not math.isfinite(initial_mean):
            raise ValueError(f"initial_mean must be finite, got {initial_mean}")
        if not math.isfinite(initial_var) or initial_var < 0.0:
            raise ValueError(f"initial_var must be finite and non-negative, got {initial_var}")

        self.state_var = float(state_var)
        self.obs_var = float(obs_var)
        self.initial_mean = float(initial_mean)
        self.initial_var = float(initial_var)

    def filter(self, series: Iterable[float] | np.ndarray) -> KalmanFilterResult:
        """Run the forward Kalman filter pass over a 1D observation series."""
        y = _validate_1d_finite(series, "series")
        n = y.size

        a_pred = np.empty(n, dtype=np.float64)
        p_pred = np.empty(n, dtype=np.float64)
        a_filt = np.empty(n, dtype=np.float64)
        p_filt = np.empty(n, dtype=np.float64)
        v = np.empty(n, dtype=np.float64)
        f = np.empty(n, dtype=np.float64)
        k = np.empty(n, dtype=np.float64)

        a_curr = self.initial_mean
        p_curr = self.initial_var
        q = self.state_var
        r = self.obs_var
        log_2pi = math.log(2.0 * math.pi)
        log_likelihood = 0.0

        for t in range(n):
            a_pred[t] = a_curr
            p_pred[t] = p_curr

            v_t = float(y[t]) - a_curr
            f_t = p_curr + r
            k_t = p_curr / f_t
            a_filt_t = a_curr + k_t * v_t
            one_minus_k = 1.0 - k_t
            p_filt_t = (one_minus_k * one_minus_k) * p_curr + (k_t * k_t) * r

            v[t] = v_t
            f[t] = f_t
            k[t] = k_t
            a_filt[t] = a_filt_t
            p_filt[t] = p_filt_t

            log_likelihood += -0.5 * (log_2pi + math.log(f_t) + (v_t * v_t) / f_t)

            a_curr = a_filt_t
            p_curr = p_filt_t + q

        quad_mean = float(np.mean((v * v) / f))
        sum_log_f = float(np.sum(np.log(f)))
        if quad_mean > 0.0:
            concentrated_ll = -0.5 * n * (log_2pi + 1.0 + math.log(quad_mean)) - 0.5 * sum_log_f
        else:
            concentrated_ll = float("inf")

        return KalmanFilterResult(
            a_pred=a_pred,
            p_pred=p_pred,
            a_filt=a_filt,
            p_filt=p_filt,
            v=v,
            f=f,
            k=k,
            log_likelihood=float(log_likelihood),
            concentrated_log_likelihood=float(concentrated_ll),
        )
