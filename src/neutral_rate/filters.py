"""Hodrick-Prescott, univariate local-level, and local-linear-trend Kalman filtering,
Rauch-Tung-Striebel smoothing, and profile log-likelihood MLE optimization."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Iterable

import numpy as np
from scipy.optimize import minimize

_Z_95 = 1.96
_LOG_2PI = math.log(2.0 * math.pi)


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
    y_mean = float(np.mean(y))
    trend = np.linalg.solve(system_matrix, y - y_mean) + y_mean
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

    @property
    def filt_std(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.p_filt, 0.0))

    @property
    def filt_lower_95(self) -> np.ndarray:
        return self.a_filt - _Z_95 * self.filt_std

    @property
    def filt_upper_95(self) -> np.ndarray:
        return self.a_filt + _Z_95 * self.filt_std


@dataclass(frozen=True)
class RTSSmootherResult:
    """Output arrays from Rauch-Tung-Striebel backward smoothing."""

    a_smooth: np.ndarray
    p_smooth: np.ndarray
    smoothing_gains: np.ndarray
    filter_result: KalmanFilterResult

    @property
    def n_obs(self) -> int:
        return int(self.a_smooth.size)

    @property
    def a_filt(self) -> np.ndarray:
        return self.filter_result.a_filt

    @property
    def p_filt(self) -> np.ndarray:
        return self.filter_result.p_filt

    @property
    def filt_std(self) -> np.ndarray:
        return self.filter_result.filt_std

    @property
    def filt_lower_95(self) -> np.ndarray:
        return self.filter_result.filt_lower_95

    @property
    def filt_upper_95(self) -> np.ndarray:
        return self.filter_result.filt_upper_95

    @property
    def smooth_std(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.p_smooth, 0.0))

    @property
    def smooth_lower_95(self) -> np.ndarray:
        return self.a_smooth - _Z_95 * self.smooth_std

    @property
    def smooth_upper_95(self) -> np.ndarray:
        return self.a_smooth + _Z_95 * self.smooth_std

    @property
    def log_likelihood(self) -> float:
        return self.filter_result.log_likelihood

    @property
    def concentrated_log_likelihood(self) -> float:
        return self.filter_result.concentrated_log_likelihood


def rts_smooth(kf_result: KalmanFilterResult) -> RTSSmootherResult:
    """Run the Rauch-Tung-Striebel backward smoother on a local-level Kalman filter result."""
    n = kf_result.n_obs
    a_smooth = np.empty(n, dtype=np.float64)
    p_smooth = np.empty(n, dtype=np.float64)
    gains = np.empty(max(n - 1, 0), dtype=np.float64)

    a_smooth[n - 1] = kf_result.a_filt[n - 1]
    p_smooth[n - 1] = max(0.0, float(kf_result.p_filt[n - 1]))

    for t in range(n - 2, -1, -1):
        p_pred_next = float(kf_result.p_pred[t + 1])
        p_filt_t = float(kf_result.p_filt[t])
        gain_t = p_filt_t / p_pred_next if p_pred_next > 0.0 else 0.0
        gains[t] = gain_t

        a_smooth[t] = float(kf_result.a_filt[t]) + gain_t * (
            a_smooth[t + 1] - float(kf_result.a_pred[t + 1])
        )
        p_t = p_filt_t + (gain_t * gain_t) * (p_smooth[t + 1] - p_pred_next)
        p_smooth[t] = max(0.0, p_t)

    return RTSSmootherResult(
        a_smooth=a_smooth,
        p_smooth=p_smooth,
        smoothing_gains=gains,
        filter_result=kf_result,
    )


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

    def smooth(
        self,
        series_or_result: Iterable[float] | np.ndarray | KalmanFilterResult,
    ) -> RTSSmootherResult:
        """Run forward Kalman filter (if needed) and RTS backward smoother."""
        if isinstance(series_or_result, KalmanFilterResult):
            return rts_smooth(series_or_result)
        return rts_smooth(self.filter(series_or_result))


class _LLTFilterBandsMixin:
    """Shared filtered level and drift properties with 95% confidence bands."""

    a_filt: np.ndarray
    p_filt: np.ndarray
    v: np.ndarray
    f: np.ndarray

    @property
    def n_obs(self) -> int:
        return int(self.v.size)

    @property
    def standardized_innovations(self) -> np.ndarray:
        return self.v / np.sqrt(self.f)

    @property
    def level_filt(self) -> np.ndarray:
        return self.a_filt[:, 0]

    @property
    def level_filt_std(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.p_filt[:, 0, 0], 0.0))

    @property
    def level_filt_lower_95(self) -> np.ndarray:
        return self.level_filt - _Z_95 * self.level_filt_std

    @property
    def level_filt_upper_95(self) -> np.ndarray:
        return self.level_filt + _Z_95 * self.level_filt_std

    @property
    def drift_filt(self) -> np.ndarray:
        return self.a_filt[:, 1]

    @property
    def drift_filt_std(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.p_filt[:, 1, 1], 0.0))

    @property
    def drift_filt_lower_95(self) -> np.ndarray:
        return self.drift_filt - _Z_95 * self.drift_filt_std

    @property
    def drift_filt_upper_95(self) -> np.ndarray:
        return self.drift_filt + _Z_95 * self.drift_filt_std


@dataclass(frozen=True)
class LocalLinearTrendFilterResult(_LLTFilterBandsMixin):
    """Forward Kalman filter output from LocalLinearTrendKalmanFilter."""

    a_pred: np.ndarray
    p_pred: np.ndarray
    a_filt: np.ndarray
    p_filt: np.ndarray
    v: np.ndarray
    f: np.ndarray
    k: np.ndarray
    log_likelihood: float
    concentrated_log_likelihood: float


@dataclass(frozen=True)
class LocalLinearTrendResult(_LLTFilterBandsMixin):
    """Combined filtered and RTS-smoothed output from LocalLinearTrendKalmanFilter."""

    a_pred: np.ndarray
    p_pred: np.ndarray
    a_filt: np.ndarray
    p_filt: np.ndarray
    v: np.ndarray
    f: np.ndarray
    k: np.ndarray
    a_smooth: np.ndarray
    p_smooth: np.ndarray
    smoothing_gains: np.ndarray
    log_likelihood: float
    concentrated_log_likelihood: float

    @property
    def level_smooth(self) -> np.ndarray:
        return self.a_smooth[:, 0]

    @property
    def level_smooth_std(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.p_smooth[:, 0, 0], 0.0))

    @property
    def level_smooth_lower_95(self) -> np.ndarray:
        return self.level_smooth - _Z_95 * self.level_smooth_std

    @property
    def level_smooth_upper_95(self) -> np.ndarray:
        return self.level_smooth + _Z_95 * self.level_smooth_std

    @property
    def drift_smooth(self) -> np.ndarray:
        return self.a_smooth[:, 1]

    @property
    def drift_smooth_std(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.p_smooth[:, 1, 1], 0.0))

    @property
    def drift_smooth_lower_95(self) -> np.ndarray:
        return self.drift_smooth - _Z_95 * self.drift_smooth_std

    @property
    def drift_smooth_upper_95(self) -> np.ndarray:
        return self.drift_smooth + _Z_95 * self.drift_smooth_std


class LocalLinearTrendKalmanFilter:
    """Local linear trend (level plus time-varying drift) Kalman filter and RTS smoother.

    Model specification:
        y_t         = mu_t + eps_t,        eps_t  ~ N(0, obs_var)
        mu_{t+1}    = mu_t + nu_t + eta_t, eta_t  ~ N(0, level_var)
        nu_{t+1}    = nu_t + zeta_t,       zeta_t ~ N(0, drift_var)
    """

    _T_MAT = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    _Z_VEC = np.array([1.0, 0.0], dtype=np.float64)
    _EYE2 = np.eye(2, dtype=np.float64)

    def __init__(
        self,
        level_var: float,
        drift_var: float,
        obs_var: float,
        initial_mean: Iterable[float] | np.ndarray = (0.0, 0.0),
        initial_var: float | np.ndarray = 1e6,
    ) -> None:
        if not math.isfinite(level_var) or level_var < 0.0:
            raise ValueError(f"level_var must be finite and non-negative, got {level_var}")
        if not math.isfinite(drift_var) or drift_var < 0.0:
            raise ValueError(f"drift_var must be finite and non-negative, got {drift_var}")
        if not math.isfinite(obs_var) or obs_var <= 0.0:
            raise ValueError(f"obs_var must be finite and strictly positive, got {obs_var}")

        mean_arr = np.asarray(list(initial_mean), dtype=np.float64)
        if mean_arr.shape != (2,) or not np.all(np.isfinite(mean_arr)):
            raise ValueError(f"initial_mean must be a finite 2-element sequence, got {initial_mean}")

        if isinstance(initial_var, (int, float)):
            if not math.isfinite(initial_var) or initial_var < 0.0:
                raise ValueError(f"initial_var must be finite and non-negative, got {initial_var}")
            var_mat = float(initial_var) * np.eye(2, dtype=np.float64)
        else:
            var_mat = np.asarray(initial_var, dtype=np.float64)
            if var_mat.shape != (2, 2) or not np.all(np.isfinite(var_mat)):
                raise ValueError("initial_var array must be finite with shape (2, 2)")
            var_mat = 0.5 * (var_mat + var_mat.T)
            if var_mat[0, 0] < 0.0 or var_mat[1, 1] < 0.0:
                raise ValueError("initial_var diagonal entries must be non-negative")

        self.level_var = float(level_var)
        self.drift_var = float(drift_var)
        self.obs_var = float(obs_var)
        self.initial_mean = mean_arr
        self.initial_var = var_mat

    def filter(self, series: Iterable[float] | np.ndarray) -> LocalLinearTrendFilterResult:
        """Run the forward Kalman filter pass for the local linear trend model."""
        y = _validate_1d_finite(series, "series")
        n = y.size

        a_pred = np.empty((n, 2), dtype=np.float64)
        p_pred = np.empty((n, 2, 2), dtype=np.float64)
        a_filt = np.empty((n, 2), dtype=np.float64)
        p_filt = np.empty((n, 2, 2), dtype=np.float64)
        v = np.empty(n, dtype=np.float64)
        f = np.empty(n, dtype=np.float64)
        k = np.empty((n, 2), dtype=np.float64)

        a_curr = self.initial_mean.copy()
        p_curr = self.initial_var.copy()
        r = self.obs_var
        q_mat = np.diag([self.level_var, self.drift_var])
        t_mat = self._T_MAT
        z_vec = self._Z_VEC
        eye2 = self._EYE2
        log_likelihood = 0.0

        for t in range(n):
            a_pred[t] = a_curr
            p_pred[t] = p_curr

            v_t = float(y[t]) - float(a_curr[0])
            f_t = float(p_curr[0, 0]) + r
            k_t = p_curr[:, 0] / f_t
            a_filt_t = a_curr + k_t * v_t
            i_kz = eye2 - np.outer(k_t, z_vec)
            p_filt_t = i_kz @ p_curr @ i_kz.T + r * np.outer(k_t, k_t)
            p_filt_t = 0.5 * (p_filt_t + p_filt_t.T)

            v[t] = v_t
            f[t] = f_t
            k[t] = k_t
            a_filt[t] = a_filt_t
            p_filt[t] = p_filt_t

            log_likelihood += -0.5 * (_LOG_2PI + math.log(f_t) + (v_t * v_t) / f_t)

            a_curr = t_mat @ a_filt_t
            p_curr = t_mat @ p_filt_t @ t_mat.T + q_mat
            p_curr = 0.5 * (p_curr + p_curr.T)

        quad_mean = float(np.mean((v * v) / f))
        sum_log_f = float(np.sum(np.log(f)))
        if quad_mean > 0.0:
            concentrated_ll = -0.5 * n * (_LOG_2PI + 1.0 + math.log(quad_mean)) - 0.5 * sum_log_f
        else:
            concentrated_ll = float("inf")

        return LocalLinearTrendFilterResult(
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

    def smooth(
        self,
        series_or_result: Iterable[float] | np.ndarray | LocalLinearTrendFilterResult,
    ) -> LocalLinearTrendResult:
        """Run forward Kalman filtering (if needed) and RTS backward smoothing."""
        if isinstance(series_or_result, LocalLinearTrendFilterResult):
            f_res = series_or_result
        else:
            f_res = self.filter(series_or_result)

        n = f_res.n_obs
        a_smooth = np.empty((n, 2), dtype=np.float64)
        p_smooth = np.empty((n, 2, 2), dtype=np.float64)
        gains = np.empty((max(n - 1, 0), 2, 2), dtype=np.float64)

        a_smooth[n - 1] = f_res.a_filt[n - 1]
        p_last = 0.5 * (f_res.p_filt[n - 1] + f_res.p_filt[n - 1].T)
        p_last[0, 0] = max(0.0, float(p_last[0, 0]))
        p_last[1, 1] = max(0.0, float(p_last[1, 1]))
        p_smooth[n - 1] = p_last

        t_mat = self._T_MAT
        for t in range(n - 2, -1, -1):
            p_pred_next = f_res.p_pred[t + 1]
            rhs = t_mat @ f_res.p_filt[t]
            det = float(p_pred_next[0, 0] * p_pred_next[1, 1] - p_pred_next[0, 1] * p_pred_next[1, 0])
            trace = float(p_pred_next[0, 0] + p_pred_next[1, 1])
            if abs(det) > 1e-18 * (trace * trace + 1e-30):
                l_t = np.linalg.solve(p_pred_next, rhs).T
            else:
                l_t = (np.linalg.pinv(p_pred_next, rcond=1e-12) @ rhs).T

            gains[t] = l_t
            a_smooth[t] = f_res.a_filt[t] + l_t @ (a_smooth[t + 1] - f_res.a_pred[t + 1])
            p_s = f_res.p_filt[t] + l_t @ (p_smooth[t + 1] - p_pred_next) @ l_t.T
            p_s = 0.5 * (p_s + p_s.T)
            p_s[0, 0] = max(0.0, float(p_s[0, 0]))
            p_s[1, 1] = max(0.0, float(p_s[1, 1]))
            p_smooth[t] = p_s

        return LocalLinearTrendResult(
            a_pred=f_res.a_pred,
            p_pred=f_res.p_pred,
            a_filt=f_res.a_filt,
            p_filt=f_res.p_filt,
            v=f_res.v,
            f=f_res.f,
            k=f_res.k,
            a_smooth=a_smooth,
            p_smooth=p_smooth,
            smoothing_gains=gains,
            log_likelihood=f_res.log_likelihood,
            concentrated_log_likelihood=f_res.concentrated_log_likelihood,
        )

    def filter_and_smooth(self, series: Iterable[float] | np.ndarray) -> LocalLinearTrendResult:
        """Alias for smooth(series) returning both filtered and RTS-smoothed states."""
        return self.smooth(series)


@dataclass(frozen=True)
class LocalLevelMLEResult:
    """Profile MLE parameter and smoothed state result for LocalLevelKalmanFilter."""

    state_var: float
    obs_var: float
    signal_to_noise: float
    log_likelihood: float
    profile_log_likelihood: float
    concentrated_log_likelihood: float
    smoother_result: RTSSmootherResult
    n_evals: int
    converged: bool


@dataclass(frozen=True)
class LocalLinearTrendMLEResult:
    """Profile MLE parameter and smoothed state result for LocalLinearTrendKalmanFilter."""

    level_var: float
    drift_var: float
    obs_var: float
    log_likelihood: float
    profile_log_likelihood: float
    concentrated_log_likelihood: float
    result: LocalLinearTrendResult
    n_evals: int
    converged: bool


def _profile_sigma2_and_ll(
    v: np.ndarray,
    f_unit: np.ndarray,
    skip_diffuse: int,
) -> tuple[float, float]:
    """Compute concentrated observation variance and post-diffuse profile log-likelihood."""
    d = skip_diffuse if v.size > skip_diffuse else 0
    v_eff = v[d:]
    f_eff = f_unit[d:]
    m = v_eff.size
    quad_mean = float(np.mean((v_eff * v_eff) / f_eff))
    sum_log_f = float(np.sum(np.log(f_eff)))
    if quad_mean <= 0.0:
        r_hat = 1e-12
        profile_ll = -0.5 * m * (_LOG_2PI + 1.0 + math.log(r_hat)) - 0.5 * sum_log_f
        return r_hat, float(profile_ll)
    profile_ll = -0.5 * m * (_LOG_2PI + 1.0 + math.log(quad_mean)) - 0.5 * sum_log_f
    return float(quad_mean), float(profile_ll)


def _grid_nelder_mead_maximize(
    eval_ll: Callable[[np.ndarray], float],
    grid_points: list[np.ndarray],
    bounds: list[tuple[float, float]],
    *,
    maxiter: int = 400,
) -> tuple[np.ndarray, float, int, bool]:
    """Evaluate a coarse parameter grid then refine with Nelder-Mead simplex search."""
    best_pt = grid_points[0]
    best_ll = -float("inf")
    n_evals = 0

    for pt in grid_points:
        val = eval_ll(pt)
        n_evals += 1
        if val > best_ll:
            best_ll = val
            best_pt = pt

    lows = np.array([b[0] for b in bounds], dtype=np.float64)
    highs = np.array([b[1] for b in bounds], dtype=np.float64)

    def neg_objective(theta: np.ndarray) -> float:
        arr = np.asarray(theta, dtype=np.float64)
        if np.any(arr < lows) or np.any(arr > highs):
            violation = float(
                np.sum(np.maximum(0.0, lows - arr) ** 2 + np.maximum(0.0, arr - highs) ** 2)
            )
            return 1e18 + 1e6 * violation
        return -eval_ll(arr)

    opt = minimize(
        neg_objective,
        best_pt,
        method="Nelder-Mead",
        options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": maxiter},
    )
    n_evals += int(getattr(opt, "nfev", 0))

    opt_pt = np.clip(np.asarray(opt.x, dtype=np.float64), lows, highs)
    opt_ll = eval_ll(opt_pt)
    n_evals += 1

    if opt_ll >= best_ll:
        return opt_pt, float(opt_ll), n_evals, bool(opt.success)
    return best_pt, float(best_ll), n_evals, bool(opt.success)


def optimize_local_level_mle(
    series: Iterable[float] | np.ndarray,
    *,
    initial_mean: float = 0.0,
    initial_var: float = 1e6,
    log_snr_bounds: tuple[float, float] = (-14.0, 8.0),
    grid_size: int = 29,
) -> LocalLevelMLEResult:
    """Estimate local-level variances (q, r) by grid search + Nelder-Mead profile MLE."""
    y = _validate_1d_finite(series, "series")
    if y.size < 2:
        raise ValueError("optimize_local_level_mle requires at least 2 observations")
    if grid_size < 2:
        raise ValueError(f"grid_size must be >= 2, got {grid_size}")

    def eval_profile_ll(theta: np.ndarray) -> float:
        q_tilde = math.exp(float(theta[0]))
        unit_res = LocalLevelKalmanFilter(
            state_var=q_tilde,
            obs_var=1.0,
            initial_mean=initial_mean,
            initial_var=initial_var,
        ).filter(y)
        _, prof_ll = _profile_sigma2_and_ll(unit_res.v, unit_res.f, skip_diffuse=1)
        return prof_ll

    grid = [
        np.array([val], dtype=np.float64)
        for val in np.linspace(log_snr_bounds[0], log_snr_bounds[1], grid_size)
    ]
    opt_theta, profile_ll, n_evals, converged = _grid_nelder_mead_maximize(
        eval_profile_ll,
        grid,
        [log_snr_bounds],
    )

    q_tilde_star = math.exp(float(opt_theta[0]))
    unit_star = LocalLevelKalmanFilter(
        state_var=q_tilde_star,
        obs_var=1.0,
        initial_mean=initial_mean,
        initial_var=initial_var,
    ).filter(y)
    r_hat, _ = _profile_sigma2_and_ll(unit_star.v, unit_star.f, skip_diffuse=1)
    r_hat = max(r_hat, 1e-10)
    q_hat = q_tilde_star * r_hat

    fitted_kf = LocalLevelKalmanFilter(
        state_var=q_hat,
        obs_var=r_hat,
        initial_mean=initial_mean,
        initial_var=initial_var,
    )
    smoother_res = fitted_kf.smooth(y)

    return LocalLevelMLEResult(
        state_var=float(q_hat),
        obs_var=float(r_hat),
        signal_to_noise=float(q_tilde_star),
        log_likelihood=smoother_res.log_likelihood,
        profile_log_likelihood=float(profile_ll),
        concentrated_log_likelihood=smoother_res.concentrated_log_likelihood,
        smoother_result=smoother_res,
        n_evals=n_evals,
        converged=converged,
    )


def optimize_llt_mle(
    series: Iterable[float] | np.ndarray,
    *,
    initial_mean: Iterable[float] | np.ndarray = (0.0, 0.0),
    initial_var: float | np.ndarray = 1e6,
    log_level_bounds: tuple[float, float] = (-14.0, 6.0),
    log_drift_bounds: tuple[float, float] = (-16.0, 4.0),
    grid_size: int = 9,
) -> LocalLinearTrendMLEResult:
    """Estimate local-linear-trend variances by grid search + Nelder-Mead profile MLE."""
    y = _validate_1d_finite(series, "series")
    if y.size < 3:
        raise ValueError("optimize_llt_mle requires at least 3 observations")
    if grid_size < 2:
        raise ValueError(f"grid_size must be >= 2, got {grid_size}")

    def eval_profile_ll(theta: np.ndarray) -> float:
        q_level_tilde = math.exp(float(theta[0]))
        q_drift_tilde = math.exp(float(theta[1]))
        unit_res = LocalLinearTrendKalmanFilter(
            level_var=q_level_tilde,
            drift_var=q_drift_tilde,
            obs_var=1.0,
            initial_mean=initial_mean,
            initial_var=initial_var,
        ).filter(y)
        _, prof_ll = _profile_sigma2_and_ll(unit_res.v, unit_res.f, skip_diffuse=2)
        return prof_ll

    level_vals = np.linspace(log_level_bounds[0], log_level_bounds[1], grid_size)
    drift_vals = np.linspace(log_drift_bounds[0], log_drift_bounds[1], grid_size)
    grid = [
        np.array([lv, dv], dtype=np.float64)
        for lv in level_vals
        for dv in drift_vals
    ]
    opt_theta, profile_ll, n_evals, converged = _grid_nelder_mead_maximize(
        eval_profile_ll,
        grid,
        [log_level_bounds, log_drift_bounds],
        maxiter=500,
    )

    q_level_tilde_star = math.exp(float(opt_theta[0]))
    q_drift_tilde_star = math.exp(float(opt_theta[1]))
    unit_star = LocalLinearTrendKalmanFilter(
        level_var=q_level_tilde_star,
        drift_var=q_drift_tilde_star,
        obs_var=1.0,
        initial_mean=initial_mean,
        initial_var=initial_var,
    ).filter(y)
    r_hat, _ = _profile_sigma2_and_ll(unit_star.v, unit_star.f, skip_diffuse=2)
    r_hat = max(r_hat, 1e-10)
    q_level_hat = q_level_tilde_star * r_hat
    q_drift_hat = q_drift_tilde_star * r_hat

    fitted_llt = LocalLinearTrendKalmanFilter(
        level_var=q_level_hat,
        drift_var=q_drift_hat,
        obs_var=r_hat,
        initial_mean=initial_mean,
        initial_var=initial_var,
    )
    llt_res = fitted_llt.smooth(y)

    return LocalLinearTrendMLEResult(
        level_var=float(q_level_hat),
        drift_var=float(q_drift_hat),
        obs_var=float(r_hat),
        log_likelihood=llt_res.log_likelihood,
        profile_log_likelihood=float(profile_ll),
        concentrated_log_likelihood=llt_res.concentrated_log_likelihood,
        result=llt_res,
        n_evals=n_evals,
        converged=converged,
    )
