"""Econometric diagnostics and JSON payload assembly for the workbench."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import io
import math
from typing import Any, Iterable

import numpy as np

from neutral_rate.filters import (
    KalmanFilterResult,
    LocalLevelKalmanFilter,
    LocalLevelMLEResult,
    LocalLinearTrendMLEResult,
    RTSSmootherResult,
    hp_filter,
    optimize_llt_mle,
    optimize_local_level_mle,
)
from neutral_rate.synthetic import MacroSeries


@dataclass(frozen=True)
class LjungBoxResult:
    """Result of a Ljung-Box portmanteau autocorrelation test."""

    statistic: float
    lags: int
    p_value: float


@dataclass(frozen=True)
class JarqueBeraResult:
    """Result of a Jarque-Bera normality test."""

    statistic: float
    p_value: float
    skewness: float
    kurtosis: float
    excess_kurtosis: float


@dataclass(frozen=True)
class TaylorRuleResult:
    """Taylor-rule policy-rate benchmark and implied policy stance."""

    nominal_benchmark: np.ndarray
    real_benchmark: np.ndarray
    policy_rate_gap: np.ndarray
    inflation_weight: float
    output_gap_weight: float
    inflation_target: float


@dataclass(frozen=True)
class ResidualDiagnostics:
    """Full innovation and residual diagnostic suite."""

    standardized_innovations: np.ndarray
    skip_initial: int
    mean: float
    std: float
    acf: np.ndarray
    pacf: np.ndarray
    ljung_box: LjungBoxResult
    jarque_bera: JarqueBeraResult

    def to_dict(self) -> dict[str, Any]:
        """Serialize residual diagnostics to a JSON-compatible dictionary."""
        return {
            "standardized_innovations": [float(x) for x in self.standardized_innovations],
            "skip_initial": int(self.skip_initial),
            "mean": float(self.mean),
            "std": float(self.std),
            "acf": [float(x) for x in self.acf],
            "pacf": [float(x) for x in self.pacf],
            "ljung_box_q": float(self.ljung_box.statistic),
            "ljung_box_lags": int(self.ljung_box.lags),
            "ljung_box_p_value": float(self.ljung_box.p_value),
            "jarque_bera_stat": float(self.jarque_bera.statistic),
            "jarque_bera_p_value": float(self.jarque_bera.p_value),
            "skewness": float(self.jarque_bera.skewness),
            "kurtosis": float(self.jarque_bera.kurtosis),
            "excess_kurtosis": float(self.jarque_bera.excess_kurtosis),
        }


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


def acf(series: Iterable[float] | np.ndarray, max_lag: int = 12) -> np.ndarray:
    """Compute sample autocorrelation function from lag 0 through min(max_lag, n - 1)."""
    x = _as_1d(series, "series")
    if max_lag < 0:
        raise ValueError(f"max_lag must be >= 0, got {max_lag}")
    effective_max = min(max_lag, x.size - 1)
    out = np.zeros(effective_max + 1, dtype=np.float64)
    out[0] = 1.0
    if effective_max == 0:
        return out

    centered = x - np.mean(x)
    denom = float(np.dot(centered, centered))
    if denom == 0.0:
        return out

    for k in range(1, effective_max + 1):
        out[k] = float(np.dot(centered[k:], centered[:-k])) / denom
    return out


def pacf(series: Iterable[float] | np.ndarray, max_lag: int = 12) -> np.ndarray:
    """Compute sample partial autocorrelation function via Levinson-Durbin recursion."""
    rho = acf(series, max_lag=max_lag)
    k_max = rho.size - 1
    out = np.zeros(k_max + 1, dtype=np.float64)
    out[0] = 1.0
    if k_max == 0:
        return out

    phi_prev = np.zeros(k_max + 1, dtype=np.float64)
    phi_curr = np.zeros(k_max + 1, dtype=np.float64)
    phi_prev[1] = rho[1]
    out[1] = rho[1]
    var_residual = 1.0 - rho[1] * rho[1]

    for k in range(2, k_max + 1):
        if var_residual <= 1e-15:
            break
        numer = float(rho[k]) - float(np.dot(phi_prev[1:k], rho[k - 1 : 0 : -1]))
        phi_kk = max(-1.0, min(1.0, numer / var_residual))
        phi_curr[k] = phi_kk
        for j in range(1, k):
            phi_curr[j] = phi_prev[j] - phi_kk * phi_prev[k - j]
        out[k] = phi_kk
        var_residual *= 1.0 - phi_kk * phi_kk
        phi_prev[: k + 1] = phi_curr[: k + 1]

    return out


def jarque_bera(residuals: Iterable[float] | np.ndarray) -> JarqueBeraResult:
    """Compute the Jarque-Bera normality statistic and Chi2(2) p-value."""
    x = _as_1d(residuals, "residuals")
    n = x.size
    centered = x - np.mean(x)
    m2 = float(np.mean(centered * centered))
    if m2 <= 0.0:
        return JarqueBeraResult(
            statistic=0.0,
            p_value=1.0,
            skewness=0.0,
            kurtosis=3.0,
            excess_kurtosis=0.0,
        )

    m3 = float(np.mean(centered ** 3))
    m4 = float(np.mean(centered ** 4))
    skewness = m3 / (m2 ** 1.5)
    kurtosis = m4 / (m2 * m2)
    excess_kurtosis = kurtosis - 3.0
    jb_stat = float((n / 6.0) * (skewness * skewness + 0.25 * excess_kurtosis * excess_kurtosis))
    p_value = math.exp(-0.5 * jb_stat)
    return JarqueBeraResult(
        statistic=jb_stat,
        p_value=float(max(0.0, min(1.0, p_value))),
        skewness=float(skewness),
        kurtosis=float(kurtosis),
        excess_kurtosis=float(excess_kurtosis),
    )


def taylor_rule_benchmark(
    r_star: Iterable[float] | np.ndarray | float,
    core_inflation: Iterable[float] | np.ndarray,
    output_gap: Iterable[float] | np.ndarray,
    *,
    nominal_rate: Iterable[float] | np.ndarray | None = None,
    inflation_target: float = 2.0,
    inflation_weight: float = 0.5,
    output_gap_weight: float = 0.5,
) -> TaylorRuleResult:
    """Compute a Taylor (1993)-style nominal and real policy-rate benchmark.

    Formula:
        i_t^* = r_t^* + pi_t + inflation_weight * (pi_t - pi^*) + output_gap_weight * y_gap_t
    """
    pi = _as_1d(core_inflation, "core_inflation")
    gap = _as_1d(output_gap, "output_gap")
    if gap.shape != pi.shape:
        raise ValueError(f"Shape mismatch between core_inflation {pi.shape} and output_gap {gap.shape}")

    if isinstance(r_star, (int, float)):
        if not math.isfinite(r_star):
            raise ValueError(f"r_star must be finite, got {r_star}")
        r_star_arr = np.full(pi.shape, float(r_star), dtype=np.float64)
    else:
        r_star_arr = _as_1d(r_star, "r_star")
        if r_star_arr.shape != pi.shape:
            raise ValueError(
                f"Shape mismatch between r_star {r_star_arr.shape} and core_inflation {pi.shape}"
            )

    if not math.isfinite(inflation_target):
        raise ValueError(f"inflation_target must be finite, got {inflation_target}")
    if not math.isfinite(inflation_weight) or inflation_weight < 0.0:
        raise ValueError(f"inflation_weight must be finite and >= 0, got {inflation_weight}")
    if not math.isfinite(output_gap_weight) or output_gap_weight < 0.0:
        raise ValueError(f"output_gap_weight must be finite and >= 0, got {output_gap_weight}")

    nominal_benchmark = (
        r_star_arr
        + pi
        + float(inflation_weight) * (pi - float(inflation_target))
        + float(output_gap_weight) * gap
    )
    real_benchmark = nominal_benchmark - pi

    if nominal_rate is not None:
        actual_nominal = _as_1d(nominal_rate, "nominal_rate")
        if actual_nominal.shape != pi.shape:
            raise ValueError(
                f"Shape mismatch between nominal_rate {actual_nominal.shape} and core_inflation {pi.shape}"
            )
        policy_rate_gap = actual_nominal - nominal_benchmark
    else:
        policy_rate_gap = np.zeros_like(nominal_benchmark)

    return TaylorRuleResult(
        nominal_benchmark=nominal_benchmark,
        real_benchmark=real_benchmark,
        policy_rate_gap=policy_rate_gap,
        inflation_weight=float(inflation_weight),
        output_gap_weight=float(output_gap_weight),
        inflation_target=float(inflation_target),
    )


def compute_residual_diagnostics(
    innovations: Iterable[float] | np.ndarray,
    innovation_variances: Iterable[float] | np.ndarray | None = None,
    *,
    lags: int = 8,
    max_acf_lag: int = 12,
    skip_initial: int = 1,
) -> ResidualDiagnostics:
    """Compute standardized innovations, ACF/PACF, Ljung-Box Q, and Jarque-Bera tests."""
    v = _as_1d(innovations, "innovations")
    if skip_initial < 0:
        raise ValueError(f"skip_initial must be >= 0, got {skip_initial}")

    if innovation_variances is not None:
        f = _as_1d(innovation_variances, "innovation_variances")
        if f.shape != v.shape:
            raise ValueError(
                f"Shape mismatch between innovations {v.shape} and innovation_variances {f.shape}"
            )
        if not np.all(f > 0.0):
            raise ValueError("innovation_variances must be strictly positive")
        std_innov = v / np.sqrt(f)
    else:
        sample_std = float(np.std(v, ddof=1)) if v.size > 1 else 0.0
        std_innov = (v - float(np.mean(v))) / sample_std if sample_std > 0.0 else np.zeros_like(v)

    effective_skip = skip_initial if std_innov.size > skip_initial else 0
    active = std_innov[effective_skip:]

    return ResidualDiagnostics(
        standardized_innovations=std_innov,
        skip_initial=effective_skip,
        mean=float(np.mean(active)),
        std=float(np.std(active, ddof=1)) if active.size > 1 else 0.0,
        acf=acf(active, max_lag=max_acf_lag),
        pacf=pacf(active, max_lag=max_acf_lag),
        ljung_box=ljung_box_q(active, lags=lags),
        jarque_bera=jarque_bera(active),
    )


def compute_diagnostics(
    series: MacroSeries,
    hp_cycle: np.ndarray,
    kf_result: KalmanFilterResult,
    *,
    lags: int = 8,
    rts_result: RTSSmootherResult | None = None,
    taylor_result: TaylorRuleResult | None = None,
    mle_result: LocalLevelMLEResult | None = None,
    llt_mle_result: LocalLinearTrendMLEResult | None = None,
    residual_diag: ResidualDiagnostics | None = None,
) -> dict[str, Any]:
    """Compute econometric accuracy and innovation diagnostics against ground truth."""
    real_rate = series.real_rate
    true_r_star = series.true_r_star
    true_gap = series.true_output_gap

    # Exclude the diffuse initialization step t=0 from raw innovation moments.
    post_init_innov = kf_result.v[1:] if kf_result.n_obs > 1 else kf_result.v
    lb = ljung_box_q(post_init_innov, lags=lags)
    jb_raw = jarque_bera(post_init_innov)
    real_rate_gap = real_rate - kf_result.a_filt

    if residual_diag is None:
        residual_diag = compute_residual_diagnostics(
            kf_result.v,
            kf_result.f,
            lags=lags,
            max_acf_lag=12,
            skip_initial=1,
        )

    out: dict[str, Any] = {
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
        "jarque_bera_stat": jb_raw.statistic,
        "jarque_bera_p_value": jb_raw.p_value,
        "innovation_skewness": jb_raw.skewness,
        "innovation_excess_kurtosis": jb_raw.excess_kurtosis,
        "std_innovation_ljung_box_q": residual_diag.ljung_box.statistic,
        "std_innovation_ljung_box_p_value": residual_diag.ljung_box.p_value,
        "std_innovation_jarque_bera_stat": residual_diag.jarque_bera.statistic,
        "std_innovation_jarque_bera_p_value": residual_diag.jarque_bera.p_value,
        "mean_real_rate_gap": float(np.mean(real_rate_gap)),
    }

    if rts_result is not None:
        out["smoothed_r_star_rmse"] = rmse(true_r_star, rts_result.a_smooth)
        out["smoothed_r_star_mae"] = mae(true_r_star, rts_result.a_smooth)

    if taylor_result is not None:
        out["taylor_nominal_rmse"] = rmse(series.nominal_rate, taylor_result.nominal_benchmark)
        out["taylor_nominal_mae"] = mae(series.nominal_rate, taylor_result.nominal_benchmark)
        out["taylor_real_rmse"] = rmse(series.real_rate, taylor_result.real_benchmark)
        out["taylor_real_mae"] = mae(series.real_rate, taylor_result.real_benchmark)
        out["mean_policy_rate_gap"] = float(np.mean(taylor_result.policy_rate_gap))

    if mle_result is not None:
        out["mle_state_var"] = mle_result.state_var
        out["mle_obs_var"] = mle_result.obs_var
        out["mle_log_likelihood"] = mle_result.log_likelihood
        out["mle_profile_log_likelihood"] = mle_result.profile_log_likelihood
        out["mle_smoothed_r_star_rmse"] = rmse(true_r_star, mle_result.smoother_result.a_smooth)

    if llt_mle_result is not None:
        out["llt_mle_log_likelihood"] = llt_mle_result.log_likelihood
        out["llt_mle_profile_log_likelihood"] = llt_mle_result.profile_log_likelihood
        out["llt_smoothed_level_rmse"] = rmse(true_r_star, llt_mle_result.result.level_smooth)

    return out


def build_estimate_payload(
    series: MacroSeries,
    *,
    lamb: float = 1600.0,
    q: float = 0.04,
    r: float = 0.35,
) -> dict[str, Any]:
    """Run HP + Kalman filter/RTS smoother + MLE + Taylor benchmark and build JSON output."""
    hp_trend, hp_cycle = hp_filter(series.log_gdp, lamb=lamb)
    real_rate_hp_trend, _ = hp_filter(series.real_rate, lamb=lamb)
    kf = LocalLevelKalmanFilter(state_var=q, obs_var=r)
    kf_result = kf.filter(series.real_rate)
    rts_result = kf.smooth(kf_result)

    ll_mle = optimize_local_level_mle(series.real_rate)
    llt_mle = optimize_llt_mle(series.real_rate)

    inflation_target = float(series.metadata.get("inflation_target", 2.0))
    taylor_res = taylor_rule_benchmark(
        rts_result.a_smooth,
        series.core_inflation,
        hp_cycle,
        nominal_rate=series.nominal_rate,
        inflation_target=inflation_target,
        inflation_weight=0.5,
        output_gap_weight=0.5,
    )
    residual_diag = compute_residual_diagnostics(
        kf_result.v,
        kf_result.f,
        lags=8,
        max_acf_lag=12,
        skip_initial=1,
    )

    filt_std = kf_result.filt_std
    innov_band = 1.96 * np.sqrt(kf_result.f)
    real_rate_gap = series.real_rate - kf_result.a_filt
    diagnostics = compute_diagnostics(
        series,
        hp_cycle,
        kf_result,
        rts_result=rts_result,
        taylor_result=taylor_res,
        mle_result=ll_mle,
        llt_mle_result=llt_mle,
        residual_diag=residual_diag,
    )

    llt_res = llt_mle.result
    return {
        "metadata": dict(series.metadata),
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
            "real_rate_hp_trend": [float(x) for x in real_rate_hp_trend],
            "filtered_r_star": [float(x) for x in kf_result.a_filt],
            "filtered_r_star_std": [float(x) for x in filt_std],
            "filtered_r_star_upper": [float(x) for x in kf_result.filt_upper_95],
            "filtered_r_star_lower": [float(x) for x in kf_result.filt_lower_95],
            "smoothed_r_star": [float(x) for x in rts_result.a_smooth],
            "smoothed_r_star_std": [float(x) for x in rts_result.smooth_std],
            "smoothed_r_star_upper": [float(x) for x in rts_result.smooth_upper_95],
            "smoothed_r_star_lower": [float(x) for x in rts_result.smooth_lower_95],
            "mle_smoothed_r_star": [float(x) for x in ll_mle.smoother_result.a_smooth],
            "mle_smoothed_r_star_upper": [float(x) for x in ll_mle.smoother_result.smooth_upper_95],
            "mle_smoothed_r_star_lower": [float(x) for x in ll_mle.smoother_result.smooth_lower_95],
            "llt_filtered_level": [float(x) for x in llt_res.level_filt],
            "llt_filtered_level_upper": [float(x) for x in llt_res.level_filt_upper_95],
            "llt_filtered_level_lower": [float(x) for x in llt_res.level_filt_lower_95],
            "llt_smoothed_level": [float(x) for x in llt_res.level_smooth],
            "llt_smoothed_level_upper": [float(x) for x in llt_res.level_smooth_upper_95],
            "llt_smoothed_level_lower": [float(x) for x in llt_res.level_smooth_lower_95],
            "llt_filtered_drift": [float(x) for x in llt_res.drift_filt],
            "llt_filtered_drift_upper": [float(x) for x in llt_res.drift_filt_upper_95],
            "llt_filtered_drift_lower": [float(x) for x in llt_res.drift_filt_lower_95],
            "llt_smoothed_drift": [float(x) for x in llt_res.drift_smooth],
            "llt_smoothed_drift_upper": [float(x) for x in llt_res.drift_smooth_upper_95],
            "llt_smoothed_drift_lower": [float(x) for x in llt_res.drift_smooth_lower_95],
            "innovations": [float(x) for x in kf_result.v],
            "standardized_innovations": [float(x) for x in kf_result.standardized_innovations],
            "innovation_band": [float(x) for x in innov_band],
            "real_rate_gap": [float(x) for x in real_rate_gap],
            "taylor_nominal_rate": [float(x) for x in taylor_res.nominal_benchmark],
            "taylor_real_rate": [float(x) for x in taylor_res.real_benchmark],
            "taylor_policy_gap": [float(x) for x in taylor_res.policy_rate_gap],
        },
        "mle": {
            "local_level": {
                "state_var": ll_mle.state_var,
                "obs_var": ll_mle.obs_var,
                "signal_to_noise": ll_mle.signal_to_noise,
                "log_likelihood": ll_mle.log_likelihood,
                "profile_log_likelihood": ll_mle.profile_log_likelihood,
                "concentrated_log_likelihood": ll_mle.concentrated_log_likelihood,
                "converged": ll_mle.converged,
                "n_evals": ll_mle.n_evals,
            },
            "local_linear_trend": {
                "level_var": llt_mle.level_var,
                "drift_var": llt_mle.drift_var,
                "obs_var": llt_mle.obs_var,
                "log_likelihood": llt_mle.log_likelihood,
                "profile_log_likelihood": llt_mle.profile_log_likelihood,
                "concentrated_log_likelihood": llt_mle.concentrated_log_likelihood,
                "converged": llt_mle.converged,
                "n_evals": llt_mle.n_evals,
            },
        },
        "taylor_benchmark": {
            "inflation_target": taylor_res.inflation_target,
            "inflation_weight": taylor_res.inflation_weight,
            "output_gap_weight": taylor_res.output_gap_weight,
            "nominal_rmse": rmse(series.nominal_rate, taylor_res.nominal_benchmark),
            "nominal_mae": mae(series.nominal_rate, taylor_res.nominal_benchmark),
            "real_rmse": rmse(series.real_rate, taylor_res.real_benchmark),
            "real_mae": mae(series.real_rate, taylor_res.real_benchmark),
            "nominal_benchmark": [float(x) for x in taylor_res.nominal_benchmark],
            "real_benchmark": [float(x) for x in taylor_res.real_benchmark],
            "policy_rate_gap": [float(x) for x in taylor_res.policy_rate_gap],
        },
        "residual_diagnostics": residual_diag.to_dict(),
        "diagnostics": diagnostics,
    }


CSV_COLUMNS = (
    "date",
    "observed",
    "filtered",
    "smoothed",
    "ci_lower",
    "ci_upper",
    "taylor_gap",
)


def format_estimate_csv(
    payload: dict[str, Any],
    *,
    ci_mode: str = "smoothed",
) -> str:
    """Format an estimate payload as CSV with date, observed, filtered, smoothed, CI bounds, and Taylor gap."""
    if ci_mode == "filtered":
        ci_lo_key = "filtered_r_star_lower"
        ci_hi_key = "filtered_r_star_upper"
    elif ci_mode == "mle":
        ci_lo_key = "mle_smoothed_r_star_lower"
        ci_hi_key = "mle_smoothed_r_star_upper"
    elif ci_mode == "smoothed":
        ci_lo_key = "smoothed_r_star_lower"
        ci_hi_key = "smoothed_r_star_upper"
    else:
        raise ValueError(f"Unsupported ci_mode '{ci_mode}'; expected 'smoothed', 'filtered', or 'mle'")

    quarters = payload["quarters"]
    ser = payload["series"]
    obs = ser["real_rate"]
    filt = ser["filtered_r_star"]
    smooth = ser["smoothed_r_star"]
    ci_lo = ser[ci_lo_key]
    ci_hi = ser[ci_hi_key]
    taylor_gap = ser["taylor_policy_gap"]

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for i, quarter in enumerate(quarters):
        writer.writerow(
            [
                quarter,
                f"{float(obs[i]):.6f}",
                f"{float(filt[i]):.6f}",
                f"{float(smooth[i]):.6f}",
                f"{float(ci_lo[i]):.6f}",
                f"{float(ci_hi[i]):.6f}",
                f"{float(taylor_gap[i]):.6f}",
            ]
        )
    return buf.getvalue()
