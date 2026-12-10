"""Tests for RTS smoothing, Local Linear Trend, profile MLE, Taylor benchmark, and residual diagnostics."""

from __future__ import annotations

import json
import math
import threading
import urllib.request

import numpy as np
import pytest
from scipy import stats

from neutral_rate.diagnostics import (
    acf,
    compute_residual_diagnostics,
    jarque_bera,
    lag1_autocorrelation,
    pacf,
    taylor_rule_benchmark,
)
from neutral_rate.filters import (
    LocalLevelKalmanFilter,
    LocalLinearTrendKalmanFilter,
    hp_filter,
    optimize_llt_mle,
    optimize_local_level_mle,
)
from neutral_rate.server import create_server
from neutral_rate.synthetic import generate_synthetic_macro


def test_rts_smoother_matches_exact_gaussian_posterior() -> None:
    rng = np.random.default_rng(17)
    n = 30
    q = 0.08
    r = 0.45
    a0 = 1.5
    p0 = 2.0
    y = 1.5 + np.cumsum(rng.normal(0.0, math.sqrt(q), size=n)) + rng.normal(0.0, math.sqrt(r), size=n)

    kf = LocalLevelKalmanFilter(state_var=q, obs_var=r, initial_mean=a0, initial_var=p0)
    f_res = kf.filter(y)
    s_res = kf.smooth(f_res)

    # Exact batch Gaussian posterior precision and mean for the local-level model.
    diff_mat = np.zeros((n - 1, n), dtype=np.float64)
    idx = np.arange(n - 1)
    diff_mat[idx, idx] = -1.0
    diff_mat[idx, idx + 1] = 1.0

    precision = (1.0 / q) * (diff_mat.T @ diff_mat) + (1.0 / r) * np.eye(n, dtype=np.float64)
    precision[0, 0] += 1.0 / p0
    rhs = (1.0 / r) * y
    rhs[0] += a0 / p0

    cov_post = np.linalg.inv(precision)
    mean_post = cov_post @ rhs

    assert np.allclose(s_res.a_smooth, mean_post, atol=1e-11)
    assert np.allclose(s_res.p_smooth, np.diag(cov_post), atol=1e-11)
    assert math.isclose(float(s_res.a_smooth[-1]), float(f_res.a_filt[-1]), abs_tol=1e-13)
    assert math.isclose(float(s_res.p_smooth[-1]), float(f_res.p_filt[-1]), abs_tol=1e-13)
    assert np.all(s_res.p_smooth <= f_res.p_filt + 1e-12)
    assert np.all(s_res.smooth_lower_95 < s_res.a_smooth)
    assert np.all(s_res.a_smooth < s_res.smooth_upper_95)
    assert np.allclose(s_res.smooth_upper_95 - s_res.a_smooth, 1.96 * s_res.smooth_std, atol=1e-12)


def test_rts_smoother_zero_state_var_is_constant_posterior() -> None:
    y = np.array([2.1, 2.5, 1.8, 2.3, 2.7], dtype=np.float64)
    kf = LocalLevelKalmanFilter(state_var=0.0, obs_var=0.5, initial_mean=0.0, initial_var=10.0)
    s_res = kf.smooth(y)

    assert np.allclose(s_res.a_smooth, s_res.a_filt[-1], atol=1e-12)
    assert np.allclose(s_res.p_smooth, s_res.p_filt[-1], atol=1e-12)


def test_llt_reduces_to_local_level_when_drift_disabled() -> None:
    rng = np.random.default_rng(99)
    y = np.cumsum(rng.normal(0.0, 0.2, size=40)) + rng.normal(0.0, 0.5, size=40)
    q = 0.04
    r = 0.25
    a0 = 0.5
    p0 = 5.0

    ll_res = LocalLevelKalmanFilter(state_var=q, obs_var=r, initial_mean=a0, initial_var=p0).smooth(y)
    llt_res = LocalLinearTrendKalmanFilter(
        level_var=q,
        drift_var=0.0,
        obs_var=r,
        initial_mean=(a0, 0.0),
        initial_var=np.diag([p0, 0.0]),
    ).smooth(y)

    assert np.allclose(llt_res.level_filt, ll_res.a_filt, atol=1e-11)
    assert np.allclose(llt_res.level_smooth, ll_res.a_smooth, atol=1e-11)
    assert np.allclose(llt_res.level_smooth_std, ll_res.smooth_std, atol=1e-11)
    assert np.allclose(llt_res.drift_filt, 0.0, atol=1e-12)
    assert np.allclose(llt_res.drift_smooth, 0.0, atol=1e-12)
    assert math.isclose(llt_res.log_likelihood, ll_res.log_likelihood, abs_tol=1e-11)


def test_llt_smooth_trend_matches_hp_filter_asymptotically() -> None:
    rng = np.random.default_rng(12)
    t = np.arange(60, dtype=np.float64)
    y = 100.0 + 0.4 * t + np.sin(t / 6.0) + rng.normal(0.0, 0.5, size=60)
    lamb = 1600.0

    hp_trend, _ = hp_filter(y, lamb=lamb)
    llt = LocalLinearTrendKalmanFilter(
        level_var=0.0,
        drift_var=1.0,
        obs_var=lamb,
        initial_mean=(0.0, 0.0),
        initial_var=1e8,
    )
    llt_res = llt.smooth(y)

    assert np.allclose(llt_res.level_smooth, hp_trend, atol=5e-2)


def test_llt_recovers_time_varying_drift_and_confidence_bands() -> None:
    rng = np.random.default_rng(314)
    n = 120
    level_var = 0.04
    drift_var = 0.02
    obs_var = 0.25

    mu = np.empty(n, dtype=np.float64)
    nu = np.empty(n, dtype=np.float64)
    y = np.empty(n, dtype=np.float64)
    mu[0] = 10.0
    nu[0] = 0.6

    for t in range(n):
        if t > 0:
            shift = -0.02 if 40 <= t < 80 else 0.0
            nu[t] = nu[t - 1] + shift + rng.normal(0.0, math.sqrt(drift_var))
            mu[t] = mu[t - 1] + nu[t - 1] + rng.normal(0.0, math.sqrt(level_var))
        y[t] = mu[t] + rng.normal(0.0, math.sqrt(obs_var))

    llt = LocalLinearTrendKalmanFilter(level_var=level_var, drift_var=drift_var, obs_var=obs_var)
    res = llt.smooth(y)

    assert res.level_filt.shape == (n,)
    assert res.drift_filt.shape == (n,)
    assert res.level_smooth.shape == (n,)
    assert res.drift_smooth.shape == (n,)

    assert np.all(res.level_smooth_std <= res.level_filt_std + 1e-12)
    assert np.all(res.drift_smooth_std <= res.drift_filt_std + 1e-12)
    assert np.all(res.level_filt_lower_95 < res.level_filt)
    assert np.all(res.level_filt < res.level_filt_upper_95)
    assert np.all(res.drift_smooth_lower_95 < res.drift_smooth)
    assert np.all(res.drift_smooth < res.drift_smooth_upper_95)
    assert np.allclose(res.drift_smooth_upper_95 - res.drift_smooth, 1.96 * res.drift_smooth_std, atol=1e-12)

    assert float(np.mean(res.drift_smooth[:25])) > 0.25
    assert float(np.mean(res.drift_smooth[-25:])) < float(np.mean(res.drift_smooth[:25])) - 0.3


def test_optimize_local_level_mle_recovers_variances_and_shift_invariance() -> None:
    rng = np.random.default_rng(2025)
    n = 300
    q_true = 0.08
    r_true = 0.40

    alpha = np.empty(n, dtype=np.float64)
    y = np.empty(n, dtype=np.float64)
    alpha[0] = 2.0
    for t in range(n):
        if t > 0:
            alpha[t] = alpha[t - 1] + rng.normal(0.0, math.sqrt(q_true))
        y[t] = alpha[t] + rng.normal(0.0, math.sqrt(r_true))

    mle = optimize_local_level_mle(y)
    assert mle.n_evals > 20
    assert 0.01 < mle.state_var < 0.30
    assert 0.15 < mle.obs_var < 0.80
    assert math.isfinite(mle.profile_log_likelihood)

    ll_bad_1 = LocalLevelKalmanFilter(state_var=2.5, obs_var=0.02).filter(y).log_likelihood
    ll_bad_2 = LocalLevelKalmanFilter(state_var=0.0005, obs_var=3.5).filter(y).log_likelihood
    assert mle.log_likelihood > ll_bad_1
    assert mle.log_likelihood > ll_bad_2

    mle_shifted = optimize_local_level_mle(y + 500.0)
    assert math.isclose(mle_shifted.state_var, mle.state_var, rel_tol=1e-2, abs_tol=1e-3)
    assert math.isclose(mle_shifted.obs_var, mle.obs_var, rel_tol=1e-2, abs_tol=1e-3)
    assert math.isclose(mle_shifted.profile_log_likelihood, mle.profile_log_likelihood, abs_tol=1e-2)


def test_optimize_llt_mle_fits_synthetic_macro() -> None:
    series = generate_synthetic_macro(n_quarters=120, seed=42)
    mle = optimize_llt_mle(series.real_rate)

    assert mle.level_var > 0.0
    assert mle.drift_var > 0.0
    assert mle.obs_var > 0.0
    assert math.isfinite(mle.profile_log_likelihood)
    assert math.isfinite(mle.log_likelihood)

    corr = float(np.corrcoef(mle.result.level_smooth, series.true_r_star)[0, 1])
    assert corr > 0.80

    suboptimal = LocalLinearTrendKalmanFilter(level_var=3.0, drift_var=1.0, obs_var=0.02).filter(series.real_rate)
    assert mle.log_likelihood > suboptimal.log_likelihood


def test_taylor_rule_benchmark_exactness() -> None:
    res = taylor_rule_benchmark(
        r_star=[2.0, 2.0],
        core_inflation=[3.0, 2.0],
        output_gap=[1.0, -1.0],
        nominal_rate=[6.0, 3.0],
        inflation_target=2.0,
        inflation_weight=0.5,
        output_gap_weight=0.5,
    )
    assert np.allclose(res.nominal_benchmark, [6.0, 3.5], atol=1e-12)
    assert np.allclose(res.real_benchmark, [3.0, 1.5], atol=1e-12)
    assert np.allclose(res.policy_rate_gap, [0.0, -0.5], atol=1e-12)

    scalar_res = taylor_rule_benchmark(
        r_star=2.0,
        core_inflation=[2.0, 4.0],
        output_gap=[0.0, 1.0],
    )
    assert np.allclose(scalar_res.nominal_benchmark, [4.0, 7.5], atol=1e-12)

    with pytest.raises(ValueError):
        taylor_rule_benchmark([2.0], [2.0, 3.0], [0.0, 0.0])
    with pytest.raises(ValueError):
        taylor_rule_benchmark(2.0, [2.0, 3.0], [0.0, 0.0], inflation_weight=-0.1)


def test_residual_diagnostics_acf_pacf_ljung_box_and_jarque_bera() -> None:
    rng = np.random.default_rng(7)
    white = rng.normal(0.0, 1.0, size=500)

    acf_w = acf(white, max_lag=10)
    pacf_w = pacf(white, max_lag=10)
    assert acf_w.shape == (11,)
    assert pacf_w.shape == (11,)
    assert math.isclose(float(acf_w[0]), 1.0, abs_tol=1e-14)
    assert math.isclose(float(pacf_w[0]), 1.0, abs_tol=1e-14)
    assert math.isclose(float(acf_w[1]), lag1_autocorrelation(white), abs_tol=1e-14)
    assert math.isclose(float(pacf_w[1]), float(acf_w[1]), abs_tol=1e-14)
    assert np.all(np.abs(acf_w[1:]) < 0.2)
    assert np.all(np.abs(pacf_w[1:]) < 0.2)

    # AR(1) series has non-zero lag-1 PACF and near-zero higher-order PACF.
    ar1 = np.empty(1000, dtype=np.float64)
    ar1[0] = white[0]
    noise = rng.normal(0.0, 1.0, size=1000)
    for t in range(1, 1000):
        ar1[t] = 0.7 * ar1[t - 1] + noise[t]
    pacf_ar1 = pacf(ar1, max_lag=6)
    assert pacf_ar1[1] > 0.55
    assert abs(float(pacf_ar1[2])) < 0.15

    jb_white = jarque_bera(white)
    scipy_jb = stats.jarque_bera(white)
    assert math.isclose(jb_white.statistic, float(scipy_jb.statistic), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(jb_white.p_value, float(scipy_jb.pvalue), rel_tol=1e-12, abs_tol=1e-12)
    assert jb_white.p_value > 0.05

    skewed = rng.exponential(1.0, size=400)
    jb_skew = jarque_bera(skewed)
    assert jb_skew.statistic > 50.0
    assert jb_skew.p_value < 1e-10
    assert jb_skew.skewness > 1.0

    # End-to-end residual diagnostics on Kalman filter innovations.
    kf_res = LocalLevelKalmanFilter(state_var=0.04, obs_var=0.35).filter(
        generate_synthetic_macro(n_quarters=120, seed=42).real_rate
    )
    diag = compute_residual_diagnostics(kf_res.v, kf_res.f, lags=8, max_acf_lag=10, skip_initial=1)
    assert np.allclose(diag.standardized_innovations, kf_res.v / np.sqrt(kf_res.f), atol=1e-14)
    assert diag.acf.shape == (11,)
    assert diag.pacf.shape == (11,)
    assert diag.ljung_box.lags == 8
    assert 0.0 <= diag.jarque_bera.p_value <= 1.0


def test_server_exposes_smoother_mle_taylor_and_residual_diagnostics() -> None:
    server = create_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base_url}/api/estimate?lamb=1600&q=0.04&r=0.35&seed=42") as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))

        ser = payload["series"]
        for key in (
            "smoothed_r_star",
            "smoothed_r_star_std",
            "smoothed_r_star_lower",
            "smoothed_r_star_upper",
            "mle_smoothed_r_star",
            "llt_filtered_level",
            "llt_smoothed_level",
            "llt_smoothed_level_lower",
            "llt_smoothed_level_upper",
            "llt_filtered_drift",
            "llt_smoothed_drift",
            "standardized_innovations",
            "taylor_nominal_rate",
            "taylor_real_rate",
            "taylor_policy_gap",
        ):
            assert len(ser[key]) == 120

        assert all(
            lo <= mid <= hi
            for lo, mid, hi in zip(
                ser["smoothed_r_star_lower"],
                ser["smoothed_r_star"],
                ser["smoothed_r_star_upper"],
            )
        )

        assert "mle" in payload
        assert payload["mle"]["local_level"]["state_var"] > 0.0
        assert payload["mle"]["local_level"]["obs_var"] > 0.0
        assert isinstance(payload["mle"]["local_level"]["log_likelihood"], float)
        assert isinstance(payload["mle"]["local_linear_trend"]["log_likelihood"], float)

        assert "taylor_benchmark" in payload
        assert len(payload["taylor_benchmark"]["nominal_benchmark"]) == 120
        assert isinstance(payload["taylor_benchmark"]["nominal_rmse"], float)

        res_diag = payload["residual_diagnostics"]
        assert len(res_diag["standardized_innovations"]) == 120
        assert len(res_diag["acf"]) == 13
        assert len(res_diag["pacf"]) == 13
        assert isinstance(res_diag["ljung_box_q"], float)
        assert isinstance(res_diag["ljung_box_p_value"], float)
        assert isinstance(res_diag["jarque_bera_stat"], float)
        assert isinstance(res_diag["jarque_bera_p_value"], float)

        with urllib.request.urlopen(f"{base_url}/api/mle?lamb=1600&seed=42") as mle_resp:
            assert mle_resp.status == 200
            mle_payload = json.loads(mle_resp.read().decode("utf-8"))
        assert math.isclose(
            mle_payload["params"]["q"],
            mle_payload["mle"]["local_level"]["state_var"],
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
