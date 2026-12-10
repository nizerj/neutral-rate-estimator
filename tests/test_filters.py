"""Tests for Hodrick-Prescott and univariate local-level Kalman filters."""

import math

import numpy as np
import pytest

from neutral_rate.filters import LocalLevelKalmanFilter, hp_filter
from neutral_rate.synthetic import generate_synthetic_macro


def test_hp_filter_zero_lambda_returns_original() -> None:
    y = np.array([10.0, 12.5, 11.0, 14.2, 13.8, 16.0])
    trend, cycle = hp_filter(y, lamb=0.0)
    assert np.allclose(trend, y, atol=1e-14)
    assert np.allclose(cycle, 0.0, atol=1e-14)


def test_hp_filter_linear_trend_invariance() -> None:
    t = np.arange(50, dtype=np.float64)
    y = 400.0 + 0.65 * t
    trend, cycle = hp_filter(y, lamb=1600.0)
    assert np.allclose(trend, y, atol=1e-10)
    assert np.allclose(cycle, 0.0, atol=1e-10)


def test_hp_filter_first_order_condition_and_zero_mean_cycle() -> None:
    rng = np.random.default_rng(123)
    y = 100.0 + 0.5 * np.arange(60) + rng.normal(0.0, 1.2, size=60)
    lamb = 1600.0

    trend, cycle = hp_filter(y, lamb=lamb)

    n = y.size
    k_mat = np.zeros((n - 2, n), dtype=np.float64)
    idx = np.arange(n - 2)
    k_mat[idx, idx] = 1.0
    k_mat[idx, idx + 1] = -2.0
    k_mat[idx, idx + 2] = 1.0

    lhs = (np.eye(n) + lamb * (k_mat.T @ k_mat)) @ trend
    assert np.allclose(lhs, y, atol=1e-10)
    assert np.allclose(trend + cycle, y, atol=1e-12)
    assert abs(float(np.mean(cycle))) < 1e-10


def test_hp_filter_recovers_synthetic_output_gap() -> None:
    series = generate_synthetic_macro(n_quarters=120, seed=42)
    _, cycle = hp_filter(series.log_gdp, lamb=1600.0)

    corr = float(np.corrcoef(cycle, series.true_output_gap)[0, 1])
    rmse = float(np.sqrt(np.mean((cycle - series.true_output_gap) ** 2)))
    assert corr > 0.75
    assert rmse < 0.7


def test_hp_filter_input_validation() -> None:
    with pytest.raises(ValueError):
        hp_filter([], lamb=1600.0)
    with pytest.raises(ValueError):
        hp_filter([[1.0, 2.0]], lamb=1600.0)
    with pytest.raises(ValueError):
        hp_filter([1.0, float("nan"), 3.0], lamb=1600.0)
    with pytest.raises(ValueError):
        hp_filter([1.0, 2.0, 3.0, 4.0], lamb=-10.0)


def test_kalman_steady_state_riccati_convergence() -> None:
    q = 0.04
    r = 0.35
    kf = LocalLevelKalmanFilter(state_var=q, obs_var=r, initial_mean=0.0, initial_var=1e6)
    y = np.zeros(80, dtype=np.float64)
    res = kf.filter(y)

    p_pred_ss = 0.5 * (q + math.sqrt(q * q + 4.0 * q * r))
    p_filt_ss = p_pred_ss - q

    assert np.all(res.f > 0.0)
    assert np.all((res.k >= 0.0) & (res.k <= 1.0))
    assert math.isclose(res.p_pred[-1], p_pred_ss, rel_tol=0.0, abs_tol=1e-10)
    assert math.isclose(res.p_filt[-1], p_filt_ss, rel_tol=0.0, abs_tol=1e-10)


def test_kalman_manual_three_step_verification() -> None:
    y = np.array([2.5, 2.0, 2.8], dtype=np.float64)
    q = 0.25
    r = 0.75
    a0 = 1.0
    p0 = 4.0

    kf = LocalLevelKalmanFilter(state_var=q, obs_var=r, initial_mean=a0, initial_var=p0)
    res = kf.filter(y)

    a_pred_exp, p_pred_exp = [], []
    a_filt_exp, p_filt_exp = [], []
    v_exp, f_exp, k_exp = [], [], []
    ll_exp = 0.0

    a_t, p_t = a0, p0
    for y_t in y:
        a_pred_exp.append(a_t)
        p_pred_exp.append(p_t)
        v_t = y_t - a_t
        f_t = p_t + r
        k_t = p_t / f_t
        a_f = a_t + k_t * v_t
        p_f = (1.0 - k_t) * p_t

        v_exp.append(v_t)
        f_exp.append(f_t)
        k_exp.append(k_t)
        a_filt_exp.append(a_f)
        p_filt_exp.append(p_f)
        ll_exp += -0.5 * (math.log(2.0 * math.pi) + math.log(f_t) + (v_t * v_t) / f_t)

        a_t = a_f
        p_t = p_f + q

    assert np.allclose(res.a_pred, a_pred_exp, atol=1e-12)
    assert np.allclose(res.p_pred, p_pred_exp, atol=1e-12)
    assert np.allclose(res.a_filt, a_filt_exp, atol=1e-12)
    assert np.allclose(res.p_filt, p_filt_exp, atol=1e-12)
    assert np.allclose(res.v, v_exp, atol=1e-12)
    assert np.allclose(res.f, f_exp, atol=1e-12)
    assert np.allclose(res.k, k_exp, atol=1e-12)
    assert math.isclose(res.log_likelihood, ll_exp, rel_tol=0.0, abs_tol=1e-12)


def test_kalman_log_likelihood_prefers_true_variances() -> None:
    rng = np.random.default_rng(77)
    n = 400
    q_true = 0.04
    r_true = 0.35

    alpha = np.empty(n, dtype=np.float64)
    y = np.empty(n, dtype=np.float64)
    alpha[0] = 2.0
    for t in range(n):
        if t > 0:
            alpha[t] = alpha[t - 1] + rng.normal(0.0, math.sqrt(q_true))
        y[t] = alpha[t] + rng.normal(0.0, math.sqrt(r_true))

    ll_true = LocalLevelKalmanFilter(q_true, r_true, initial_mean=2.0, initial_var=1.0).filter(y).log_likelihood
    ll_bad_high_q = LocalLevelKalmanFilter(2.5, 0.02, initial_mean=2.0, initial_var=1.0).filter(y).log_likelihood
    ll_bad_high_r = LocalLevelKalmanFilter(0.0005, 4.0, initial_mean=2.0, initial_var=1.0).filter(y).log_likelihood

    assert ll_true > ll_bad_high_q
    assert ll_true > ll_bad_high_r


def test_kalman_finite_variance_scaling() -> None:
    y = np.array([2.1, 2.4, 1.9, 2.5, 2.8, 2.3], dtype=np.float64)
    scale = 3.5
    q = 0.04
    r = 0.35
    a0 = 1.5
    p0 = 10.0

    base = LocalLevelKalmanFilter(q, r, initial_mean=a0, initial_var=p0).filter(y)
    scaled = LocalLevelKalmanFilter(
        q * (scale ** 2),
        r * (scale ** 2),
        initial_mean=a0 * scale,
        initial_var=p0 * (scale ** 2),
    ).filter(y * scale)

    assert np.allclose(scaled.a_filt, base.a_filt * scale, atol=1e-12)
    assert np.allclose(scaled.v, base.v * scale, atol=1e-12)
    assert np.allclose(scaled.p_filt, base.p_filt * (scale ** 2), atol=1e-12)
    assert np.allclose(scaled.f, base.f * (scale ** 2), atol=1e-12)
    assert np.allclose(scaled.k, base.k, atol=1e-12)
    expected_ll_shift = -len(y) * math.log(scale)
    assert math.isclose(
        scaled.log_likelihood - base.log_likelihood,
        expected_ll_shift,
        rel_tol=0.0,
        abs_tol=1e-11,
    )


def test_kalman_validation() -> None:
    with pytest.raises(ValueError):
        LocalLevelKalmanFilter(state_var=-0.01, obs_var=0.35)
    with pytest.raises(ValueError):
        LocalLevelKalmanFilter(state_var=0.04, obs_var=0.0)
    with pytest.raises(ValueError):
        LocalLevelKalmanFilter(state_var=0.04, obs_var=0.35, initial_var=-1.0)
    kf = LocalLevelKalmanFilter(state_var=0.04, obs_var=0.35)
    with pytest.raises(ValueError):
        kf.filter([1.0, float("inf")])
