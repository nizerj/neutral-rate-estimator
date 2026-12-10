"""Unit tests for econometric diagnostics and Ljung-Box calculations."""

import math

import numpy as np
import pytest

from neutral_rate.diagnostics import lag1_autocorrelation, ljung_box_q, mae, rmse


def test_rmse_and_mae_exactness() -> None:
    actual = np.array([1.0, 2.0, 3.0, 4.0])
    est = np.array([1.0, 3.0, 2.0, 6.0])
    # Errors: [0, -1, 1, -2] -> sq mean = (0 + 1 + 1 + 4) / 4 = 1.5
    assert math.isclose(rmse(actual, est), math.sqrt(1.5), rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(mae(actual, est), 1.0, rel_tol=0.0, abs_tol=1e-12)


def test_ljung_box_distinguishes_autocorrelation_from_white_noise() -> None:
    rng = np.random.default_rng(101)
    white = rng.normal(0.0, 1.0, size=300)
    lb_white = ljung_box_q(white, lags=8)
    assert lb_white.lags == 8
    assert lb_white.p_value > 0.05
    assert abs(lag1_autocorrelation(white)) < 0.15

    ar1 = np.empty(300, dtype=np.float64)
    ar1[0] = white[0]
    for t in range(1, 300):
        ar1[t] = 0.8 * ar1[t - 1] + white[t]
    lb_ar1 = ljung_box_q(ar1, lags=8)
    assert lb_ar1.statistic > 100.0
    assert lb_ar1.p_value < 1e-10
    assert lag1_autocorrelation(ar1) > 0.65


def test_diagnostic_validation() -> None:
    with pytest.raises(ValueError):
        rmse([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        ljung_box_q([1.0, 2.0, 3.0], lags=0)
