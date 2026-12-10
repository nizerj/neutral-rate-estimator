"""Unobserved-components macroeconomic filtering and neutral rate estimation."""

from neutral_rate.diagnostics import (
    LjungBoxResult,
    build_estimate_payload,
    compute_diagnostics,
    lag1_autocorrelation,
    ljung_box_q,
    mae,
    rmse,
)
from neutral_rate.filters import KalmanFilterResult, LocalLevelKalmanFilter, hp_filter
from neutral_rate.synthetic import (
    DEFAULT_FIXTURE_PATH,
    MacroRecord,
    MacroSeries,
    generate_synthetic_macro,
    load_fixture,
    save_fixture,
)

__all__ = [
    "DEFAULT_FIXTURE_PATH",
    "KalmanFilterResult",
    "LjungBoxResult",
    "LocalLevelKalmanFilter",
    "MacroRecord",
    "MacroSeries",
    "build_estimate_payload",
    "compute_diagnostics",
    "generate_synthetic_macro",
    "hp_filter",
    "lag1_autocorrelation",
    "ljung_box_q",
    "load_fixture",
    "mae",
    "rmse",
    "save_fixture",
]
