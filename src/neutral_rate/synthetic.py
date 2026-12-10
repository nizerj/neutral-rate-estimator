"""Synthetic quarterly macroeconomic data-generating process and fixture I/O."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_FIXTURE_PATH = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_macro.json"


@dataclass(frozen=True)
class MacroRecord:
    """Single quarterly macroeconomic observation with latent ground-truth states."""

    quarter: str
    log_gdp: float
    core_inflation: float
    nominal_rate: float
    real_rate: float
    true_r_star: float
    true_y_star: float
    true_output_gap: float


@dataclass(frozen=True)
class MacroSeries:
    """Complete quarterly macroeconomic series and generation metadata."""

    metadata: dict[str, Any]
    records: tuple[MacroRecord, ...]

    def __len__(self) -> int:
        return len(self.records)

    @property
    def quarters(self) -> list[str]:
        return [rec.quarter for rec in self.records]

    @property
    def log_gdp(self) -> np.ndarray:
        return np.array([rec.log_gdp for rec in self.records], dtype=np.float64)

    @property
    def core_inflation(self) -> np.ndarray:
        return np.array([rec.core_inflation for rec in self.records], dtype=np.float64)

    @property
    def nominal_rate(self) -> np.ndarray:
        return np.array([rec.nominal_rate for rec in self.records], dtype=np.float64)

    @property
    def real_rate(self) -> np.ndarray:
        return np.array([rec.real_rate for rec in self.records], dtype=np.float64)

    @property
    def true_r_star(self) -> np.ndarray:
        return np.array([rec.true_r_star for rec in self.records], dtype=np.float64)

    @property
    def true_y_star(self) -> np.ndarray:
        return np.array([rec.true_y_star for rec in self.records], dtype=np.float64)

    @property
    def true_output_gap(self) -> np.ndarray:
        return np.array([rec.true_output_gap for rec in self.records], dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the series into a JSON-compatible dictionary."""
        return {
            "metadata": dict(self.metadata),
            "records": [asdict(rec) for rec in self.records],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> MacroSeries:
        """Reconstruct a MacroSeries from a parsed JSON dictionary."""
        metadata = dict(payload.get("metadata", {}))
        records = tuple(
            MacroRecord(
                quarter=str(item["quarter"]),
                log_gdp=float(item["log_gdp"]),
                core_inflation=float(item["core_inflation"]),
                nominal_rate=float(item["nominal_rate"]),
                real_rate=float(item["real_rate"]),
                true_r_star=float(item["true_r_star"]),
                true_y_star=float(item["true_y_star"]),
                true_output_gap=float(item["true_output_gap"]),
            )
            for item in payload["records"]
        )
        return cls(metadata=metadata, records=records)


def _format_quarter(start_year: int, start_quarter: int, offset: int) -> str:
    if not 1 <= start_quarter <= 4:
        raise ValueError(f"start_quarter must be in 1..4, got {start_quarter}")
    total_quarters = (start_year * 4 + (start_quarter - 1)) + offset
    year, q_zero = divmod(total_quarters, 4)
    return f"{year}Q{q_zero + 1}"


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def generate_synthetic_macro(
    n_quarters: int = 120,
    seed: int = 42,
    *,
    trend_drift: float = 0.55,
    y_star_shock_std: float = 0.25,
    r_star_shock_std: float = 0.14,
    output_gap_shock_std: float = 0.45,
    inflation_shock_std: float = 0.30,
    policy_shock_std: float = 0.35,
    initial_r_star: float = 2.6,
    regime_shift: float = -1.6,
    regime_midpoint: float = 0.55,
    regime_steepness: float = 0.12,
    inflation_target: float = 2.0,
    initial_log_gdp: float = 900.0,
    start_year: int = 1995,
    start_quarter: int = 1,
) -> MacroSeries:
    """Generate a synthetic quarterly macroeconomic series with known latent states.

    Units follow standard macroeconomic convention: ``log_gdp`` and ``true_y_star``
    are ``100 * ln(real GDP)``, ``true_output_gap`` is in percentage points, and
    interest rates and core inflation are in annualized percentage points.
    """
    if n_quarters < 4:
        raise ValueError(f"n_quarters must be at least 4, got {n_quarters}")
    for name, val in (
        ("y_star_shock_std", y_star_shock_std),
        ("r_star_shock_std", r_star_shock_std),
        ("output_gap_shock_std", output_gap_shock_std),
        ("inflation_shock_std", inflation_shock_std),
        ("policy_shock_std", policy_shock_std),
    ):
        if val < 0.0 or not math.isfinite(val):
            raise ValueError(f"{name} must be non-negative and finite, got {val}")

    rng = np.random.default_rng(seed)

    y_star_shocks = rng.normal(0.0, y_star_shock_std, size=n_quarters)
    r_star_shocks = rng.normal(0.0, r_star_shock_std, size=n_quarters)
    gap_shocks = rng.normal(0.0, output_gap_shock_std, size=n_quarters)
    pi_shocks = rng.normal(0.0, inflation_shock_std, size=n_quarters)
    policy_shocks = rng.normal(0.0, policy_shock_std, size=n_quarters)

    midpoint_idx = regime_midpoint * (n_quarters - 1)
    base_sigmoid = _sigmoid(-regime_steepness * midpoint_idx)
    regime_curve = np.array(
        [
            initial_r_star
            + regime_shift * (_sigmoid(regime_steepness * (t - midpoint_idx)) - base_sigmoid)
            for t in range(n_quarters)
        ],
        dtype=np.float64,
    )

    true_r_star = np.empty(n_quarters, dtype=np.float64)
    true_y_star = np.empty(n_quarters, dtype=np.float64)
    true_output_gap = np.empty(n_quarters, dtype=np.float64)
    core_inflation = np.empty(n_quarters, dtype=np.float64)
    nominal_rate = np.empty(n_quarters, dtype=np.float64)
    real_rate = np.empty(n_quarters, dtype=np.float64)
    log_gdp = np.empty(n_quarters, dtype=np.float64)

    r_star_stochastic = 0.0
    for t in range(n_quarters):
        if t > 0:
            r_star_stochastic += float(r_star_shocks[t])
        true_r_star[t] = float(regime_curve[t]) + r_star_stochastic

        if t == 0:
            true_y_star[t] = initial_log_gdp + float(y_star_shocks[0])
            true_output_gap[t] = float(gap_shocks[0])
            core_inflation[t] = inflation_target + float(pi_shocks[0])
        else:
            true_y_star[t] = true_y_star[t - 1] + trend_drift + float(y_star_shocks[t])
            gap_lag1 = true_output_gap[t - 1]
            gap_lag2 = true_output_gap[t - 2] if t >= 2 else 0.0
            real_rate_gap_lag1 = real_rate[t - 1] - true_r_star[t - 1]
            true_output_gap[t] = (
                1.15 * gap_lag1
                - 0.32 * gap_lag2
                - 0.15 * real_rate_gap_lag1
                + float(gap_shocks[t])
            )
            core_inflation[t] = (
                inflation_target
                + 0.72 * (core_inflation[t - 1] - inflation_target)
                + 0.16 * gap_lag1
                + float(pi_shocks[t])
            )

        log_gdp[t] = true_y_star[t] + true_output_gap[t]
        nominal_rate[t] = (
            true_r_star[t]
            + core_inflation[t]
            + 0.45 * (core_inflation[t] - inflation_target)
            + 0.40 * true_output_gap[t]
            + float(policy_shocks[t])
        )
        real_rate[t] = nominal_rate[t] - core_inflation[t]

    records = tuple(
        MacroRecord(
            quarter=_format_quarter(start_year, start_quarter, t),
            log_gdp=float(log_gdp[t]),
            core_inflation=float(core_inflation[t]),
            nominal_rate=float(nominal_rate[t]),
            real_rate=float(real_rate[t]),
            true_r_star=float(true_r_star[t]),
            true_y_star=float(true_y_star[t]),
            true_output_gap=float(true_output_gap[t]),
        )
        for t in range(n_quarters)
    )

    metadata = {
        "n_quarters": n_quarters,
        "seed": seed,
        "trend_drift": trend_drift,
        "y_star_shock_std": y_star_shock_std,
        "r_star_shock_std": r_star_shock_std,
        "output_gap_shock_std": output_gap_shock_std,
        "inflation_shock_std": inflation_shock_std,
        "policy_shock_std": policy_shock_std,
        "initial_r_star": initial_r_star,
        "regime_shift": regime_shift,
        "regime_midpoint": regime_midpoint,
        "regime_steepness": regime_steepness,
        "inflation_target": inflation_target,
        "start_quarter": _format_quarter(start_year, start_quarter, 0),
        "end_quarter": _format_quarter(start_year, start_quarter, n_quarters - 1),
        "units": {
            "log_gdp": "100 * ln(real GDP)",
            "rates_and_inflation": "annualized percentage points",
            "output_gap": "percentage points",
        },
    }
    return MacroSeries(metadata=metadata, records=records)


def save_fixture(series: MacroSeries, path: str | Path = DEFAULT_FIXTURE_PATH) -> Path:
    """Write a MacroSeries fixture to formatted JSON on disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(series.to_dict(), indent=2) + "\n", encoding="utf-8")
    return target


def load_fixture(path: str | Path | None = None) -> MacroSeries:
    """Load a MacroSeries fixture from JSON on disk."""
    target = Path(path) if path is not None else DEFAULT_FIXTURE_PATH
    payload = json.loads(target.read_text(encoding="utf-8"))
    return MacroSeries.from_dict(payload)
