"""Synthetic quarterly macroeconomic data-generating process, regime fixtures, and I/O."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures"
DEFAULT_FIXTURE_PATH = FIXTURES_DIR / "synthetic_macro.json"

_BASE_POLICY_SHOCK_STD = 0.35
_BASE_OUTPUT_GAP_SHOCK_STD = 0.45
_BASE_INFLATION_SHOCK_STD = 0.30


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
    zlb_floor: float | None = None,
    inflation_pulse: tuple[int, int, float] | None = None,
    regime_id: str | None = None,
    regime_name: str | None = None,
    description: str | None = None,
) -> MacroSeries:
    """Generate a synthetic quarterly macroeconomic series with known latent states.

    Units follow standard macroeconomic convention: ``log_gdp`` and ``true_y_star``
    are ``100 * ln(real GDP)``, ``true_output_gap`` is in percentage points, and
    interest rates and core inflation are in annualized percentage points.
    """
    if n_quarters < 4:
        raise ValueError(f"n_quarters must be at least 4, got {n_quarters}")
    if not math.isfinite(trend_drift):
        raise ValueError(f"trend_drift must be finite, got {trend_drift}")
    for name, val in (
        ("y_star_shock_std", y_star_shock_std),
        ("r_star_shock_std", r_star_shock_std),
        ("output_gap_shock_std", output_gap_shock_std),
        ("inflation_shock_std", inflation_shock_std),
        ("policy_shock_std", policy_shock_std),
    ):
        if val < 0.0 or not math.isfinite(val):
            raise ValueError(f"{name} must be non-negative and finite, got {val}")
    if zlb_floor is not None and not math.isfinite(zlb_floor):
        raise ValueError(f"zlb_floor must be finite, got {zlb_floor}")

    rng = np.random.default_rng(seed)

    y_star_shocks = rng.normal(0.0, y_star_shock_std, size=n_quarters)
    r_star_shocks = rng.normal(0.0, r_star_shock_std, size=n_quarters)
    gap_shocks = rng.normal(0.0, output_gap_shock_std, size=n_quarters)
    pi_shocks = rng.normal(0.0, inflation_shock_std, size=n_quarters)
    policy_shocks = rng.normal(0.0, policy_shock_std, size=n_quarters)

    if inflation_pulse is not None:
        pulse_start, pulse_end, pulse_peak = inflation_pulse
        if pulse_end > pulse_start and pulse_peak != 0.0:
            center = 0.5 * (pulse_start + pulse_end)
            half_width = max(1.0, 0.5 * (pulse_end - pulse_start))
            for t in range(max(0, pulse_start), min(n_quarters, pulse_end + 1)):
                weight = math.cos(0.5 * math.pi * (t - center) / half_width)
                pi_shocks[t] += pulse_peak * max(0.0, weight)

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
        raw_nominal = (
            true_r_star[t]
            + core_inflation[t]
            + 0.45 * (core_inflation[t] - inflation_target)
            + 0.40 * true_output_gap[t]
            + float(policy_shocks[t])
        )
        if zlb_floor is not None:
            nominal_rate[t] = max(float(zlb_floor), raw_nominal)
        else:
            nominal_rate[t] = raw_nominal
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

    metadata: dict[str, Any] = {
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
    if zlb_floor is not None:
        metadata["zlb_floor"] = float(zlb_floor)
    if regime_id is not None:
        metadata["regime"] = regime_id
    if regime_name is not None:
        metadata["regime_name"] = regime_name
    if description is not None:
        metadata["description"] = description
    return MacroSeries(metadata=metadata, records=records)


def generate_playground_series(
    *,
    drift: float = 0.55,
    shock_volatility: float = 0.35,
    n_quarters: int = 120,
    seed: int = 42,
    r_star_shock_std: float | None = None,
    initial_r_star: float = 2.6,
    regime_shift: float = -1.6,
    zlb_floor: float | None = None,
) -> MacroSeries:
    """Generate a synthetic series from the simplified playground parameters.

    ``shock_volatility`` sets the policy-rate shock standard deviation and scales
    the cyclical output-gap and inflation noise proportionally so that lowering
    volatility reduces observation noise around the latent ``true_r_star``.
    """
    if not math.isfinite(shock_volatility) or shock_volatility < 0.0:
        raise ValueError(f"shock_volatility must be non-negative and finite, got {shock_volatility}")
    if r_star_shock_std is not None and (not math.isfinite(r_star_shock_std) or r_star_shock_std < 0.0):
        raise ValueError(f"r_star_shock_std must be non-negative and finite, got {r_star_shock_std}")

    scale = shock_volatility / _BASE_POLICY_SHOCK_STD
    eff_r_star_std = 0.14 if r_star_shock_std is None else float(r_star_shock_std)
    series = generate_synthetic_macro(
        n_quarters=n_quarters,
        seed=seed,
        trend_drift=drift,
        r_star_shock_std=eff_r_star_std,
        output_gap_shock_std=_BASE_OUTPUT_GAP_SHOCK_STD * scale,
        inflation_shock_std=_BASE_INFLATION_SHOCK_STD * scale,
        policy_shock_std=float(shock_volatility),
        initial_r_star=initial_r_star,
        regime_shift=regime_shift,
        zlb_floor=zlb_floor,
        regime_id="custom",
        regime_name="Synthetic Playground",
        description=f"Custom synthetic DGP (drift={drift:.2f}, vol={shock_volatility:.2f}, N={n_quarters}, seed={seed})",
    )
    series.metadata["shock_volatility"] = float(shock_volatility)
    return series


REGIME_SPECS: dict[str, dict[str, Any]] = {
    "baseline": {
        "id": "baseline",
        "name": "Baseline (1995-2024)",
        "filename": "synthetic_macro.json",
        "description": "120-quarter baseline series with secular decline in r* and standard cyclical volatility.",
        "generator_kwargs": {
            "n_quarters": 120,
            "seed": 42,
            "trend_drift": 0.55,
            "y_star_shock_std": 0.25,
            "r_star_shock_std": 0.14,
            "output_gap_shock_std": 0.45,
            "inflation_shock_std": 0.30,
            "policy_shock_std": 0.35,
            "initial_r_star": 2.6,
            "regime_shift": -1.6,
            "regime_midpoint": 0.55,
            "regime_steepness": 0.12,
            "inflation_target": 2.0,
            "start_year": 1995,
            "start_quarter": 1,
        },
    },
    "great_moderation": {
        "id": "great_moderation",
        "name": "Great Moderation",
        "filename": "great_moderation.json",
        "description": "Low-volatility expansion (1985-2007) with anchored inflation and a mild, steady decline in r*.",
        "generator_kwargs": {
            "n_quarters": 92,
            "seed": 101,
            "trend_drift": 0.65,
            "y_star_shock_std": 0.14,
            "r_star_shock_std": 0.07,
            "output_gap_shock_std": 0.22,
            "inflation_shock_std": 0.15,
            "policy_shock_std": 0.18,
            "initial_r_star": 2.8,
            "regime_shift": -0.5,
            "regime_midpoint": 0.60,
            "regime_steepness": 0.10,
            "inflation_target": 2.0,
            "start_year": 1985,
            "start_quarter": 1,
        },
    },
    "inflation_shock": {
        "id": "inflation_shock",
        "name": "Inflation Shock",
        "filename": "inflation_shock.json",
        "description": "Supply-driven inflation surge with elevated macro volatility and aggressive policy tightening.",
        "generator_kwargs": {
            "n_quarters": 100,
            "seed": 202,
            "trend_drift": 0.45,
            "y_star_shock_std": 0.35,
            "r_star_shock_std": 0.18,
            "output_gap_shock_std": 0.65,
            "inflation_shock_std": 0.55,
            "policy_shock_std": 0.55,
            "initial_r_star": 2.0,
            "regime_shift": 1.4,
            "regime_midpoint": 0.45,
            "regime_steepness": 0.18,
            "inflation_target": 2.0,
            "start_year": 1970,
            "start_quarter": 1,
            "inflation_pulse": (26, 46, 1.35),
        },
    },
    "zlb_regime": {
        "id": "zlb_regime",
        "name": "Zero Lower Bound (ZLB)",
        "filename": "zlb_regime.json",
        "description": "Sharp secular decline in r* and disinflationary slump pushing nominal rates against the 0.125% lower bound.",
        "generator_kwargs": {
            "n_quarters": 100,
            "seed": 303,
            "trend_drift": 0.35,
            "y_star_shock_std": 0.28,
            "r_star_shock_std": 0.12,
            "output_gap_shock_std": 0.55,
            "inflation_shock_std": 0.25,
            "policy_shock_std": 0.25,
            "initial_r_star": 2.2,
            "regime_shift": -3.1,
            "regime_midpoint": 0.38,
            "regime_steepness": 0.22,
            "inflation_target": 1.6,
            "start_year": 2000,
            "start_quarter": 1,
            "zlb_floor": 0.125,
            "inflation_pulse": (34, 58, -0.45),
        },
    },
}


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


def load_regime_fixture(regime_id: str, fixtures_dir: str | Path | None = None) -> MacroSeries:
    """Load a named regime fixture from disk, falling back to deterministic generation if missing."""
    if regime_id not in REGIME_SPECS:
        valid = ", ".join(sorted(REGIME_SPECS))
        raise ValueError(f"Unknown regime '{regime_id}'. Available regimes: {valid}")
    spec = REGIME_SPECS[regime_id]
    base_dir = Path(fixtures_dir) if fixtures_dir is not None else FIXTURES_DIR
    path = base_dir / spec["filename"]
    if path.exists():
        series = load_fixture(path)
        series.metadata.setdefault("regime", spec["id"])
        series.metadata.setdefault("regime_name", spec["name"])
        series.metadata.setdefault("description", spec["description"])
        return series
    kwargs = dict(spec["generator_kwargs"])
    if regime_id != "baseline":
        kwargs["regime_id"] = spec["id"]
        kwargs["regime_name"] = spec["name"]
        kwargs["description"] = spec["description"]
    return generate_synthetic_macro(**kwargs)


def list_regimes(fixtures_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Return metadata summaries for all registered regime fixtures."""
    base_dir = Path(fixtures_dir) if fixtures_dir is not None else FIXTURES_DIR
    regimes: list[dict[str, Any]] = []
    for regime_id, spec in REGIME_SPECS.items():
        series = load_regime_fixture(regime_id, fixtures_dir=base_dir)
        meta = series.metadata
        regimes.append(
            {
                "id": spec["id"],
                "name": spec["name"],
                "description": spec["description"],
                "filename": spec["filename"],
                "n_quarters": len(series),
                "start_quarter": meta.get("start_quarter", series.quarters[0]),
                "end_quarter": meta.get("end_quarter", series.quarters[-1]),
                "seed": meta.get("seed"),
                "trend_drift": meta.get("trend_drift"),
                "policy_shock_std": meta.get("policy_shock_std"),
                "r_star_shock_std": meta.get("r_star_shock_std"),
                "initial_r_star": meta.get("initial_r_star"),
                "regime_shift": meta.get("regime_shift"),
                "zlb_floor": meta.get("zlb_floor"),
            }
        )
    return regimes


def generate_regime_fixtures(fixtures_dir: str | Path | None = None) -> dict[str, Path]:
    """Generate and save the three Milestone 3 regime fixtures on disk."""
    base_dir = Path(fixtures_dir) if fixtures_dir is not None else FIXTURES_DIR
    written: dict[str, Path] = {}
    for regime_id in ("great_moderation", "inflation_shock", "zlb_regime"):
        spec = REGIME_SPECS[regime_id]
        kwargs = dict(spec["generator_kwargs"])
        kwargs["regime_id"] = spec["id"]
        kwargs["regime_name"] = spec["name"]
        kwargs["description"] = spec["description"]
        series = generate_synthetic_macro(**kwargs)
        written[regime_id] = save_fixture(series, base_dir / spec["filename"])
    return written
