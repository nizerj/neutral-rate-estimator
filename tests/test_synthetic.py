"""Tests for synthetic macroeconomic data generation and fixture I/O."""

import numpy as np
import pytest

from neutral_rate.synthetic import (
    DEFAULT_FIXTURE_PATH,
    generate_synthetic_macro,
    load_fixture,
    save_fixture,
)


def test_reproducibility_and_seed_sensitivity() -> None:
    s1 = generate_synthetic_macro(n_quarters=80, seed=42)
    s2 = generate_synthetic_macro(n_quarters=80, seed=42)
    s3 = generate_synthetic_macro(n_quarters=80, seed=99)

    assert s1.quarters == s2.quarters
    assert np.array_equal(s1.log_gdp, s2.log_gdp)
    assert np.array_equal(s1.real_rate, s2.real_rate)
    assert np.array_equal(s1.true_r_star, s2.true_r_star)
    assert not np.allclose(s1.real_rate, s3.real_rate)


def test_shapes_quarters_and_exact_identities() -> None:
    series = generate_synthetic_macro(n_quarters=100, seed=11, start_year=2000, start_quarter=3)

    assert len(series) == 100
    assert series.quarters[0] == "2000Q3"
    assert series.quarters[1] == "2000Q4"
    assert series.quarters[2] == "2001Q1"
    assert series.log_gdp.shape == (100,)
    assert series.real_rate.shape == (100,)

    assert np.allclose(
        series.log_gdp,
        series.true_y_star + series.true_output_gap,
        atol=1e-12,
    )
    assert np.allclose(
        series.real_rate,
        series.nominal_rate - series.core_inflation,
        atol=1e-12,
    )


def test_output_gap_stationarity_and_r_star_regime_shift() -> None:
    series = generate_synthetic_macro(n_quarters=160, seed=7, regime_shift=-1.8)

    gap = series.true_output_gap
    assert np.all(np.isfinite(gap))
    assert np.max(np.abs(gap)) < 8.0
    assert abs(float(np.mean(gap))) < 1.0

    # Smooth downward shift lowers average r* in the second half relative to the first.
    first_half = float(np.mean(series.true_r_star[:40]))
    second_half = float(np.mean(series.true_r_star[-40:]))
    assert second_half < first_half - 0.8


def test_fixture_roundtrip_and_default_fixture_match(tmp_path) -> None:
    expected = generate_synthetic_macro(n_quarters=120, seed=42)
    loaded_default = load_fixture(DEFAULT_FIXTURE_PATH)

    assert len(loaded_default) == 120
    assert loaded_default.quarters == expected.quarters
    assert np.allclose(loaded_default.log_gdp, expected.log_gdp, atol=1e-12)
    assert np.allclose(loaded_default.real_rate, expected.real_rate, atol=1e-12)
    assert np.allclose(loaded_default.true_r_star, expected.true_r_star, atol=1e-12)

    out_path = tmp_path / "custom_fixture.json"
    save_fixture(expected, out_path)
    reloaded = load_fixture(out_path)
    assert reloaded == expected


def test_invalid_generator_arguments() -> None:
    with pytest.raises(ValueError):
        generate_synthetic_macro(n_quarters=3)
    with pytest.raises(ValueError):
        generate_synthetic_macro(r_star_shock_std=-0.1)
