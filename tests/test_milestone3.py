"""Milestone 3 tests: regime fixtures, synthetic playground, RMSE scaling, and CSV export."""

import csv
import io
import json
import math
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from neutral_rate.diagnostics import CSV_COLUMNS, build_estimate_payload, format_estimate_csv
from neutral_rate.server import create_server
from neutral_rate.synthetic import (
    FIXTURES_DIR,
    generate_playground_series,
    list_regimes,
    load_regime_fixture,
)


@pytest.fixture
def running_server():
    server = create_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


@pytest.mark.parametrize(
    "regime_id,filename",
    [
        ("great_moderation", "great_moderation.json"),
        ("inflation_shock", "inflation_shock.json"),
        ("zlb_regime", "zlb_regime.json"),
    ],
)
def test_regime_fixtures_exist_and_load(regime_id: str, filename: str) -> None:
    path = FIXTURES_DIR / filename
    assert path.exists(), f"Missing regime fixture {path}"

    series = load_regime_fixture(regime_id)
    assert len(series) >= 80
    assert series.metadata["regime"] == regime_id
    assert np.allclose(series.log_gdp, series.true_y_star + series.true_output_gap, atol=1e-12)
    assert np.allclose(series.real_rate, series.nominal_rate - series.core_inflation, atol=1e-12)


def test_regime_economic_characteristics() -> None:
    gm = load_regime_fixture("great_moderation")
    inf = load_regime_fixture("inflation_shock")
    zlb = load_regime_fixture("zlb_regime")

    assert float(np.std(gm.real_rate)) < float(np.std(inf.real_rate))
    assert float(np.max(inf.core_inflation)) > 5.0
    assert float(np.min(zlb.nominal_rate)) >= 0.125 - 1e-12
    assert int(np.sum(np.isclose(zlb.nominal_rate, 0.125, atol=1e-9))) >= 5


def test_same_seed_gives_identical_playground_series() -> None:
    s1 = generate_playground_series(drift=0.4, shock_volatility=0.3, n_quarters=96, seed=77)
    s2 = generate_playground_series(drift=0.4, shock_volatility=0.3, n_quarters=96, seed=77)
    s3 = generate_playground_series(drift=0.4, shock_volatility=0.3, n_quarters=96, seed=78)

    assert s1.quarters == s2.quarters
    assert np.array_equal(s1.real_rate, s2.real_rate)
    assert np.array_equal(s1.true_r_star, s2.true_r_star)
    assert np.array_equal(s1.log_gdp, s2.log_gdp)
    assert not np.allclose(s1.real_rate, s3.real_rate)


def test_rmse_falls_when_noise_drops() -> None:
    high_noise = generate_playground_series(drift=0.55, shock_volatility=0.90, n_quarters=120, seed=42)
    low_noise = generate_playground_series(drift=0.55, shock_volatility=0.10, n_quarters=120, seed=42)

    high_payload = build_estimate_payload(high_noise, lamb=1600.0, q=0.04, r=0.35)
    low_payload = build_estimate_payload(low_noise, lamb=1600.0, q=0.04, r=0.35)

    assert low_payload["diagnostics"]["r_star_rmse"] < high_payload["diagnostics"]["r_star_rmse"]
    assert low_payload["diagnostics"]["smoothed_r_star_rmse"] < high_payload["diagnostics"]["smoothed_r_star_rmse"]
    assert low_payload["diagnostics"]["mle_smoothed_r_star_rmse"] < high_payload["diagnostics"]["mle_smoothed_r_star_rmse"]


def test_csv_export_columns_and_values() -> None:
    series = load_regime_fixture("great_moderation")
    payload = build_estimate_payload(series, lamb=1600.0, q=0.04, r=0.35)
    csv_text = format_estimate_csv(payload)

    rows = list(csv.reader(io.StringIO(csv_text)))
    assert tuple(rows[0]) == CSV_COLUMNS
    assert rows[0] == ["date", "observed", "filtered", "smoothed", "ci_lower", "ci_upper", "taylor_gap"]
    assert len(rows) == len(series) + 1

    first_row = rows[1]
    assert first_row[0] == payload["quarters"][0]
    assert math.isclose(float(first_row[1]), payload["series"]["real_rate"][0], abs_tol=1e-5)
    assert math.isclose(float(first_row[2]), payload["series"]["filtered_r_star"][0], abs_tol=1e-5)
    assert math.isclose(float(first_row[3]), payload["series"]["smoothed_r_star"][0], abs_tol=1e-5)
    assert math.isclose(float(first_row[4]), payload["series"]["smoothed_r_star_lower"][0], abs_tol=1e-5)
    assert math.isclose(float(first_row[5]), payload["series"]["smoothed_r_star_upper"][0], abs_tol=1e-5)
    assert math.isclose(float(first_row[6]), payload["series"]["taylor_policy_gap"][0], abs_tol=1e-5)


def test_api_regimes_and_regime_estimate_endpoints(running_server: str) -> None:
    with urllib.request.urlopen(f"{running_server}/api/regimes") as resp:
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))

    ids = {item["id"] for item in data["regimes"]}
    assert {"baseline", "great_moderation", "inflation_shock", "zlb_regime"}.issubset(ids)

    for regime_id in ("great_moderation", "inflation_shock", "zlb_regime"):
        with urllib.request.urlopen(f"{running_server}/api/estimate?regime={regime_id}&lamb=1600&q=0.04&r=0.35") as r:
            assert r.status == 200
            payload = json.loads(r.read().decode("utf-8"))
        assert payload["metadata"]["regime"] == regime_id
        assert len(payload["quarters"]) == payload["params"]["n_quarters"]
        assert payload["diagnostics"]["smoothed_r_star_rmse"] >= 0.0

    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(f"{running_server}/api/estimate?regime=unknown_regime")
    assert exc_info.value.code == 400


def test_api_generate_reproducibility_and_noise_sensitivity(running_server: str) -> None:
    def post_generate(body: dict) -> dict:
        req = urllib.request.Request(
            f"{running_server}/api/generate",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            return json.loads(resp.read().decode("utf-8"))

    p1 = post_generate({"drift": 0.5, "shock_volatility": 0.4, "n_quarters": 80, "seed": 19})
    p2 = post_generate({"drift": 0.5, "shock_volatility": 0.4, "n_quarters": 80, "seed": 19})
    assert p1["quarters"] == p2["quarters"]
    assert p1["series"]["real_rate"] == p2["series"]["real_rate"]
    assert p1["series"]["smoothed_r_star"] == p2["series"]["smoothed_r_star"]
    assert p1["params"]["n_quarters"] == 80

    p_high = post_generate({"drift": 0.5, "shock_volatility": 0.95, "n_quarters": 120, "seed": 42})
    p_low = post_generate({"drift": 0.5, "shock_volatility": 0.10, "n_quarters": 120, "seed": 42})
    assert p_low["diagnostics"]["smoothed_r_star_rmse"] < p_high["diagnostics"]["smoothed_r_star_rmse"]
    assert p_low["diagnostics"]["r_star_rmse"] < p_high["diagnostics"]["r_star_rmse"]

    bad_req = urllib.request.Request(
        f"{running_server}/api/generate",
        data=json.dumps({"n_quarters": 5}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(bad_req)
    assert exc_info.value.code == 400


def test_api_export_csv_endpoints_and_workbench_controls(running_server: str) -> None:
    with urllib.request.urlopen(f"{running_server}/api/export.csv?regime=zlb_regime&lamb=1600&q=0.04&r=0.35") as resp:
        assert resp.status == 200
        assert "text/csv" in resp.headers.get("Content-Type", "")
        csv_text = resp.read().decode("utf-8")

    rows = list(csv.reader(io.StringIO(csv_text)))
    assert rows[0] == ["date", "observed", "filtered", "smoothed", "ci_lower", "ci_upper", "taylor_gap"]
    assert len(rows) == 101

    post_req = urllib.request.Request(
        f"{running_server}/api/export.csv",
        data=json.dumps({"drift": 0.6, "shock_volatility": 0.25, "n_quarters": 60, "seed": 11}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(post_req) as resp2:
        assert resp2.status == 200
        rows2 = list(csv.reader(io.StringIO(resp2.read().decode("utf-8"))))
    assert rows2[0] == ["date", "observed", "filtered", "smoothed", "ci_lower", "ci_upper", "taylor_gap"]
    assert len(rows2) == 61

    with urllib.request.urlopen(f"{running_server}/") as html_resp:
        html = html_resp.read().decode("utf-8")
    assert "https://" not in html
    for element_id in (
        'id="select-regime"',
        'id="playground-panel"',
        'id="input-drift"',
        'id="input-volatility"',
        'id="input-sample-size"',
        'id="input-pg-seed"',
        'id="btn-generate"',
        'id="playground-rmse"',
        'id="btn-export-csv"',
    ):
        assert element_id in html
