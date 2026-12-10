"""Integration tests for the HTTP diagnostic workbench server."""

import json
import threading
import urllib.error
import urllib.request

import pytest

from neutral_rate.server import create_server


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


def test_root_returns_html_with_svg_charts(running_server: str) -> None:
    with urllib.request.urlopen(f"{running_server}/") as resp:
        assert resp.status == 200
        content_type = resp.headers.get("Content-Type", "")
        assert "text/html" in content_type
        html = resp.read().decode("utf-8")

    assert "<svg" in html
    assert 'id="chart-rstar"' in html
    assert 'id="chart-gap"' in html
    assert 'id="chart-innov"' in html


def test_api_series_returns_baseline_fixture(running_server: str) -> None:
    with urllib.request.urlopen(f"{running_server}/api/series") as resp:
        assert resp.status == 200
        payload = json.loads(resp.read().decode("utf-8"))

    assert payload["metadata"]["seed"] == 42
    assert len(payload["records"]) == 120
    first = payload["records"][0]
    assert {
        "quarter",
        "log_gdp",
        "core_inflation",
        "nominal_rate",
        "real_rate",
        "true_r_star",
        "true_y_star",
        "true_output_gap",
    }.issubset(first.keys())


def test_api_estimate_returns_filtered_series_and_diagnostics(running_server: str) -> None:
    url = f"{running_server}/api/estimate?lamb=1600&q=0.04&r=0.35&seed=42"
    with urllib.request.urlopen(url) as resp:
        assert resp.status == 200
        payload = json.loads(resp.read().decode("utf-8"))

    assert payload["params"] == {
        "lamb": 1600.0,
        "q": 0.04,
        "r": 0.35,
        "seed": 42,
        "n_quarters": 120,
    }
    assert len(payload["quarters"]) == 120
    assert len(payload["series"]["filtered_r_star"]) == 120
    assert len(payload["series"]["hp_cycle"]) == 120
    assert len(payload["series"]["innovations"]) == 120
    assert len(payload["series"]["real_rate_gap"]) == 120

    diag = payload["diagnostics"]
    for key in (
        "r_star_rmse",
        "r_star_mae",
        "output_gap_rmse",
        "output_gap_mae",
        "log_likelihood",
        "concentrated_log_likelihood",
        "innovation_mean",
        "innovation_std",
        "innovation_lag1_autocorr",
        "ljung_box_q",
        "ljung_box_p_value",
    ):
        assert key in diag
        assert isinstance(diag[key], float)

    # Custom seed dynamically generates a different synthetic series.
    with urllib.request.urlopen(f"{running_server}/api/estimate?lamb=800&q=0.1&r=0.5&seed=7") as resp2:
        assert resp2.status == 200
        payload2 = json.loads(resp2.read().decode("utf-8"))
    assert payload2["params"]["seed"] == 7
    assert payload2["series"]["real_rate"] != payload["series"]["real_rate"]


@pytest.mark.parametrize(
    "query",
    [
        "lamb=-1",
        "q=not_a_number",
        "r=0",
        "r=-0.5",
        "r=nan",
        "seed=-3",
        "seed=3.5",
    ],
)
def test_api_estimate_rejects_invalid_query_params(running_server: str, query: str) -> None:
    req = urllib.request.Request(f"{running_server}/api/estimate?{query}")
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(req)
    assert exc_info.value.code == 400
    body = json.loads(exc_info.value.read().decode("utf-8"))
    assert "error" in body


def test_unknown_route_returns_404(running_server: str) -> None:
    req = urllib.request.Request(f"{running_server}/api/missing")
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(req)
    assert exc_info.value.code == 404


def test_root_workbench_has_zero_cdn_and_milestone2_panels(running_server: str) -> None:
    with urllib.request.urlopen(f"{running_server}/") as resp:
        assert resp.status == 200
        html = resp.read().decode("utf-8")

    assert "https://" not in html
    assert "<script src=" not in html
    assert '<link rel="stylesheet"' not in html

    for element_id in (
        'id="chart-rstar"',
        'id="chart-gap"',
        'id="chart-taylor"',
        'id="chart-innov"',
        'id="chart-acf"',
        'id="ro-date"',
        'id="ro-obs"',
        'id="ro-smooth"',
        'id="ro-ci"',
        'id="ro-taylor"',
        'id="metric-snr"',
        'id="metric-mle-ll"',
        'id="metric-lb"',
        'id="metric-jb"',
        'id="btn-mle"',
    ):
        assert element_id in html


def test_api_mle_and_extended_series_payload(running_server: str) -> None:
    with urllib.request.urlopen(f"{running_server}/api/estimate?lamb=1600&q=0.04&r=0.35&seed=42") as resp:
        assert resp.status == 200
        payload = json.loads(resp.read().decode("utf-8"))

    for key in (
        "real_rate_hp_trend",
        "smoothed_r_star",
        "smoothed_r_star_lower",
        "smoothed_r_star_upper",
        "taylor_nominal_rate",
        "taylor_policy_gap",
        "standardized_innovations",
    ):
        assert len(payload["series"][key]) == 120

    assert len(payload["residual_diagnostics"]["acf"]) == 13
    assert payload["mle"]["local_level"]["signal_to_noise"] > 0.0

    with urllib.request.urlopen(f"{running_server}/api/mle?lamb=1600&seed=42") as mle_resp:
        assert mle_resp.status == 200
        mle_payload = json.loads(mle_resp.read().decode("utf-8"))

    assert mle_payload["params"]["seed"] == 42
    assert mle_payload["params"]["q"] >= 0.0
    assert mle_payload["params"]["r"] > 0.0
