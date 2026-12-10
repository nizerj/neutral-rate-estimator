"""Local HTTP server and zero-dependency SVG diagnostic workbench."""

from __future__ import annotations

import argparse
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import threading
from typing import Any
from urllib.parse import parse_qs, urlparse
import webbrowser

from neutral_rate.diagnostics import build_estimate_payload
from neutral_rate.filters import optimize_local_level_mle
from neutral_rate.synthetic import DEFAULT_FIXTURE_PATH, MacroSeries, generate_synthetic_macro, load_fixture

WORKBENCH_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Neutral Rate Estimator — Diagnostic Workbench</title>
  <style>
    :root {
      --bg: #0f1419;
      --panel: #161d26;
      --panel-border: #263241;
      --text: #e6edf3;
      --muted: #8b9bb0;
      --accent: #38bdf8;
      --green: #34d399;
      --amber: #fbbf24;
      --rose: #fb7185;
      --grid: #222d3a;
      --error: #f87171;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }
    header {
      padding: 18px 24px;
      border-bottom: 1px solid var(--panel-border);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: baseline;
      gap: 12px;
      background: #111820;
    }
    header h1 {
      margin: 0;
      font-size: 1.25rem;
      font-weight: 600;
      letter-spacing: -0.01em;
    }
    header .subtitle {
      color: var(--muted);
      font-size: 0.875rem;
    }
    main {
      max-width: 1280px;
      margin: 0 auto;
      padding: 20px 24px 36px;
      display: grid;
      gap: 18px;
    }
    .controls {
      background: var(--panel);
      border: 1px solid var(--panel-border);
      border-radius: 10px;
      padding: 16px 18px;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 14px;
      align-items: end;
    }
    .field label {
      display: block;
      font-size: 0.78rem;
      color: var(--muted);
      margin-bottom: 6px;
      font-weight: 500;
    }
    .field input {
      width: 100%;
      background: #0d131a;
      border: 1px solid var(--panel-border);
      color: var(--text);
      border-radius: 6px;
      padding: 8px 10px;
      font-size: 0.9rem;
    }
    .field input:focus {
      outline: 2px solid var(--accent);
      outline-offset: -1px;
    }
    .actions {
      display: flex;
      gap: 10px;
    }
    button {
      background: var(--accent);
      color: #081018;
      border: 0;
      border-radius: 6px;
      padding: 9px 16px;
      font-size: 0.88rem;
      font-weight: 600;
      cursor: pointer;
    }
    button.secondary {
      background: #222e3c;
      color: var(--text);
    }
    #status-bar {
      font-size: 0.85rem;
      color: var(--muted);
      min-height: 1.2em;
    }
    #status-bar.error {
      color: var(--error);
    }
    .metrics {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 12px;
    }
    .metric-card {
      background: var(--panel);
      border: 1px solid var(--panel-border);
      border-radius: 10px;
      padding: 12px 14px;
    }
    .metric-card .label {
      font-size: 0.75rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .metric-card .value {
      margin-top: 4px;
      font-size: 1.25rem;
      font-weight: 600;
      font-variant-numeric: tabular-nums;
    }
    .chart-card {
      background: var(--panel);
      border: 1px solid var(--panel-border);
      border-radius: 10px;
      padding: 16px 18px 12px;
    }
    .chart-header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin-bottom: 10px;
    }
    .chart-title {
      font-size: 0.98rem;
      font-weight: 600;
    }
    .legend {
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      font-size: 0.8rem;
      color: var(--muted);
    }
    .legend-item {
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }
    .swatch {
      width: 12px;
      height: 3px;
      border-radius: 2px;
      display: inline-block;
    }
    .swatch-band {
      width: 12px;
      height: 10px;
      border-radius: 2px;
      display: inline-block;
      opacity: 0.35;
    }
    svg.chart {
      width: 100%;
      height: auto;
      display: block;
      background: #10161d;
      border-radius: 6px;
    }
  </style>
</head>
<body>
  <header>
    <h1>Neutral Rate Estimator (r*) — Diagnostic Workbench</h1>
    <div class="subtitle">HP Trend-Cycle &amp; Univariate Local-Level Kalman Filter</div>
  </header>
  <main>
    <section class="controls" aria-label="Estimator parameters">
      <div class="field">
        <label for="input-lamb">HP Smoothing (&lambda;)</label>
        <input id="input-lamb" type="number" step="50" min="0" value="1600" />
      </div>
      <div class="field">
        <label for="input-q">State Variance q (&sigma;&sup2;<sub>&eta;</sub>)</label>
        <input id="input-q" type="number" step="0.01" min="0" value="0.04" />
      </div>
      <div class="field">
        <label for="input-r">Observation Variance r (&sigma;&sup2;<sub>&epsilon;</sub>)</label>
        <input id="input-r" type="number" step="0.05" min="0.0001" value="0.35" />
      </div>
      <div class="field">
        <label for="input-seed">Synthetic Seed</label>
        <input id="input-seed" type="number" step="1" min="0" value="42" />
      </div>
      <div class="actions">
        <button id="btn-run" type="button">Estimate</button>
        <button id="btn-reset" type="button" class="secondary">Reset</button>
      </div>
    </section>

    <div id="status-bar">Loading baseline diagnostics...</div>

    <section class="metrics" aria-label="Diagnostic summary">
      <div class="metric-card">
        <div class="label">r* RMSE (pp)</div>
        <div class="value" id="metric-rstar-rmse">--</div>
      </div>
      <div class="metric-card">
        <div class="label">Output Gap RMSE (pp)</div>
        <div class="value" id="metric-gap-rmse">--</div>
      </div>
      <div class="metric-card">
        <div class="label">Log-Likelihood</div>
        <div class="value" id="metric-ll">--</div>
      </div>
      <div class="metric-card">
        <div class="label">Innovation Lag-1 ACF</div>
        <div class="value" id="metric-acf">--</div>
      </div>
      <div class="metric-card">
        <div class="label">Ljung-Box Q (p-val)</div>
        <div class="value" id="metric-lb">--</div>
      </div>
      <div class="metric-card">
        <div class="label">MLE Log-Likelihood</div>
        <div class="value" id="metric-mle-ll">--</div>
      </div>
      <div class="metric-card">
        <div class="label">Jarque-Bera (p-val)</div>
        <div class="value" id="metric-jb">--</div>
      </div>
    </section>

    <section class="chart-card">
      <div class="chart-header">
        <div class="chart-title">1. Ex-Post Real Rate, True r*, Filtered r*, and RTS Smoothed r* (&plusmn;1.96&sigma;)</div>
        <div class="legend">
          <span class="legend-item"><span class="swatch" style="background:#8b9bb0"></span>Real Policy Rate</span>
          <span class="legend-item"><span class="swatch" style="background:#34d399"></span>True Latent r*</span>
          <span class="legend-item"><span class="swatch" style="background:#38bdf8"></span>Filtered r*</span>
          <span class="legend-item"><span class="swatch" style="background:#c084fc"></span>RTS Smoothed r*</span>
          <span class="legend-item"><span class="swatch-band" style="background:#c084fc"></span>95% Smoothed Band</span>
        </div>
      </div>
      <svg id="chart-rstar" class="chart" viewBox="0 0 960 270" role="img" aria-label="Real policy rate and filtered r-star chart"></svg>
    </section>

    <section class="chart-card">
      <div class="chart-header">
        <div class="chart-title">2. Output Gap: HP Filter Cycle vs. True Latent Output Gap</div>
        <div class="legend">
          <span class="legend-item"><span class="swatch" style="background:#34d399"></span>True Output Gap</span>
          <span class="legend-item"><span class="swatch" style="background:#fbbf24"></span>HP Filter Cycle</span>
        </div>
      </div>
      <svg id="chart-gap" class="chart" viewBox="0 0 960 250" role="img" aria-label="Output gap chart"></svg>
    </section>

    <section class="chart-card">
      <div class="chart-header">
        <div class="chart-title">3. One-Step-Ahead Kalman Innovations (t &ge; 1)</div>
        <div class="legend">
          <span class="legend-item"><span class="swatch" style="background:#fb7185"></span>Innovation v<sub>t</sub></span>
          <span class="legend-item"><span class="swatch-band" style="background:#fb7185"></span>&plusmn;1.96&radic;F<sub>t</sub></span>
        </div>
      </div>
      <svg id="chart-innov" class="chart" viewBox="0 0 960 240" role="img" aria-label="Kalman filter innovations chart"></svg>
    </section>

    <section class="chart-card">
      <div class="chart-header">
        <div class="chart-title">4. Taylor-Rule Nominal Policy-Rate Benchmark vs. Actual Nominal Rate</div>
        <div class="legend">
          <span class="legend-item"><span class="swatch" style="background:#8b9bb0"></span>Nominal Policy Rate</span>
          <span class="legend-item"><span class="swatch" style="background:#f59e0b"></span>Taylor-Rule Benchmark</span>
        </div>
      </div>
      <svg id="chart-taylor" class="chart" viewBox="0 0 960 240" role="img" aria-label="Taylor rule policy rate benchmark chart"></svg>
    </section>
  </main>

  <script>
    (function () {
      const SVG_NS = "http://www.w3.org/2000/svg";
      const DEFAULTS = { lamb: 1600, q: 0.04, r: 0.35, seed: 42 };

      function el(tag, attrs, parent) {
        const node = document.createElementNS(SVG_NS, tag);
        for (const [k, v] of Object.entries(attrs || {})) {
          node.setAttribute(k, String(v));
        }
        if (parent) parent.appendChild(node);
        return node;
      }

      function drawChart(svgId, width, height, quarters, seriesList, bandSpec) {
        const svg = document.getElementById(svgId);
        while (svg.firstChild) svg.removeChild(svg.firstChild);

        const pad = { top: 18, right: 20, bottom: 30, left: 54 };
        const plotW = width - pad.left - pad.right;
        const plotH = height - pad.top - pad.bottom;

        const allVals = [];
        for (const s of seriesList) {
          for (const v of s.values) {
            if (Number.isFinite(v)) allVals.push(v);
          }
        }
        if (bandSpec) {
          for (const v of bandSpec.upper) if (Number.isFinite(v)) allVals.push(v);
          for (const v of bandSpec.lower) if (Number.isFinite(v)) allVals.push(v);
        }

        let yMin = Math.min(...allVals);
        let yMax = Math.max(...allVals);
        if (yMin === yMax) {
          yMin -= 1;
          yMax += 1;
        }
        const yMargin = (yMax - yMin) * 0.08;
        yMin -= yMargin;
        yMax += yMargin;

        const n = quarters.length;
        const xScale = (i) => pad.left + (n > 1 ? (i / (n - 1)) * plotW : plotW / 2);
        const yScale = (y) => pad.top + ((yMax - y) / (yMax - yMin)) * plotH;

        const gridTicks = 5;
        for (let g = 0; g <= gridTicks; g++) {
          const val = yMin + (g / gridTicks) * (yMax - yMin);
          const y = yScale(val);
          el("line", {
            x1: pad.left, y1: y.toFixed(1), x2: width - pad.right, y2: y.toFixed(1),
            stroke: "#222d3a", "stroke-width": 1
          }, svg);
          const txt = el("text", {
            x: pad.left - 8, y: (y + 4).toFixed(1),
            fill: "#8b9bb0", "font-size": 11, "text-anchor": "end"
          }, svg);
          txt.textContent = val.toFixed(2);
        }

        if (yMin < 0 && yMax > 0) {
          const y0 = yScale(0);
          el("line", {
            x1: pad.left, y1: y0.toFixed(1), x2: width - pad.right, y2: y0.toFixed(1),
            stroke: "#39485a", "stroke-width": 1, "stroke-dasharray": "4 4"
          }, svg);
        }

        const xStep = Math.max(1, Math.floor(n / 8));
        for (let i = 0; i < n; i += xStep) {
          const x = xScale(i);
          el("line", {
            x1: x.toFixed(1), y1: pad.top, x2: x.toFixed(1), y2: height - pad.bottom,
            stroke: "#1a232e", "stroke-width": 1
          }, svg);
          const txt = el("text", {
            x: x.toFixed(1), y: height - 10,
            fill: "#8b9bb0", "font-size": 11, "text-anchor": "middle"
          }, svg);
          txt.textContent = quarters[i];
        }

        if (bandSpec) {
          const pts = [];
          for (let i = 0; i < n; i++) {
            pts.push(`${xScale(i).toFixed(2)},${yScale(bandSpec.upper[i]).toFixed(2)}`);
          }
          for (let i = n - 1; i >= 0; i--) {
            pts.push(`${xScale(i).toFixed(2)},${yScale(bandSpec.lower[i]).toFixed(2)}`);
          }
          el("polygon", {
            points: pts.join(" "),
            fill: bandSpec.color,
            "fill-opacity": 0.18,
            stroke: "none"
          }, svg);
        }

        for (const s of seriesList) {
          const d = s.values.map((v, i) => {
            const cmd = i === 0 ? "M" : "L";
            return `${cmd}${xScale(i).toFixed(2)},${yScale(v).toFixed(2)}`;
          }).join(" ");
          const attrs = {
            d,
            fill: "none",
            stroke: s.color,
            "stroke-width": s.width || 2,
            "stroke-linejoin": "round",
            "stroke-linecap": "round"
          };
          if (s.dash) attrs["stroke-dasharray"] = s.dash;
          el("path", attrs, svg);
        }
      }

      async function runEstimate() {
        const status = document.getElementById("status-bar");
        const lamb = document.getElementById("input-lamb").value;
        const q = document.getElementById("input-q").value;
        const r = document.getElementById("input-r").value;
        const seed = document.getElementById("input-seed").value;

        const qs = new URLSearchParams({ lamb, q, r, seed });
        status.className = "";
        status.textContent = "Estimating state-space filter...";

        try {
          const resp = await fetch(`/api/estimate?${qs.toString()}`);
          const payload = await resp.json();
          if (!resp.ok) {
            throw new Error(payload.error || `HTTP ${resp.status}`);
          }

          const d = payload.diagnostics;
          document.getElementById("metric-rstar-rmse").textContent = d.r_star_rmse.toFixed(3);
          document.getElementById("metric-gap-rmse").textContent = d.output_gap_rmse.toFixed(3);
          document.getElementById("metric-ll").textContent = d.log_likelihood.toFixed(2);
          document.getElementById("metric-acf").textContent = d.innovation_lag1_autocorr.toFixed(3);
          document.getElementById("metric-lb").textContent = `${d.ljung_box_q.toFixed(2)} (${d.ljung_box_p_value.toFixed(3)})`;
          document.getElementById("metric-mle-ll").textContent = d.mle_log_likelihood.toFixed(2);
          document.getElementById("metric-jb").textContent = `${d.jarque_bera_stat.toFixed(2)} (${d.jarque_bera_p_value.toFixed(3)})`;

          const quarters = payload.quarters;
          const ser = payload.series;

          drawChart(
            "chart-rstar", 960, 270, quarters,
            [
              { values: ser.real_rate, color: "#8b9bb0", width: 1.4, dash: "3 3" },
              { values: ser.true_r_star, color: "#34d399", width: 2.0 },
              { values: ser.filtered_r_star, color: "#38bdf8", width: 1.8 },
              { values: ser.smoothed_r_star, color: "#c084fc", width: 2.3 }
            ],
            { upper: ser.smoothed_r_star_upper, lower: ser.smoothed_r_star_lower, color: "#c084fc" }
          );

          drawChart(
            "chart-gap", 960, 250, quarters,
            [
              { values: ser.true_output_gap, color: "#34d399", width: 2.0 },
              { values: ser.hp_cycle, color: "#fbbf24", width: 2.0 }
            ],
            null
          );

          const innovQ = quarters.slice(1);
          const innovVals = ser.innovations.slice(1);
          const innovUpper = ser.innovation_band.slice(1);
          const innovLower = innovUpper.map((v) => -v);
          drawChart(
            "chart-innov", 960, 240, innovQ,
            [{ values: innovVals, color: "#fb7185", width: 1.8 }],
            { upper: innovUpper, lower: innovLower, color: "#fb7185" }
          );

          drawChart(
            "chart-taylor", 960, 240, quarters,
            [
              { values: ser.nominal_rate, color: "#8b9bb0", width: 1.6, dash: "3 3" },
              { values: ser.taylor_nominal_rate, color: "#f59e0b", width: 2.1 }
            ],
            null
          );

          status.textContent = `Updated (${payload.params.n_quarters} quarters, seed=${payload.params.seed}, lambda=${payload.params.lamb}, q=${payload.params.q}, r=${payload.params.r}).`;
        } catch (err) {
          status.className = "error";
          status.textContent = `Error: ${err.message}`;
        }
      }

      document.getElementById("btn-run").addEventListener("click", runEstimate);
      document.getElementById("btn-reset").addEventListener("click", () => {
        document.getElementById("input-lamb").value = DEFAULTS.lamb;
        document.getElementById("input-q").value = DEFAULTS.q;
        document.getElementById("input-r").value = DEFAULTS.r;
        document.getElementById("input-seed").value = DEFAULTS.seed;
        runEstimate();
      });

      for (const id of ["input-lamb", "input-q", "input-r", "input-seed"]) {
        document.getElementById(id).addEventListener("change", runEstimate);
      }

      runEstimate();
    })();
  </script>
</body>
</html>
"""


def _parse_float_param(
    query: dict[str, list[str]],
    name: str,
    default: float,
    *,
    allow_zero: bool,
) -> float:
    if name not in query:
        return default
    raw = query[name][-1]
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"Parameter '{name}' must be a finite number, got '{raw}'") from exc
    if not math.isfinite(value):
        raise ValueError(f"Parameter '{name}' must be finite, got '{raw}'")
    if allow_zero and value < 0.0:
        raise ValueError(f"Parameter '{name}' must be >= 0, got {value}")
    if not allow_zero and value <= 0.0:
        raise ValueError(f"Parameter '{name}' must be > 0, got {value}")
    return value


def _parse_seed_param(query: dict[str, list[str]], default: int = 42) -> int:
    if "seed" not in query:
        return default
    raw = query["seed"][-1]
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"Parameter 'seed' must be an integer, got '{raw}'") from exc
    if value < 0:
        raise ValueError(f"Parameter 'seed' must be >= 0, got {value}")
    return value


class DiagnosticRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the neutral-rate diagnostic workbench."""

    def __init__(
        self,
        *args: Any,
        fixture_series: MacroSeries,
        **kwargs: Any,
    ) -> None:
        self.fixture_series = fixture_series
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress stderr access logging during automated tests and clean runs.
        return

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status: HTTPStatus, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _resolve_series(self, seed: int) -> MacroSeries:
        fixture_seed = int(self.fixture_series.metadata.get("seed", 42))
        if seed == fixture_seed:
            return self.fixture_series
        return generate_synthetic_macro(
            n_quarters=len(self.fixture_series),
            seed=seed,
        )

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/":
            self._send_html(HTTPStatus.OK, WORKBENCH_HTML)
            return

        if path == "/api/series":
            self._send_json(HTTPStatus.OK, self.fixture_series.to_dict())
            return

        if path == "/api/estimate":
            query = parse_qs(parsed.query, keep_blank_values=True)
            try:
                lamb = _parse_float_param(query, "lamb", 1600.0, allow_zero=True)
                q = _parse_float_param(query, "q", 0.04, allow_zero=True)
                r = _parse_float_param(query, "r", 0.35, allow_zero=False)
                fixture_seed = int(self.fixture_series.metadata.get("seed", 42))
                seed = _parse_seed_param(query, default=fixture_seed)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            series = self._resolve_series(seed)
            payload = build_estimate_payload(series, lamb=lamb, q=q, r=r)
            self._send_json(HTTPStatus.OK, payload)
            return

        if path == "/api/mle":
            query = parse_qs(parsed.query, keep_blank_values=True)
            try:
                lamb = _parse_float_param(query, "lamb", 1600.0, allow_zero=True)
                fixture_seed = int(self.fixture_series.metadata.get("seed", 42))
                seed = _parse_seed_param(query, default=fixture_seed)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            series = self._resolve_series(seed)
            ll_mle = optimize_local_level_mle(series.real_rate)
            payload = build_estimate_payload(
                series,
                lamb=lamb,
                q=ll_mle.state_var,
                r=ll_mle.obs_var,
            )
            self._send_json(HTTPStatus.OK, payload)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    fixture_path: str | Path | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer instance for the workbench."""
    target = Path(fixture_path) if fixture_path is not None else DEFAULT_FIXTURE_PATH
    if target.exists():
        series = load_fixture(target)
    else:
        series = generate_synthetic_macro(n_quarters=120, seed=42)

    handler_cls = partial(DiagnosticRequestHandler, fixture_series=series)
    return ThreadingHTTPServer((host, port), handler_cls)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for launching the diagnostic HTTP server."""
    parser = argparse.ArgumentParser(
        description="Run the Neutral Rate Estimator Chrome SVG diagnostic workbench."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="TCP port (default: 8080)")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the workbench URL in a browser",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Start the HTTP diagnostic workbench server."""
    args = parse_args(argv)
    server = create_server(host=args.host, port=args.port)
    bound_host, bound_port = server.server_address[:2]
    url = f"http://{bound_host}:{bound_port}/"
    print(f"Neutral Rate Estimator workbench listening on {url}")

    if not args.no_browser:
        threading.Timer(0.25, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
