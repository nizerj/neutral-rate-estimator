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

from neutral_rate.diagnostics import build_estimate_payload, format_estimate_csv
from neutral_rate.filters import optimize_local_level_mle
from neutral_rate.synthetic import (
    DEFAULT_FIXTURE_PATH,
    FIXTURES_DIR,
    REGIME_SPECS,
    MacroSeries,
    generate_playground_series,
    generate_synthetic_macro,
    list_regimes,
    load_fixture,
    load_regime_fixture,
)

WORKBENCH_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Neutral Rate Estimator — Econometric Research Workbench</title>
  <style>
    :root {
      --bg: #0b0f14;
      --bg-elevated: #111720;
      --panel: #151c26;
      --panel-alt: #1a2330;
      --panel-border: #243040;
      --border-bright: #334357;
      --text: #e6edf3;
      --muted: #8b9bb0;
      --dim: #64748b;
      --accent: #38bdf8;
      --green: #34d399;
      --amber: #fbbf24;
      --orange: #f59e0b;
      --purple: #c084fc;
      --teal: #2dd4bf;
      --rose: #fb7185;
      --grid: #1e2936;
      --error: #f87171;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
      --sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      line-height: 1.45;
      -webkit-font-smoothing: antialiased;
    }
    header {
      padding: 14px 24px;
      border-bottom: 1px solid var(--panel-border);
      background: linear-gradient(180deg, #131a24 0%, #0f151e 100%);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .brand-mark {
      width: 34px;
      height: 34px;
      border-radius: 8px;
      background: #102132;
      border: 1px solid #26425c;
      display: grid;
      place-items: center;
      flex-shrink: 0;
    }
    .brand h1 {
      margin: 0;
      font-size: 1.12rem;
      font-weight: 650;
      letter-spacing: -0.015em;
    }
    .brand .subtitle {
      color: var(--muted);
      font-size: 0.8rem;
    }
    .header-meta {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 500;
      background: var(--panel);
      border: 1px solid var(--panel-border);
      color: var(--muted);
      font-variant-numeric: tabular-nums;
    }
    .pill.live {
      border-color: rgba(52, 211, 153, 0.35);
      color: var(--green);
      background: rgba(52, 211, 153, 0.08);
    }
    .pill.warn {
      border-color: rgba(251, 191, 36, 0.35);
      color: var(--amber);
      background: rgba(251, 191, 36, 0.08);
    }
    .pill.err {
      border-color: rgba(248, 113, 113, 0.45);
      color: var(--error);
      background: rgba(248, 113, 113, 0.1);
    }
    .dot-pulse {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: currentColor;
    }
    main {
      max-width: 1440px;
      margin: 0 auto;
      padding: 16px 20px 40px;
      display: grid;
      gap: 14px;
    }
    .panel-box {
      background: var(--panel);
      border: 1px solid var(--panel-border);
      border-radius: 10px;
      padding: 14px 16px;
    }
    .controls-top {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
      gap: 14px;
      align-items: end;
    }
    .field {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .field-head {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 8px;
    }
    .field label {
      font-size: 0.76rem;
      color: var(--muted);
      font-weight: 550;
      letter-spacing: 0.01em;
    }
    .field-hint {
      font-size: 0.71rem;
      color: var(--dim);
      font-family: var(--mono);
    }
    .input-row {
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .field input[type="number"] {
      width: 100%;
      background: #0c1118;
      border: 1px solid var(--panel-border);
      color: var(--text);
      border-radius: 6px;
      padding: 7px 9px;
      font-size: 0.86rem;
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
    }
    .field input[type="number"]:focus {
      outline: 2px solid var(--accent);
      outline-offset: -1px;
    }
    .field input[type="range"] {
      width: 100%;
      accent-color: var(--accent);
      cursor: pointer;
      height: 5px;
      margin: 2px 0 0;
    }
    .mini-btns {
      display: flex;
      gap: 4px;
      flex-shrink: 0;
    }
    .actions {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }
    button {
      background: var(--accent);
      color: #061018;
      border: 1px solid transparent;
      border-radius: 6px;
      padding: 8px 14px;
      font-size: 0.82rem;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s ease, border-color 0.15s ease, transform 0.06s ease;
    }
    button:hover { filter: brightness(1.08); }
    button:active { transform: translateY(1px); }
    button.secondary {
      background: var(--panel-alt);
      color: var(--text);
      border-color: var(--border-bright);
    }
    button.mle-btn {
      background: rgba(45, 212, 191, 0.14);
      color: var(--teal);
      border-color: rgba(45, 212, 191, 0.35);
    }
    button.chip {
      padding: 4px 9px;
      font-size: 0.74rem;
      font-weight: 550;
      border-radius: 999px;
      background: #0e141c;
      color: var(--muted);
      border: 1px solid var(--panel-border);
    }
    button.chip.active {
      background: rgba(56, 189, 248, 0.14);
      color: var(--text);
      border-color: rgba(56, 189, 248, 0.45);
    }
    .controls-toolbar {
      margin-top: 12px;
      padding-top: 12px;
      border-top: 1px solid var(--panel-border);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
    }
    .layer-group {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
    }
    .group-label {
      font-size: 0.72rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--dim);
      margin-right: 4px;
      font-weight: 600;
    }
    select {
      background: #0c1118;
      color: var(--text);
      border: 1px solid var(--border-bright);
      border-radius: 6px;
      padding: 5px 9px;
      font-size: 0.76rem;
      cursor: pointer;
    }
    #status-bar {
      font-size: 0.8rem;
      color: var(--muted);
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 8px;
      padding: 0 2px;
    }
    #status-bar.error { color: var(--error); }

    .metrics {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
      gap: 10px;
    }
    .metric-card {
      background: var(--panel);
      border: 1px solid var(--panel-border);
      border-radius: 10px;
      padding: 11px 13px;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .metric-top {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 6px;
    }
    .metric-card .label {
      font-size: 0.72rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.045em;
      font-weight: 600;
    }
    .metric-badge {
      font-size: 0.68rem;
      font-weight: 600;
      padding: 2px 7px;
      border-radius: 999px;
      border: 1px solid var(--panel-border);
      color: var(--muted);
      background: #0e141c;
    }
    .metric-badge.ok {
      color: var(--green);
      border-color: rgba(52, 211, 153, 0.35);
      background: rgba(52, 211, 153, 0.1);
    }
    .metric-badge.warn {
      color: var(--amber);
      border-color: rgba(251, 191, 36, 0.35);
      background: rgba(251, 191, 36, 0.1);
    }
    .metric-card .value {
      font-size: 1.15rem;
      font-weight: 650;
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
      letter-spacing: -0.01em;
    }
    .metric-card .sub {
      font-size: 0.73rem;
      color: var(--muted);
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
    }

    .readout-bar {
      position: sticky;
      top: 8px;
      z-index: 20;
      background: rgba(17, 23, 32, 0.94);
      backdrop-filter: blur(8px);
      border: 1px solid var(--border-bright);
      border-radius: 10px;
      padding: 10px 14px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px 16px;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    }
    .readout-grid {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px 18px;
      flex: 1;
    }
    .ro-item {
      display: flex;
      flex-direction: column;
      min-width: 78px;
    }
    .ro-label {
      font-size: 0.67rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--dim);
      font-weight: 600;
    }
    .ro-val {
      font-family: var(--mono);
      font-size: 0.86rem;
      font-weight: 600;
      font-variant-numeric: tabular-nums;
      color: var(--text);
    }
    .ro-mode {
      font-size: 0.7rem;
      font-family: var(--mono);
      padding: 4px 8px;
      border-radius: 6px;
      background: #0d131a;
      border: 1px solid var(--panel-border);
      color: var(--accent);
      cursor: pointer;
      white-space: nowrap;
    }

    .chart-card {
      background: var(--panel);
      border: 1px solid var(--panel-border);
      border-radius: 10px;
      padding: 14px 16px 12px;
    }
    .chart-header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin-bottom: 10px;
    }
    .chart-title-wrap {
      display: flex;
      flex-direction: column;
      gap: 2px;
    }
    .chart-title {
      font-size: 0.94rem;
      font-weight: 620;
      letter-spacing: -0.01em;
    }
    .chart-subtitle {
      font-size: 0.75rem;
      color: var(--muted);
    }
    .chart-controls-right {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
    }
    .legend {
      display: flex;
      flex-wrap: wrap;
      gap: 8px 13px;
      font-size: 0.76rem;
      color: var(--muted);
      align-items: center;
    }
    .legend-item {
      display: inline-flex;
      align-items: center;
      gap: 5px;
    }
    .swatch {
      width: 13px;
      height: 3px;
      border-radius: 2px;
      display: inline-block;
    }
    .swatch.dashed {
      background: transparent !important;
      border-top: 2px dashed;
      height: 0;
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
      background: #0d131b;
      border: 1px solid #1b2532;
      border-radius: 8px;
      touch-action: pan-y;
      user-select: none;
      cursor: crosshair;
    }
    .panel-split-2 {
      display: grid;
      grid-template-columns: 1fr;
      gap: 12px;
    }
    .panel-split-2.two-col {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .panel-split-3 {
      display: grid;
      grid-template-columns: minmax(0, 1.7fr) minmax(300px, 1fr);
      gap: 14px;
      align-items: start;
    }
    .subpanel-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 8px;
    }
    .subpanel-title {
      font-size: 0.8rem;
      font-weight: 600;
      color: var(--muted);
    }
    .acf-footer {
      margin-top: 7px;
      font-size: 0.74rem;
      font-family: var(--mono);
      color: var(--muted);
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 6px;
    }
    .hidden { display: none !important; }

    @media (max-width: 1020px) {
      .panel-split-2.two-col,
      .panel-split-3 {
        grid-template-columns: 1fr;
      }
    }
    .regime-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px 14px;
      margin-bottom: 12px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--panel-border);
    }
    .regime-select-wrap {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      flex: 1;
      min-width: 220px;
    }
    .regime-select-wrap select {
      min-width: 205px;
      max-width: 100%;
      font-size: 0.82rem;
      padding: 6px 10px;
    }
    .regime-desc {
      font-size: 0.76rem;
      color: var(--muted);
    }
    .playground-head {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px 14px;
      margin-bottom: 12px;
    }
    .playground-title {
      font-size: 0.9rem;
      font-weight: 620;
      letter-spacing: -0.01em;
    }
    .playground-rmse {
      font-size: 0.76rem;
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
      color: var(--green);
      background: rgba(52, 211, 153, 0.08);
      border: 1px solid rgba(52, 211, 153, 0.3);
      border-radius: 999px;
      padding: 4px 11px;
    }
    .playground-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
      gap: 12px;
      align-items: end;
    }
    button.export-btn {
      background: rgba(192, 132, 252, 0.14);
      color: var(--purple);
      border-color: rgba(192, 132, 252, 0.38);
    }
    button.generate-btn {
      background: var(--green);
      color: #051610;
    }
    @media (max-width: 640px) {
      header { padding: 12px 14px; }
      main { padding: 12px 12px 28px; }
      .readout-bar { position: static; }
      .controls-top, .playground-grid { grid-template-columns: 1fr; }
      .panel-split-3 { grid-template-columns: 1fr; }
      .metrics { grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); }
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="brand-mark" aria-hidden="true">
        <svg width="20" height="20" viewBox="0 0 20 20" fill="none">
          <path d="M2 14L6.5 9.5L10.5 11.5L17.5 4.5" stroke="#38bdf8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M2 16.5H18" stroke="#334357" stroke-width="1.5" stroke-linecap="round"/>
        </svg>
      </div>
      <div>
        <h1>Neutral Rate Estimator (r*)</h1>
        <div class="subtitle">Unobserved-Components State-Space, RTS Smoother, HP Trend-Cycle &amp; Taylor Benchmark</div>
      </div>
    </div>
    <div class="header-meta">
      <span class="pill" id="pill-sample">Sample: --</span>
      <span class="pill" id="pill-model">Local-Level + RTS + HP</span>
      <span class="pill live" id="pill-status"><span class="dot-pulse"></span>Ready</span>
    </div>
  </header>

  <main>
    <section class="panel-box" aria-label="Estimator parameters and filter controls">
      <div class="regime-bar">
        <div class="regime-select-wrap">
          <span class="group-label">Regime Fixture</span>
          <select id="select-regime" aria-label="Macroeconomic regime fixture selector">
            <option value="baseline" selected>Baseline (1995-2024)</option>
            <option value="great_moderation">Great Moderation</option>
            <option value="inflation_shock">Inflation Shock</option>
            <option value="zlb_regime">Zero Lower Bound (ZLB)</option>
            <option value="custom">Synthetic Playground (Custom)</option>
          </select>
          <span id="regime-desc" class="regime-desc">120-quarter baseline series with secular decline in r* and standard cyclical volatility.</span>
        </div>
        <div class="actions">
          <button id="btn-export-csv" type="button" class="export-btn">Export CSV</button>
        </div>
      </div>

      <div class="controls-top">
        <div class="field">
          <div class="field-head">
            <label for="input-lamb">HP Smoothing (&lambda;)</label>
            <span class="field-hint">quarterly=1600</span>
          </div>
          <div class="input-row">
            <input id="input-lamb" type="number" step="50" min="0" value="1600" />
            <div class="mini-btns">
              <button type="button" class="chip preset-lamb" data-lamb="400">400</button>
              <button type="button" class="chip preset-lamb" data-lamb="1600">1600</button>
            </div>
          </div>
          <input id="range-lamb" type="range" min="0" max="6400" step="50" value="1600" aria-label="HP smoothing slider" />
        </div>

        <div class="field">
          <div class="field-head">
            <label for="input-q">State Variance q (&sigma;&sup2;<sub>&eta;</sub>)</label>
            <span class="field-hint">r* shock var</span>
          </div>
          <input id="input-q" type="number" step="0.005" min="0" value="0.04" />
          <input id="range-q" type="range" min="0" max="0.5" step="0.005" value="0.04" aria-label="State variance slider" />
        </div>

        <div class="field">
          <div class="field-head">
            <label for="input-r">Obs. Variance r (&sigma;&sup2;<sub>&epsilon;</sub>)</label>
            <span class="field-hint">noise var</span>
          </div>
          <input id="input-r" type="number" step="0.01" min="0.0001" value="0.35" />
          <input id="range-r" type="range" min="0.02" max="2.0" step="0.01" value="0.35" aria-label="Observation variance slider" />
        </div>

        <div class="field">
          <div class="field-head">
            <label for="input-seed">Synthetic Seed</label>
            <span class="field-hint">DGP seed</span>
          </div>
          <div class="input-row">
            <input id="input-seed" type="number" step="1" min="0" value="42" />
            <div class="mini-btns">
              <button id="btn-seed-prev" type="button" class="chip" title="Previous seed">-1</button>
              <button id="btn-seed-next" type="button" class="chip" title="Next seed">+1</button>
            </div>
          </div>
        </div>

        <div class="actions">
          <button id="btn-run" type="button">Estimate</button>
          <button id="btn-mle" type="button" class="mle-btn">Fit MLE</button>
          <button id="btn-reset" type="button" class="secondary">Reset</button>
        </div>
      </div>

      <div class="controls-toolbar">
        <div class="layer-group" aria-label="Series and smoother visibility toggles">
          <span class="group-label">Panel 1 Layers</span>
          <button type="button" class="chip active" data-layer="obs">Observed Rate</button>
          <button type="button" class="chip active" data-layer="hp">HP Trend</button>
          <button type="button" class="chip active" data-layer="filt">Filtered r*</button>
          <button type="button" class="chip active" data-layer="smooth">RTS Smoothed r*</button>
          <button type="button" class="chip active" data-layer="true">True r*</button>
          <button type="button" class="chip" data-layer="mle">MLE Smoothed</button>
          <button type="button" class="chip" data-layer="llt">LLT Smoothed</button>
          <button type="button" class="chip active" data-layer="recession">Recession Shading</button>
        </div>
        <div class="layer-group">
          <span class="group-label">95% CI Band</span>
          <select id="select-ci" aria-label="Confidence band selector">
            <option value="smoothed" selected>RTS Smoothed &plusmn;1.96&sigma;</option>
            <option value="filtered">Kalman Filtered &plusmn;1.96&sigma;</option>
            <option value="mle">MLE Smoothed &plusmn;1.96&sigma;</option>
            <option value="none">Hidden</option>
          </select>
        </div>
      </div>
    </section>

    <section id="playground-panel" class="panel-box" aria-label="Synthetic data playground">
      <div class="playground-head">
        <div class="playground-title">Synthetic Data Playground</div>
        <div id="playground-rmse" class="playground-rmse">True r* Recovery RMSE — Filtered: -- | RTS Smoothed: -- | MLE: --</div>
      </div>
      <div class="playground-grid">
        <div class="field">
          <div class="field-head">
            <label for="input-drift">Trend Drift (&mu;)</label>
            <span class="field-hint">quarterly %</span>
          </div>
          <input id="input-drift" type="number" step="0.05" min="-1.0" max="2.5" value="0.55" />
          <input id="range-drift" type="range" min="-0.2" max="1.5" step="0.05" value="0.55" aria-label="Trend drift slider" />
        </div>

        <div class="field">
          <div class="field-head">
            <label for="input-volatility">Shock Volatility (&sigma;)</label>
            <span class="field-hint">noise std</span>
          </div>
          <input id="input-volatility" type="number" step="0.05" min="0.0" max="3.0" value="0.35" />
          <input id="range-volatility" type="range" min="0.05" max="1.5" step="0.05" value="0.35" aria-label="Shock volatility slider" />
        </div>

        <div class="field">
          <div class="field-head">
            <label for="input-sample-size">Sample Size (T)</label>
            <span class="field-hint">quarters</span>
          </div>
          <input id="input-sample-size" type="number" step="4" min="16" max="400" value="120" />
          <input id="range-sample-size" type="range" min="40" max="240" step="4" value="120" aria-label="Sample size slider" />
        </div>

        <div class="field">
          <div class="field-head">
            <label for="input-pg-seed">Playground Seed</label>
            <span class="field-hint">RNG seed</span>
          </div>
          <input id="input-pg-seed" type="number" step="1" min="0" value="42" />
        </div>

        <div class="actions">
          <button id="btn-generate" type="button" class="generate-btn">Generate</button>
        </div>
      </div>
    </section>

    <div id="status-bar">
      <span id="status-text">Loading baseline econometric diagnostics...</span>
      <span id="status-hint">Hover any time-series chart for synchronized crosshair inspection; click to pin a quarter.</span>
    </div>

    <section class="metrics" aria-label="Model parameter and diagnostic cards">
      <div class="metric-card">
        <div class="metric-top">
          <span class="label">Signal-to-Noise (q / r)</span>
          <span class="metric-badge" id="badge-snr">Active</span>
        </div>
        <div class="value" id="metric-snr">--</div>
        <div class="sub" id="metric-snr-sub">MLE SNR: --</div>
      </div>

      <div class="metric-card">
        <div class="metric-top">
          <span class="label">MLE Log-Likelihood</span>
          <span class="metric-badge" id="badge-mle">--</span>
        </div>
        <div class="value" id="metric-mle-ll">--</div>
        <div class="sub" id="metric-ll-sub">Current LL: --</div>
      </div>

      <div class="metric-card">
        <div class="metric-top">
          <span class="label">Ljung-Box Q (lags=8)</span>
          <span class="metric-badge" id="badge-lb">--</span>
        </div>
        <div class="value" id="metric-lb">--</div>
        <div class="sub" id="metric-acf">Lag-1 ACF: --</div>
      </div>

      <div class="metric-card">
        <div class="metric-top">
          <span class="label">Jarque-Bera Normality</span>
          <span class="metric-badge" id="badge-jb">--</span>
        </div>
        <div class="value" id="metric-jb">--</div>
        <div class="sub" id="metric-jb-sub">Skew / Ex.Kurt: --</div>
      </div>

      <div class="metric-card">
        <div class="metric-top">
          <span class="label">r* Accuracy (RMSE)</span>
          <span class="metric-badge">vs True r*</span>
        </div>
        <div class="value" id="metric-rstar-rmse">--</div>
        <div class="sub" id="metric-rstar-sub">Filtered / MLE: --</div>
      </div>

      <div class="metric-card">
        <div class="metric-top">
          <span class="label">Gap &amp; Taylor Fit</span>
          <span class="metric-badge">RMSE (pp)</span>
        </div>
        <div class="value" id="metric-gap-rmse">--</div>
        <div class="sub" id="metric-taylor-sub">Taylor Nom. RMSE: --</div>
      </div>
    </section>

    <section class="readout-bar" aria-label="Live crosshair readout bar">
      <div class="readout-grid">
        <div class="ro-item">
          <span class="ro-label">Quarter</span>
          <span class="ro-val" id="ro-date" style="color:var(--accent)">--</span>
        </div>
        <div class="ro-item">
          <span class="ro-label">Observed Rate</span>
          <span class="ro-val" id="ro-obs">--</span>
        </div>
        <div class="ro-item">
          <span class="ro-label">HP Trend</span>
          <span class="ro-val" id="ro-hp" style="color:var(--orange)">--</span>
        </div>
        <div class="ro-item">
          <span class="ro-label">Filtered r*</span>
          <span class="ro-val" id="ro-filt" style="color:var(--accent)">--</span>
        </div>
        <div class="ro-item">
          <span class="ro-label">RTS Smoothed r*</span>
          <span class="ro-val" id="ro-smooth" style="color:var(--purple)">--</span>
        </div>
        <div class="ro-item" style="min-width:142px">
          <span class="ro-label">95% CI Bounds</span>
          <span class="ro-val" id="ro-ci">--</span>
        </div>
        <div class="ro-item">
          <span class="ro-label">Output Gap</span>
          <span class="ro-val" id="ro-gap" style="color:var(--amber)">--</span>
        </div>
        <div class="ro-item">
          <span class="ro-label">Taylor Gap</span>
          <span class="ro-val" id="ro-taylor">--</span>
        </div>
        <div class="ro-item">
          <span class="ro-label">Std. Innov.</span>
          <span class="ro-val" id="ro-innov" style="color:var(--rose)">--</span>
        </div>
      </div>
      <button type="button" id="readout-mode" class="ro-mode" title="Click chart to pin/unpin quarter">LATEST QUARTER</button>
    </section>

    <section class="chart-card" aria-label="Panel 1: Neutral rate decomposition">
      <div class="chart-header">
        <div class="chart-title-wrap">
          <div class="chart-title">1. Natural Rate (r*) Decomposition: Observed Real Rate, HP Trend, Filtered &amp; RTS Smoothed r*</div>
          <div class="chart-subtitle">Annualized percentage points (%) with shaded 95% confidence band and contraction/recession regimes</div>
        </div>
        <div class="legend" id="legend-rstar">
          <span class="legend-item"><span class="swatch dashed" style="border-color:#94a3b8"></span>Observed Rate</span>
          <span class="legend-item"><span class="swatch dashed" style="border-color:#f59e0b"></span>HP Trend</span>
          <span class="legend-item"><span class="swatch" style="background:#38bdf8"></span>Filtered r*</span>
          <span class="legend-item"><span class="swatch" style="background:#c084fc"></span>RTS Smoothed r*</span>
          <span class="legend-item"><span class="swatch" style="background:#34d399"></span>True r*</span>
          <span class="legend-item"><span class="swatch-band" style="background:#c084fc"></span>95% CI</span>
          <span class="legend-item"><span class="swatch-band" style="background:#ef4444"></span>Recession</span>
        </div>
      </div>
      <svg id="chart-rstar" class="chart" viewBox="0 0 1120 320" role="img" aria-label="Observed rate, HP trend, filtered r-star, and RTS smoothed r-star chart"></svg>
    </section>

    <section class="chart-card" aria-label="Panel 2: Output gap and Taylor benchmark">
      <div class="chart-header">
        <div class="chart-title-wrap">
          <div class="chart-title">2. Output Gap &amp; Policy Stance vs. Taylor-Rule Benchmark</div>
          <div class="chart-subtitle">HP output gap &amp; policy stance gap (i<sub>t</sub> &minus; i<sub>t</sub>* in pp) alongside nominal rate vs. Taylor benchmark (%)</div>
        </div>
        <div class="chart-controls-right">
          <div class="layer-group">
            <button type="button" class="chip active panel2-mode" data-mode="split">Split View</button>
            <button type="button" class="chip panel2-mode" data-mode="stance">Gap &amp; Stance</button>
            <button type="button" class="chip panel2-mode" data-mode="taylor">Taylor Rates</button>
          </div>
        </div>
      </div>
      <div id="panel2-grid" class="panel-split-2 two-col">
        <div id="wrap-gap">
          <div class="subpanel-head">
            <span class="subpanel-title">Output Gap (HP vs. True) &amp; Taylor Policy Stance (pp)</span>
            <div class="legend">
              <span class="legend-item"><span class="swatch" style="background:#fbbf24"></span>HP Gap</span>
              <span class="legend-item"><span class="swatch" style="background:#34d399"></span>True Gap</span>
              <span class="legend-item"><span class="swatch" style="background:#38bdf8"></span>Taylor Gap</span>
            </div>
          </div>
          <svg id="chart-gap" class="chart" viewBox="0 0 560 255" role="img" aria-label="Output gap and Taylor policy stance chart"></svg>
        </div>
        <div id="wrap-taylor">
          <div class="subpanel-head">
            <span class="subpanel-title">Nominal Policy Rate vs. Taylor-Rule Benchmark (%)</span>
            <div class="legend">
              <span class="legend-item"><span class="swatch dashed" style="border-color:#94a3b8"></span>Nominal Rate</span>
              <span class="legend-item"><span class="swatch" style="background:#f59e0b"></span>Taylor Benchmark</span>
            </div>
          </div>
          <svg id="chart-taylor" class="chart" viewBox="0 0 560 255" role="img" aria-label="Nominal policy rate versus Taylor benchmark chart"></svg>
        </div>
      </div>
    </section>

    <section class="chart-card" aria-label="Panel 3: Standardized innovations and ACF">
      <div class="chart-header">
        <div class="chart-title-wrap">
          <div class="chart-title">3. Residual Diagnostics: Standardized Innovations &amp; Sample Autocorrelation (ACF)</div>
          <div class="chart-subtitle">Post-diffuse prediction errors (t &ge; 1) with 95% Gaussian bands and Bartlett white-noise bounds</div>
        </div>
        <div class="chart-controls-right">
          <div class="layer-group">
            <button type="button" class="chip active innov-mode" data-innov="std">Standardized z<sub>t</sub></button>
            <button type="button" class="chip innov-mode" data-innov="raw">Raw v<sub>t</sub></button>
            <button type="button" class="chip active" id="btn-pacf-toggle">Show PACF</button>
          </div>
        </div>
      </div>
      <div class="panel-split-3">
        <div>
          <div class="subpanel-head">
            <span class="subpanel-title" id="innov-subpanel-title">Standardized Kalman Innovations z<sub>t</sub> = v<sub>t</sub> / &radic;F<sub>t</sub> (&plusmn;1.96&sigma; band)</span>
            <div class="legend">
              <span class="legend-item"><span class="swatch" style="background:#fb7185"></span>Innovation</span>
              <span class="legend-item"><span class="swatch-band" style="background:#fb7185"></span>95% Band</span>
            </div>
          </div>
          <svg id="chart-innov" class="chart" viewBox="0 0 740 250" role="img" aria-label="Standardized Kalman filter innovations chart"></svg>
        </div>
        <div>
          <div class="subpanel-head">
            <span class="subpanel-title">Sample ACF Bars (Lags 1&ndash;12)</span>
            <div class="legend">
              <span class="legend-item"><span class="swatch" style="background:#38bdf8"></span>ACF</span>
              <span class="legend-item"><span class="swatch" style="background:#fbbf24"></span>PACF</span>
              <span class="legend-item"><span class="swatch dashed" style="border-color:#64748b"></span>&plusmn;1.96/&radic;N</span>
            </div>
          </div>
          <svg id="chart-acf" class="chart" viewBox="0 0 420 250" role="img" aria-label="Sample autocorrelation bar chart"></svg>
          <div class="acf-footer" id="acf-readout">
            <span>Hover a lag bar to inspect ACF / PACF</span>
            <span id="acf-bound-text">95% bound: --</span>
          </div>
        </div>
      </div>
    </section>
  </main>

  <script>
    (function () {
      const SVG_NS = "http://www.w3.org/2000/svg";
      const DEFAULTS = { lamb: 1600, q: 0.04, r: 0.35, seed: 42, drift: 0.55, volatility: 0.35, sampleSize: 120 };

      const state = {
        payload: null,
        regimes: [],
        mode: "regime",
        regime: "baseline",
        pinnedIdx: null,
        activeIdx: null,
        ciMode: "smoothed",
        panel2Mode: "split",
        innovMode: "std",
        showPacf: true,
        layers: {
          obs: true,
          hp: true,
          filt: true,
          smooth: true,
          true: true,
          mle: false,
          llt: false,
          recession: true
        },
        chartMeta: {}
      };

      function el(tag, attrs, parent) {
        const node = document.createElementNS(SVG_NS, tag);
        if (attrs) {
          for (const [k, v] of Object.entries(attrs)) {
            node.setAttribute(k, String(v));
          }
        }
        if (parent) parent.appendChild(node);
        return node;
      }

      function fmtSigned(val, decimals, suffix) {
        if (!Number.isFinite(val)) return "--";
        const sign = val >= 0 ? "+" : "";
        return `${sign}${val.toFixed(decimals)}${suffix || ""}`;
      }

      function setBadge(id, text, tone) {
        const node = document.getElementById(id);
        node.textContent = text;
        node.className = "metric-badge" + (tone ? " " + tone : "");
      }

      function detectRecessionSpans(logGdp, hpCycle) {
        const n = logGdp.length;
        const flags = new Array(n).fill(false);
        for (let i = 2; i < n; i++) {
          if (logGdp[i] < logGdp[i - 1] && logGdp[i - 1] < logGdp[i - 2]) {
            flags[i - 1] = true;
            flags[i] = true;
          }
        }
        for (let i = 1; i < n; i++) {
          if (hpCycle[i] <= -0.5 && hpCycle[i - 1] <= -0.5) {
            flags[i - 1] = true;
            flags[i] = true;
          }
        }
        const spans = [];
        let start = -1;
        for (let i = 0; i < n; i++) {
          if (flags[i] && start === -1) start = i;
          if (!flags[i] && start !== -1) {
            spans.push([start, i - 1]);
            start = -1;
          }
        }
        if (start !== -1) spans.push([start, n - 1]);
        return spans;
      }

      function drawTimeSeriesChart(config) {
        const {
          svgId,
          width,
          height,
          quarters,
          seriesList,
          bandSpec,
          recessionSpans,
          startOffset = 0,
          ySuffix = "",
          highlightOutliers = false,
          outlierThreshold = 1.96,
          barSeries = null
        } = config;

        const svg = document.getElementById(svgId);
        if (!svg) return;
        svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
        while (svg.firstChild) svg.removeChild(svg.firstChild);

        const pad = { top: 18, right: 18, bottom: 30, left: 54 };
        const plotW = width - pad.left - pad.right;
        const plotH = height - pad.top - pad.bottom;

        const allVals = [];
        for (const s of seriesList) {
          for (const v of s.values) {
            if (Number.isFinite(v)) allVals.push(v);
          }
        }
        if (barSeries) {
          for (const v of barSeries.values) {
            if (Number.isFinite(v)) allVals.push(v);
          }
        }
        if (bandSpec) {
          for (const v of bandSpec.upper) if (Number.isFinite(v)) allVals.push(v);
          for (const v of bandSpec.lower) if (Number.isFinite(v)) allVals.push(v);
        }

        if (allVals.length === 0) {
          allVals.push(-1, 1);
        }

        let yMin = Math.min(...allVals);
        let yMax = Math.max(...allVals);
        if (yMin === yMax) {
          yMin -= 1;
          yMax += 1;
        }
        const yMargin = Math.max((yMax - yMin) * 0.09, 0.05);
        yMin -= yMargin;
        yMax += yMargin;

        const n = quarters.length;
        const xScale = (i) => pad.left + (n > 1 ? (i / (n - 1)) * plotW : plotW / 2);
        const yScale = (y) => pad.top + ((yMax - y) / (yMax - yMin)) * plotH;

        // Recession shading bands
        if (recessionSpans && recessionSpans.length > 0 && n > 1) {
          const step = plotW / (n - 1);
          const recGroup = el("g", { class: "recession-layer" }, svg);
          for (const [sIdx, eIdx] of recessionSpans) {
            const localS = sIdx - startOffset;
            const localE = eIdx - startOffset;
            if (localE < 0 || localS >= n) continue;
            const cS = Math.max(0, localS);
            const cE = Math.min(n - 1, localE);
            const x1 = Math.max(pad.left, xScale(cS) - step * 0.45);
            const x2 = Math.min(width - pad.right, xScale(cE) + step * 0.45);
            if (x2 > x1) {
              el("rect", {
                x: x1.toFixed(1),
                y: pad.top,
                width: (x2 - x1).toFixed(1),
                height: plotH,
                fill: "#ef4444",
                "fill-opacity": 0.1
              }, recGroup);
              el("line", {
                x1: x1.toFixed(1), y1: pad.top,
                x2: x2.toFixed(1), y2: pad.top,
                stroke: "#fb7185", "stroke-width": 1.5, "stroke-opacity": 0.45
              }, recGroup);
            }
          }
        }

        // Y grid & labels
        const gridTicks = 5;
        for (let g = 0; g <= gridTicks; g++) {
          const val = yMin + (g / gridTicks) * (yMax - yMin);
          const y = yScale(val);
          el("line", {
            x1: pad.left, y1: y.toFixed(1), x2: width - pad.right, y2: y.toFixed(1),
            stroke: "#1c2633", "stroke-width": 1
          }, svg);
          const txt = el("text", {
            x: pad.left - 8, y: (y + 4).toFixed(1),
            fill: "#8b9bb0", "font-size": 10.5, "text-anchor": "end",
            "font-family": "ui-monospace, SFMono-Regular, Menlo, monospace"
          }, svg);
          txt.textContent = val.toFixed(2) + ySuffix;
        }

        // Zero reference line
        if (yMin < 0 && yMax > 0) {
          const y0 = yScale(0);
          el("line", {
            x1: pad.left, y1: y0.toFixed(1), x2: width - pad.right, y2: y0.toFixed(1),
            stroke: "#3b4c61", "stroke-width": 1.1, "stroke-dasharray": "4 4"
          }, svg);
        }

        // X grid & quarter ticks
        const maxTicks = width < 620 ? 6 : 9;
        const xStep = Math.max(1, Math.floor(n / maxTicks));
        for (let i = 0; i < n; i += xStep) {
          const x = xScale(i);
          el("line", {
            x1: x.toFixed(1), y1: pad.top, x2: x.toFixed(1), y2: height - pad.bottom,
            stroke: "#161f2a", "stroke-width": 1
          }, svg);
          const txt = el("text", {
            x: x.toFixed(1), y: height - 10,
            fill: "#8b9bb0", "font-size": 10.5, "text-anchor": "middle",
            "font-family": "ui-monospace, SFMono-Regular, Menlo, monospace"
          }, svg);
          txt.textContent = quarters[i];
        }

        // Shaded 95% confidence band
        if (bandSpec && n > 0) {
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
            "fill-opacity": 0.16,
            stroke: "none"
          }, svg);

          if (bandSpec.outline) {
            for (const arr of [bandSpec.upper, bandSpec.lower]) {
              const d = arr.map((v, i) => `${i === 0 ? "M" : "L"}${xScale(i).toFixed(2)},${yScale(v).toFixed(2)}`).join(" ");
              el("path", {
                d, fill: "none", stroke: bandSpec.color,
                "stroke-width": 1, "stroke-opacity": 0.45, "stroke-dasharray": "3 3"
              }, svg);
            }
          }
        }

        // Optional policy stance diverging bars (e.g. Taylor gap)
        if (barSeries && n > 1) {
          const y0 = yScale(0);
          const bw = Math.max(1.8, Math.min(7, (plotW / n) * 0.56));
          for (let i = 0; i < n; i++) {
            const v = barSeries.values[i];
            if (!Number.isFinite(v)) continue;
            const yVal = yScale(v);
            const topY = Math.min(y0, yVal);
            const barH = Math.max(0.8, Math.abs(yVal - y0));
            el("rect", {
              x: (xScale(i) - bw / 2).toFixed(2),
              y: topY.toFixed(2),
              width: bw.toFixed(2),
              height: barH.toFixed(2),
              fill: v >= 0 ? "#38bdf8" : "#fb7185",
              "fill-opacity": 0.34,
              rx: 1
            }, svg);
          }
        }

        // Line series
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
          if (s.opacity !== undefined) attrs["stroke-opacity"] = s.opacity;
          el("path", attrs, svg);

          if (highlightOutliers) {
            for (let i = 0; i < n; i++) {
              const v = s.values[i];
              if (Number.isFinite(v) && Math.abs(v) > outlierThreshold) {
                el("circle", {
                  cx: xScale(i).toFixed(2),
                  cy: yScale(v).toFixed(2),
                  r: 3.1,
                  fill: "#fbbf24",
                  stroke: "#0d131b",
                  "stroke-width": 1
                }, svg);
              }
            }
          }
        }

        // Crosshair overlay layer
        const chLayer = el("g", { class: "crosshair-layer", style: "display:none" }, svg);
        const vLine = el("line", {
          x1: pad.left, y1: pad.top, x2: pad.left, y2: height - pad.bottom,
          stroke: "#cbd5e1", "stroke-width": 1, "stroke-dasharray": "3 3", "stroke-opacity": 0.75
        }, chLayer);

        const qBadge = el("g", {}, chLayer);
        const qRect = el("rect", {
          x: pad.left, y: 2, width: 56, height: 15, rx: 4,
          fill: "#1e293b", stroke: "#475569", "stroke-width": 1
        }, qBadge);
        const qText = el("text", {
          x: pad.left + 28, y: 12.5,
          fill: "#e6edf3", "font-size": 9.5, "font-weight": 600, "text-anchor": "middle",
          "font-family": "ui-monospace, SFMono-Regular, Menlo, monospace"
        }, qBadge);

        const dots = [];
        for (const s of seriesList) {
          const circle = el("circle", {
            cx: 0, cy: 0, r: 4,
            fill: s.color, stroke: "#0b0f14", "stroke-width": 1.5
          }, chLayer);
          dots.push({ circle, values: s.values });
        }

        state.chartMeta[svgId] = {
          svgId, width, height, pad, plotW, plotH, n,
          quarters, xScale, yScale, startOffset,
          chLayer, vLine, qRect, qText, dots
        };

        attachCrosshairHandlers(svg, svgId);
      }

      function attachCrosshairHandlers(svg, svgId) {
        if (svg.dataset.boundCrosshair === "1") return;
        svg.dataset.boundCrosshair = "1";

        function resolveGlobalIdx(evt) {
          const meta = state.chartMeta[svgId];
          if (!meta || meta.n === 0) return null;
          const rect = svg.getBoundingClientRect();
          if (rect.width <= 0) return null;
          const svgX = ((evt.clientX - rect.left) / rect.width) * meta.width;
          const clampedX = Math.max(meta.pad.left, Math.min(meta.width - meta.pad.right, svgX));
          const frac = meta.n > 1 ? (clampedX - meta.pad.left) / meta.plotW : 0;
          const localIdx = Math.max(0, Math.min(meta.n - 1, Math.round(frac * (meta.n - 1))));
          return localIdx + meta.startOffset;
        }

        svg.addEventListener("pointermove", (evt) => {
          const idx = resolveGlobalIdx(evt);
          if (idx !== null) {
            state.activeIdx = idx;
            updateInspector(idx);
          }
        });

        svg.addEventListener("click", (evt) => {
          const idx = resolveGlobalIdx(evt);
          if (idx === null) return;
          if (state.pinnedIdx === idx) {
            state.pinnedIdx = null;
          } else {
            state.pinnedIdx = idx;
          }
          updateInspector(state.pinnedIdx !== null ? state.pinnedIdx : idx);
        });

        svg.addEventListener("pointerleave", () => {
          if (!state.payload) return;
          const fallback = state.pinnedIdx !== null ? state.pinnedIdx : state.payload.quarters.length - 1;
          state.activeIdx = fallback;
          updateInspector(fallback, state.pinnedIdx === null);
        });
      }

      function updateInspector(globalIdx, hideCrosshairs = false) {
        if (!state.payload) return;
        const p = state.payload;
        const n = p.quarters.length;
        if (n === 0) return;
        const idx = Math.max(0, Math.min(n - 1, globalIdx));
        const ser = p.series;

        // Update live readout bar
        document.getElementById("ro-date").textContent = p.quarters[idx];
        document.getElementById("ro-obs").textContent = fmtSigned(ser.real_rate[idx], 2, "%");
        document.getElementById("ro-hp").textContent = fmtSigned(ser.real_rate_hp_trend[idx], 2, "%");
        document.getElementById("ro-filt").textContent = fmtSigned(ser.filtered_r_star[idx], 2, "%");
        document.getElementById("ro-smooth").textContent = fmtSigned(ser.smoothed_r_star[idx], 2, "%");

        const ciLo = state.ciMode === "filtered"
          ? ser.filtered_r_star_lower[idx]
          : state.ciMode === "mle"
            ? ser.mle_smoothed_r_star_lower[idx]
            : ser.smoothed_r_star_lower[idx];
        const ciHi = state.ciMode === "filtered"
          ? ser.filtered_r_star_upper[idx]
          : state.ciMode === "mle"
            ? ser.mle_smoothed_r_star_upper[idx]
            : ser.smoothed_r_star_upper[idx];
        document.getElementById("ro-ci").textContent = `[${fmtSigned(ciLo, 2, "%")}, ${fmtSigned(ciHi, 2, "%")}]`;

        document.getElementById("ro-gap").textContent = fmtSigned(ser.hp_cycle[idx], 2, " pp");
        const tGap = ser.taylor_policy_gap[idx];
        const tEl = document.getElementById("ro-taylor");
        tEl.textContent = fmtSigned(tGap, 2, " pp");
        tEl.style.color = tGap >= 0 ? "var(--accent)" : "var(--rose)";

        document.getElementById("ro-innov").textContent = idx >= 1
          ? fmtSigned(ser.standardized_innovations[idx], 2, " s")
          : "diffuse (t=0)";

        const modeBtn = document.getElementById("readout-mode");
        if (state.pinnedIdx !== null) {
          modeBtn.textContent = `PINNED ${p.quarters[state.pinnedIdx]} (UNPIN)`;
          modeBtn.style.borderColor = "rgba(56, 189, 248, 0.55)";
        } else {
          modeBtn.textContent = hideCrosshairs ? "LATEST QUARTER" : `INSPECTING ${p.quarters[idx]}`;
          modeBtn.style.borderColor = "var(--panel-border)";
        }

        // Update crosshairs across all time-series SVGs
        for (const meta of Object.values(state.chartMeta)) {
          if (hideCrosshairs && state.pinnedIdx === null) {
            meta.chLayer.style.display = "none";
            continue;
          }
          const localIdx = idx - meta.startOffset;
          if (localIdx < 0 || localIdx >= meta.n) {
            meta.chLayer.style.display = "none";
            continue;
          }
          const x = meta.xScale(localIdx);
          meta.vLine.setAttribute("x1", x.toFixed(2));
          meta.vLine.setAttribute("x2", x.toFixed(2));

          const badgeW = 56;
          const bx = Math.max(meta.pad.left, Math.min(meta.width - meta.pad.right - badgeW, x - badgeW / 2));
          meta.qRect.setAttribute("x", bx.toFixed(2));
          meta.qText.setAttribute("x", (bx + badgeW / 2).toFixed(2));
          meta.qText.textContent = meta.quarters[localIdx];

          for (const d of meta.dots) {
            const val = d.values[localIdx];
            if (Number.isFinite(val)) {
              d.circle.setAttribute("cx", x.toFixed(2));
              d.circle.setAttribute("cy", meta.yScale(val).toFixed(2));
              d.circle.style.display = "";
            } else {
              d.circle.style.display = "none";
            }
          }
          meta.chLayer.style.display = "";
        }
      }

      function drawAcfChart(acfVals, pacfVals, nObsEff) {
        const svg = document.getElementById("chart-acf");
        if (!svg) return;
        const width = 420;
        const height = 250;
        svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
        while (svg.firstChild) svg.removeChild(svg.firstChild);

        const pad = { top: 18, right: 16, bottom: 30, left: 46 };
        const plotW = width - pad.left - pad.right;
        const plotH = height - pad.top - pad.bottom;

        // Plot lags 1..K (skip lag 0 which is identically 1.0)
        const lags = [];
        for (let k = 1; k < acfVals.length; k++) {
          lags.push({ k, acf: acfVals[k], pacf: pacfVals[k] !== undefined ? pacfVals[k] : 0 });
        }

        const bound = nObsEff > 0 ? 1.96 / Math.sqrt(nObsEff) : 0.2;
        document.getElementById("acf-bound-text").textContent = `95% bound: +/-${bound.toFixed(3)}`;

        const vals = [bound, -bound, 0];
        for (const item of lags) {
          vals.push(item.acf);
          if (state.showPacf) vals.push(item.pacf);
        }
        let yMin = Math.min(-0.35, ...vals);
        let yMax = Math.max(0.35, ...vals);
        const yPad = (yMax - yMin) * 0.12;
        yMin -= yPad;
        yMax += yPad;

        const yScale = (y) => pad.top + ((yMax - y) / (yMax - yMin)) * plotH;
        const y0 = yScale(0);

        // Y grid
        for (let g = 0; g <= 4; g++) {
          const val = yMin + (g / 4) * (yMax - yMin);
          const y = yScale(val);
          el("line", {
            x1: pad.left, y1: y.toFixed(1), x2: width - pad.right, y2: y.toFixed(1),
            stroke: "#1c2633", "stroke-width": 1
          }, svg);
          const t = el("text", {
            x: pad.left - 7, y: (y + 3.5).toFixed(1),
            fill: "#8b9bb0", "font-size": 10, "text-anchor": "end",
            "font-family": "ui-monospace, SFMono-Regular, Menlo, monospace"
          }, svg);
          t.textContent = val.toFixed(2);
        }

        // Bartlett 95% confidence band
        const yUpper = yScale(bound);
        const yLower = yScale(-bound);
        el("rect", {
          x: pad.left, y: yUpper.toFixed(1),
          width: plotW, height: Math.max(1, yLower - yUpper).toFixed(1),
          fill: "#38bdf8", "fill-opacity": 0.08
        }, svg);
        for (const yb of [yUpper, yLower]) {
          el("line", {
            x1: pad.left, y1: yb.toFixed(1), x2: width - pad.right, y2: yb.toFixed(1),
            stroke: "#64748b", "stroke-width": 1, "stroke-dasharray": "4 3"
          }, svg);
        }

        // Zero axis
        el("line", {
          x1: pad.left, y1: y0.toFixed(1), x2: width - pad.right, y2: y0.toFixed(1),
          stroke: "#475569", "stroke-width": 1.1
        }, svg);

        const m = lags.length;
        if (m === 0) return;
        const slotW = plotW / m;
        const barW = Math.max(8, Math.min(20, slotW * 0.54));

        lags.forEach((item, idx) => {
          const cx = pad.left + slotW * (idx + 0.5);
          const yVal = yScale(item.acf);
          const topY = Math.min(y0, yVal);
          const h = Math.max(1.5, Math.abs(yVal - y0));
          const sig = Math.abs(item.acf) > bound;

          const bar = el("rect", {
            x: (cx - barW / 2).toFixed(2),
            y: topY.toFixed(2),
            width: barW.toFixed(2),
            height: h.toFixed(2),
            rx: 2,
            fill: sig ? "#fb7185" : "#38bdf8",
            "fill-opacity": 0.85
          }, svg);

          if (state.showPacf) {
            el("circle", {
              cx: cx.toFixed(2),
              cy: yScale(item.pacf).toFixed(2),
              r: 3.4,
              fill: "#fbbf24",
              stroke: "#0d131b",
              "stroke-width": 1.2
            }, svg);
          }

          const lbl = el("text", {
            x: cx.toFixed(2), y: height - 10,
            fill: "#8b9bb0", "font-size": 10, "text-anchor": "middle",
            "font-family": "ui-monospace, SFMono-Regular, Menlo, monospace"
          }, svg);
          lbl.textContent = String(item.k);

          const hit = el("rect", {
            x: (pad.left + slotW * idx).toFixed(2),
            y: pad.top,
            width: slotW.toFixed(2),
            height: plotH,
            fill: "transparent"
          }, svg);

          hit.addEventListener("pointerenter", () => {
            bar.setAttribute("fill-opacity", "1");
            bar.setAttribute("stroke", "#e6edf3");
            bar.setAttribute("stroke-width", "1");
            document.getElementById("acf-readout").firstElementChild.textContent =
              `Lag ${item.k}: ACF=${fmtSigned(item.acf, 3)} | PACF=${fmtSigned(item.pacf, 3)}${sig ? " (outside 95%)" : ""}`;
          });
          hit.addEventListener("pointerleave", () => {
            bar.setAttribute("fill-opacity", "0.85");
            bar.removeAttribute("stroke");
            document.getElementById("acf-readout").firstElementChild.textContent =
              "Hover a lag bar to inspect ACF / PACF";
          });
        });
      }

      function renderAllCharts() {
        const payload = state.payload;
        if (!payload) return;

        const quarters = payload.quarters;
        const ser = payload.series;
        const recessionSpans = state.layers.recession
          ? detectRecessionSpans(ser.log_gdp, ser.hp_cycle)
          : [];

        // Panel 1: Observed Rate vs HP Trend vs Filtered vs RTS Smoothed r*
        const p1Series = [];
        if (state.layers.obs) {
          p1Series.push({ values: ser.real_rate, color: "#94a3b8", width: 1.5, dash: "3 3", opacity: 0.9 });
        }
        if (state.layers.hp) {
          p1Series.push({ values: ser.real_rate_hp_trend, color: "#f59e0b", width: 1.8, dash: "6 3" });
        }
        if (state.layers.true) {
          p1Series.push({ values: ser.true_r_star, color: "#34d399", width: 2.0 });
        }
        if (state.layers.filt) {
          p1Series.push({ values: ser.filtered_r_star, color: "#38bdf8", width: 1.85 });
        }
        if (state.layers.smooth) {
          p1Series.push({ values: ser.smoothed_r_star, color: "#c084fc", width: 2.4 });
        }
        if (state.layers.mle) {
          p1Series.push({ values: ser.mle_smoothed_r_star, color: "#2dd4bf", width: 1.9, dash: "5 2" });
        }
        if (state.layers.llt) {
          p1Series.push({ values: ser.llt_smoothed_level, color: "#fb7185", width: 1.7, dash: "2 2" });
        }

        let p1Band = null;
        if (state.ciMode === "smoothed") {
          p1Band = {
            upper: ser.smoothed_r_star_upper,
            lower: ser.smoothed_r_star_lower,
            color: "#c084fc",
            outline: true
          };
        } else if (state.ciMode === "filtered") {
          p1Band = {
            upper: ser.filtered_r_star_upper,
            lower: ser.filtered_r_star_lower,
            color: "#38bdf8",
            outline: true
          };
        } else if (state.ciMode === "mle") {
          p1Band = {
            upper: ser.mle_smoothed_r_star_upper,
            lower: ser.mle_smoothed_r_star_lower,
            color: "#2dd4bf",
            outline: true
          };
        }

        drawTimeSeriesChart({
          svgId: "chart-rstar",
          width: 1120,
          height: 320,
          quarters,
          seriesList: p1Series,
          bandSpec: p1Band,
          recessionSpans,
          startOffset: 0,
          ySuffix: "%"
        });

        // Panel 2: Output Gap & Policy Stance vs Taylor Benchmark
        const p2Grid = document.getElementById("panel2-grid");
        const wrapGap = document.getElementById("wrap-gap");
        const wrapTaylor = document.getElementById("wrap-taylor");
        if (state.panel2Mode === "split") {
          p2Grid.className = "panel-split-2 two-col";
          wrapGap.classList.remove("hidden");
          wrapTaylor.classList.remove("hidden");
        } else if (state.panel2Mode === "stance") {
          p2Grid.className = "panel-split-2";
          wrapGap.classList.remove("hidden");
          wrapTaylor.classList.add("hidden");
        } else {
          p2Grid.className = "panel-split-2";
          wrapGap.classList.add("hidden");
          wrapTaylor.classList.remove("hidden");
        }

        const gapWidth = state.panel2Mode === "split" ? 560 : 1120;
        const gapHeight = state.panel2Mode === "split" ? 255 : 270;

        drawTimeSeriesChart({
          svgId: "chart-gap",
          width: gapWidth,
          height: gapHeight,
          quarters,
          seriesList: [
            { values: ser.true_output_gap, color: "#34d399", width: 2.0 },
            { values: ser.hp_cycle, color: "#fbbf24", width: 2.0 },
            { values: ser.taylor_policy_gap, color: "#38bdf8", width: 1.6 }
          ],
          barSeries: { values: ser.taylor_policy_gap },
          bandSpec: null,
          recessionSpans,
          startOffset: 0
        });

        drawTimeSeriesChart({
          svgId: "chart-taylor",
          width: gapWidth,
          height: gapHeight,
          quarters,
          seriesList: [
            { values: ser.nominal_rate, color: "#94a3b8", width: 1.7, dash: "3 3" },
            { values: ser.taylor_nominal_rate, color: "#f59e0b", width: 2.2 }
          ],
          bandSpec: null,
          recessionSpans,
          startOffset: 0,
          ySuffix: "%"
        });

        // Panel 3: Standardized (or Raw) Innovations + ACF Bar Chart
        const innovQ = quarters.slice(1);
        const isStd = state.innovMode === "std";
        const innovVals = isStd ? ser.standardized_innovations.slice(1) : ser.innovations.slice(1);
        const innovUpper = isStd ? innovQ.map(() => 1.96) : ser.innovation_band.slice(1);
        const innovLower = innovUpper.map((v) => -v);

        document.getElementById("innov-subpanel-title").textContent = isStd
          ? "Standardized Kalman Innovations z_t = v_t / sqrt(F_t) (+/-1.96 band)"
          : "Raw One-Step-Ahead Innovations v_t (+/-1.96*sqrt(F_t) band)";

        drawTimeSeriesChart({
          svgId: "chart-innov",
          width: 740,
          height: 250,
          quarters: innovQ,
          seriesList: [{ values: innovVals, color: "#fb7185", width: 1.8 }],
          bandSpec: { upper: innovUpper, lower: innovLower, color: "#fb7185", outline: true },
          recessionSpans: null,
          startOffset: 1,
          highlightOutliers: isStd,
          outlierThreshold: 1.96
        });

        const resDiag = payload.residual_diagnostics;
        const nEff = Math.max(1, quarters.length - (resDiag.skip_initial || 1));
        drawAcfChart(resDiag.acf || [], resDiag.pacf || [], nEff);

        const targetIdx = state.pinnedIdx !== null
          ? Math.min(state.pinnedIdx, quarters.length - 1)
          : quarters.length - 1;
        updateInspector(targetIdx, state.pinnedIdx === null);
      }

      function updateDiagnosticCards(payload) {
        const d = payload.diagnostics;
        const resDiag = payload.residual_diagnostics;
        const mleLL = payload.mle.local_level;
        const params = payload.params;

        const snr = params.r > 0 ? params.q / params.r : 0;
        document.getElementById("metric-snr").textContent = snr.toFixed(4);
        document.getElementById("metric-snr-sub").textContent =
          `MLE: ${mleLL.signal_to_noise.toFixed(4)} | q=${params.q.toFixed(4)}, r=${params.r.toFixed(4)}`;
        setBadge("badge-snr", snr === 0 ? "Constant r*" : "Active", "ok");

        document.getElementById("metric-mle-ll").textContent = d.mle_log_likelihood.toFixed(2);
        document.getElementById("metric-ll-sub").textContent =
          `Filter: ${d.log_likelihood.toFixed(2)} | LLT: ${d.llt_mle_log_likelihood.toFixed(2)}`;
        setBadge("badge-mle", mleLL.converged ? `Converged (${mleLL.n_evals})` : "MaxIter", mleLL.converged ? "ok" : "warn");

        const lbQ = resDiag.ljung_box_q;
        const lbP = resDiag.ljung_box_p_value;
        document.getElementById("metric-lb").textContent = `Q=${lbQ.toFixed(2)} (p=${lbP.toFixed(3)})`;
        document.getElementById("metric-acf").textContent =
          `Lag-1 ACF: ${d.innovation_lag1_autocorr.toFixed(3)} | Raw Q: ${d.ljung_box_q.toFixed(2)}`;
        setBadge("badge-lb", lbP > 0.05 ? "White Noise" : "Serial Corr.", lbP > 0.05 ? "ok" : "warn");

        const jbS = resDiag.jarque_bera_stat;
        const jbP = resDiag.jarque_bera_p_value;
        document.getElementById("metric-jb").textContent = `JB=${jbS.toFixed(2)} (p=${jbP.toFixed(3)})`;
        document.getElementById("metric-jb-sub").textContent =
          `Skew: ${resDiag.skewness.toFixed(3)} | Ex.Kurt: ${resDiag.excess_kurtosis.toFixed(3)}`;
        setBadge("badge-jb", jbP > 0.05 ? "Gaussian" : "Non-Normal", jbP > 0.05 ? "ok" : "warn");

        document.getElementById("metric-rstar-rmse").textContent = `RTS ${d.smoothed_r_star_rmse.toFixed(3)} pp`;
        document.getElementById("metric-rstar-sub").textContent =
          `Filt: ${d.r_star_rmse.toFixed(3)} | MLE: ${d.mle_smoothed_r_star_rmse.toFixed(3)} pp`;

        document.getElementById("metric-gap-rmse").textContent = `Gap ${d.output_gap_rmse.toFixed(3)} pp`;
        document.getElementById("metric-taylor-sub").textContent =
          `Taylor RMSE: ${d.taylor_nominal_rmse.toFixed(3)} | Mean Stance: ${fmtSigned(d.mean_policy_rate_gap, 3, " pp")}`;

        const qList = payload.quarters;
        document.getElementById("pill-sample").textContent =
          `Sample: ${qList[0]}–${qList[qList.length - 1]} (${params.n_quarters}Q)`;

        const pgRmse = document.getElementById("playground-rmse");
        if (pgRmse) {
          pgRmse.textContent =
            `True r* Recovery RMSE — Filtered: ${d.r_star_rmse.toFixed(3)} pp | RTS Smoothed: ${d.smoothed_r_star_rmse.toFixed(3)} pp | MLE: ${d.mle_smoothed_r_star_rmse.toFixed(3)} pp`;
        }
        const meta = payload.metadata || {};
        if (meta.description) {
          document.getElementById("regime-desc").textContent = meta.description;
        }
      }

      function syncPlaygroundFromMeta(meta) {
        if (!meta) return;
        if (Number.isFinite(meta.trend_drift)) {
          document.getElementById("input-drift").value = Number(meta.trend_drift).toFixed(2);
        }
        const vol = Number.isFinite(meta.shock_volatility) ? meta.shock_volatility : meta.policy_shock_std;
        if (Number.isFinite(vol)) {
          document.getElementById("input-volatility").value = Number(vol).toFixed(2);
        }
        if (Number.isFinite(meta.n_quarters)) {
          document.getElementById("input-sample-size").value = String(meta.n_quarters);
        }
        if (Number.isFinite(meta.seed)) {
          document.getElementById("input-seed").value = String(meta.seed);
          document.getElementById("input-pg-seed").value = String(meta.seed);
        }
        syncSlidersFromInputs();
      }

      async function loadRegimesList() {
        try {
          const resp = await fetch("/api/regimes");
          if (!resp.ok) return;
          const data = await resp.json();
          if (!Array.isArray(data.regimes) || data.regimes.length === 0) return;
          state.regimes = data.regimes;
          const sel = document.getElementById("select-regime");
          const current = sel.value || "baseline";
          sel.innerHTML = "";
          for (const reg of data.regimes) {
            const opt = document.createElement("option");
            opt.value = reg.id;
            opt.textContent = reg.name;
            sel.appendChild(opt);
          }
          const customOpt = document.createElement("option");
          customOpt.value = "custom";
          customOpt.textContent = "Synthetic Playground (Custom)";
          sel.appendChild(customOpt);
          sel.value = current;
        } catch (_err) {
          // Keep static fallback options if regime metadata request fails.
        }
      }

      async function fetchGenerate(fitMle = false) {
        const statusBar = document.getElementById("status-bar");
        const statusText = document.getElementById("status-text");
        const pill = document.getElementById("pill-status");

        const body = {
          drift: parseFloat(document.getElementById("input-drift").value),
          shock_volatility: parseFloat(document.getElementById("input-volatility").value),
          n_quarters: parseInt(document.getElementById("input-sample-size").value, 10),
          seed: parseInt(document.getElementById("input-pg-seed").value, 10),
          lamb: parseFloat(document.getElementById("input-lamb").value),
          q: parseFloat(document.getElementById("input-q").value),
          r: parseFloat(document.getElementById("input-r").value),
          fit_mle: Boolean(fitMle)
        };

        document.getElementById("input-seed").value = String(body.seed);
        state.mode = "custom";
        state.regime = "custom";
        document.getElementById("select-regime").value = "custom";

        statusBar.className = "";
        statusText.textContent = fitMle
          ? "Generating synthetic series & fitting MLE..."
          : "Generating synthetic series, filtering, and RTS smoothing...";
        pill.className = "pill warn";
        pill.innerHTML = '<span class="dot-pulse"></span>Generating';

        try {
          const resp = await fetch("/api/generate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body)
          });
          const payload = await resp.json();
          if (!resp.ok) {
            throw new Error(payload.error || `HTTP ${resp.status}`);
          }

          if (fitMle) {
            document.getElementById("input-q").value = payload.params.q.toFixed(5);
            document.getElementById("input-r").value = payload.params.r.toFixed(5);
            syncSlidersFromInputs();
          }

          state.payload = payload;
          updateDiagnosticCards(payload);
          renderAllCharts();

          pill.className = "pill live";
          pill.innerHTML = '<span class="dot-pulse"></span>Ready';
          statusText.textContent =
            `Generated custom series: drift=${body.drift.toFixed(2)}, vol=${body.shock_volatility.toFixed(2)}, N=${payload.params.n_quarters}, seed=${payload.params.seed} | RTS RMSE=${payload.diagnostics.smoothed_r_star_rmse.toFixed(3)} pp.`;
        } catch (err) {
          statusBar.className = "error";
          statusText.textContent = `Error: ${err.message}`;
          pill.className = "pill err";
          pill.innerHTML = '<span class="dot-pulse"></span>Error';
        }
      }

      async function fetchAndRender(endpoint) {
        if (state.mode === "custom") {
          return fetchGenerate(endpoint === "/api/mle");
        }

        const statusBar = document.getElementById("status-bar");
        const statusText = document.getElementById("status-text");
        const pill = document.getElementById("pill-status");

        const lamb = document.getElementById("input-lamb").value;
        const q = document.getElementById("input-q").value;
        const r = document.getElementById("input-r").value;
        const seed = document.getElementById("input-seed").value;

        const qs = endpoint === "/api/mle"
          ? new URLSearchParams({ lamb, seed })
          : new URLSearchParams({ lamb, q, r, seed });
        if (state.regime && state.regime !== "baseline" && state.regime !== "custom") {
          qs.set("regime", state.regime);
        }

        statusBar.className = "";
        statusText.textContent = endpoint === "/api/mle"
          ? "Optimizing profile log-likelihood (MLE)..."
          : "Estimating state-space filter & RTS smoother...";
        pill.className = "pill warn";
        pill.innerHTML = '<span class="dot-pulse"></span>Computing';

        try {
          const resp = await fetch(`${endpoint}?${qs.toString()}`);
          const payload = await resp.json();
          if (!resp.ok) {
            throw new Error(payload.error || `HTTP ${resp.status}`);
          }

          if (endpoint === "/api/mle") {
            document.getElementById("input-q").value = payload.params.q.toFixed(5);
            document.getElementById("input-r").value = payload.params.r.toFixed(5);
            syncSlidersFromInputs();
          }

          state.payload = payload;
          updateDiagnosticCards(payload);
          renderAllCharts();

          pill.className = "pill live";
          pill.innerHTML = '<span class="dot-pulse"></span>Ready';
          const regLabel = (payload.metadata && payload.metadata.regime_name) || state.regime;
          statusText.textContent =
            `Updated [${regLabel}]: seed=${payload.params.seed}, lambda=${payload.params.lamb}, q=${payload.params.q.toFixed(4)}, r=${payload.params.r.toFixed(4)} (${payload.params.n_quarters} quarters).`;
        } catch (err) {
          statusBar.className = "error";
          statusText.textContent = `Error: ${err.message}`;
          pill.className = "pill err";
          pill.innerHTML = '<span class="dot-pulse"></span>Error';
        }
      }

      function buildCsvFromPayload(payload) {
        const ser = payload.series;
        const ciLo = state.ciMode === "filtered"
          ? ser.filtered_r_star_lower
          : state.ciMode === "mle"
            ? ser.mle_smoothed_r_star_lower
            : ser.smoothed_r_star_lower;
        const ciHi = state.ciMode === "filtered"
          ? ser.filtered_r_star_upper
          : state.ciMode === "mle"
            ? ser.mle_smoothed_r_star_upper
            : ser.smoothed_r_star_upper;

        const lines = ["date,observed,filtered,smoothed,ci_lower,ci_upper,taylor_gap"];
        for (let i = 0; i < payload.quarters.length; i++) {
          lines.push([
            payload.quarters[i],
            Number(ser.real_rate[i]).toFixed(6),
            Number(ser.filtered_r_star[i]).toFixed(6),
            Number(ser.smoothed_r_star[i]).toFixed(6),
            Number(ciLo[i]).toFixed(6),
            Number(ciHi[i]).toFixed(6),
            Number(ser.taylor_policy_gap[i]).toFixed(6)
          ].join(","));
        }
        return lines.join("\\n") + "\\n";
      }

      function exportCsv() {
        if (!state.payload) return;
        const csvText = buildCsvFromPayload(state.payload);
        const blob = new Blob([csvText], { type: "text/csv;charset=utf-8" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        const suffix = state.mode === "custom" ? `custom_seed${state.payload.params.seed}` : state.regime;
        a.href = url;
        a.download = `neutral_rate_${suffix}.csv`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        setTimeout(() => URL.revokeObjectURL(url), 1000);
        document.getElementById("status-text").textContent =
          `Exported ${state.payload.quarters.length} rows to neutral_rate_${suffix}.csv.`;
      }

      function runEstimate() {
        return fetchAndRender("/api/estimate");
      }

      function syncSlidersFromInputs() {
        const lamb = parseFloat(document.getElementById("input-lamb").value);
        const q = parseFloat(document.getElementById("input-q").value);
        const r = parseFloat(document.getElementById("input-r").value);
        const drift = parseFloat(document.getElementById("input-drift").value);
        const vol = parseFloat(document.getElementById("input-volatility").value);
        const sampleSize = parseFloat(document.getElementById("input-sample-size").value);
        if (Number.isFinite(lamb)) document.getElementById("range-lamb").value = Math.min(6400, Math.max(0, lamb));
        if (Number.isFinite(q)) document.getElementById("range-q").value = Math.min(0.5, Math.max(0, q));
        if (Number.isFinite(r)) document.getElementById("range-r").value = Math.min(2.0, Math.max(0.02, r));
        if (Number.isFinite(drift)) document.getElementById("range-drift").value = Math.min(1.5, Math.max(-0.2, drift));
        if (Number.isFinite(vol)) document.getElementById("range-volatility").value = Math.min(1.5, Math.max(0.05, vol));
        if (Number.isFinite(sampleSize)) document.getElementById("range-sample-size").value = Math.min(240, Math.max(40, sampleSize));
      }

      let sliderTimer = null;
      function scheduleEstimate() {
        clearTimeout(sliderTimer);
        sliderTimer = setTimeout(runEstimate, 110);
      }

      // Wire slider <-> numeric inputs
      for (const [inputId, rangeId] of [
        ["input-lamb", "range-lamb"],
        ["input-q", "range-q"],
        ["input-r", "range-r"]
      ]) {
        const numEl = document.getElementById(inputId);
        const rngEl = document.getElementById(rangeId);
        rngEl.addEventListener("input", () => {
          numEl.value = rngEl.value;
          scheduleEstimate();
        });
        numEl.addEventListener("change", () => {
          syncSlidersFromInputs();
          loadRegimesList();
      runEstimate();
        });
      }

      for (const [inputId, rangeId] of [
        ["input-drift", "range-drift"],
        ["input-volatility", "range-volatility"],
        ["input-sample-size", "range-sample-size"]
      ]) {
        const numEl = document.getElementById(inputId);
        const rngEl = document.getElementById(rangeId);
        rngEl.addEventListener("input", () => {
          numEl.value = rngEl.value;
        });
        numEl.addEventListener("change", syncSlidersFromInputs);
      }

      document.getElementById("input-seed").addEventListener("change", () => {
        document.getElementById("input-pg-seed").value = document.getElementById("input-seed").value;
        if (state.mode === "regime" && state.regime !== "baseline") {
          state.regime = "baseline";
          document.getElementById("select-regime").value = "baseline";
        }
        runEstimate();
      });
      document.getElementById("input-pg-seed").addEventListener("change", () => {
        document.getElementById("input-seed").value = document.getElementById("input-pg-seed").value;
      });
      document.getElementById("btn-seed-prev").addEventListener("click", () => {
        const elSeed = document.getElementById("input-seed");
        const nextVal = Math.max(0, (parseInt(elSeed.value, 10) || 0) - 1);
        elSeed.value = nextVal;
        document.getElementById("input-pg-seed").value = nextVal;
        if (state.mode === "regime" && state.regime !== "baseline") {
          state.regime = "baseline";
          document.getElementById("select-regime").value = "baseline";
        }
        runEstimate();
      });
      document.getElementById("btn-seed-next").addEventListener("click", () => {
        const elSeed = document.getElementById("input-seed");
        const nextVal = Math.max(0, (parseInt(elSeed.value, 10) || 0) + 1);
        elSeed.value = nextVal;
        document.getElementById("input-pg-seed").value = nextVal;
        if (state.mode === "regime" && state.regime !== "baseline") {
          state.regime = "baseline";
          document.getElementById("select-regime").value = "baseline";
        }
        runEstimate();
      });

      document.getElementById("select-regime").addEventListener("change", (evt) => {
        const val = evt.target.value;
        state.pinnedIdx = null;
        if (val === "custom") {
          fetchGenerate(false);
          return;
        }
        state.mode = "regime";
        state.regime = val;
        const found = state.regimes.find((item) => item.id === val);
        if (found) {
          syncPlaygroundFromMeta(found);
          document.getElementById("regime-desc").textContent = found.description || "";
        }
        runEstimate();
      });

      document.getElementById("btn-generate").addEventListener("click", () => {
        state.pinnedIdx = null;
        fetchGenerate(false);
      });
      document.getElementById("btn-export-csv").addEventListener("click", exportCsv);

      document.querySelectorAll(".preset-lamb").forEach((btn) => {
        btn.addEventListener("click", () => {
          document.getElementById("input-lamb").value = btn.dataset.lamb;
          syncSlidersFromInputs();
          runEstimate();
        });
      });

      document.getElementById("btn-run").addEventListener("click", runEstimate);
      document.getElementById("btn-mle").addEventListener("click", () => fetchAndRender("/api/mle"));
      document.getElementById("btn-reset").addEventListener("click", () => {
        document.getElementById("input-lamb").value = DEFAULTS.lamb;
        document.getElementById("input-q").value = DEFAULTS.q;
        document.getElementById("input-r").value = DEFAULTS.r;
        document.getElementById("input-seed").value = DEFAULTS.seed;
        document.getElementById("input-pg-seed").value = DEFAULTS.seed;
        document.getElementById("input-drift").value = DEFAULTS.drift;
        document.getElementById("input-volatility").value = DEFAULTS.volatility;
        document.getElementById("input-sample-size").value = DEFAULTS.sampleSize;
        state.mode = "regime";
        state.regime = "baseline";
        document.getElementById("select-regime").value = "baseline";
        state.pinnedIdx = null;
        syncSlidersFromInputs();
        runEstimate();
      });

      document.querySelectorAll("[data-layer]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const key = btn.dataset.layer;
          state.layers[key] = !state.layers[key];
          btn.classList.toggle("active", state.layers[key]);
          renderAllCharts();
        });
      });

      document.getElementById("select-ci").addEventListener("change", (evt) => {
        state.ciMode = evt.target.value;
        renderAllCharts();
      });

      document.querySelectorAll(".panel2-mode").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.panel2Mode = btn.dataset.mode;
          document.querySelectorAll(".panel2-mode").forEach((b) => b.classList.toggle("active", b === btn));
          renderAllCharts();
        });
      });

      document.querySelectorAll(".innov-mode").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.innovMode = btn.dataset.innov;
          document.querySelectorAll(".innov-mode").forEach((b) => b.classList.toggle("active", b === btn));
          renderAllCharts();
        });
      });

      document.getElementById("btn-pacf-toggle").addEventListener("click", (evt) => {
        state.showPacf = !state.showPacf;
        evt.currentTarget.classList.toggle("active", state.showPacf);
        renderAllCharts();
      });

      document.getElementById("readout-mode").addEventListener("click", () => {
        if (state.pinnedIdx !== null && state.payload) {
          state.pinnedIdx = null;
          updateInspector(state.payload.quarters.length - 1, true);
        }
      });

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


def _parse_body_float(
    body: dict[str, Any],
    name: str,
    default: float,
    *,
    allow_negative: bool = False,
    allow_zero: bool = True,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if name not in body or body[name] is None:
        return default
    raw = body[name]
    if isinstance(raw, bool):
        raise ValueError(f"Parameter '{name}' must be a finite number, got boolean")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Parameter '{name}' must be a finite number, got '{raw}'") from exc
    if not math.isfinite(value):
        raise ValueError(f"Parameter '{name}' must be finite, got '{raw}'")
    if not allow_negative:
        if allow_zero and value < 0.0:
            raise ValueError(f"Parameter '{name}' must be >= 0, got {value}")
        if not allow_zero and value <= 0.0:
            raise ValueError(f"Parameter '{name}' must be > 0, got {value}")
    if min_value is not None and value < min_value:
        raise ValueError(f"Parameter '{name}' must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"Parameter '{name}' must be <= {max_value}, got {value}")
    return value


def _parse_body_int(
    body: dict[str, Any],
    name: str,
    default: int,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if name not in body or body[name] is None:
        return default
    raw = body[name]
    if isinstance(raw, bool) or isinstance(raw, float):
        raise ValueError(f"Parameter '{name}' must be an integer, got '{raw}'")
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Parameter '{name}' must be an integer, got '{raw}'") from exc
    if min_value is not None and value < min_value:
        raise ValueError(f"Parameter '{name}' must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"Parameter '{name}' must be <= {max_value}, got {value}")
    return value


class DiagnosticRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the neutral-rate diagnostic workbench."""

    def __init__(
        self,
        *args: Any,
        fixture_series: MacroSeries,
        fixtures_dir: Path = FIXTURES_DIR,
        **kwargs: Any,
    ) -> None:
        self.fixture_series = fixture_series
        self.fixtures_dir = fixtures_dir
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

    def _send_csv(self, status: HTTPStatus, csv_text: str, filename: str = "neutral_rate_estimate.csv") -> None:
        body = csv_text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/csv; charset=utf-8")
        self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            content_len = int(raw_len)
        except ValueError as exc:
            raise ValueError(f"Invalid Content-Length header: '{raw_len}'") from exc
        if content_len < 0 or content_len > 1_048_576:
            raise ValueError(f"Invalid request body size: {content_len}")
        raw = self.rfile.read(content_len) if content_len > 0 else b"{}"
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON request body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("Request body must be a JSON object")
        return parsed

    def _resolve_series(self, seed: int, regime: str | None = None) -> MacroSeries:
        if regime and regime != "baseline":
            return load_regime_fixture(regime, fixtures_dir=self.fixtures_dir)
        fixture_seed = int(self.fixture_series.metadata.get("seed", 42))
        if seed == fixture_seed:
            return self.fixture_series
        return generate_synthetic_macro(
            n_quarters=len(self.fixture_series),
            seed=seed,
        )

    def _build_generated_payload(self, body: dict[str, Any]) -> dict[str, Any]:
        drift_key = "drift" if "drift" in body else "trend_drift"
        drift = _parse_body_float(body, drift_key, 0.55, allow_negative=True, min_value=-5.0, max_value=5.0)
        vol = _parse_body_float(body, "shock_volatility", 0.35, allow_zero=True, max_value=10.0)
        size_key = "n_quarters" if "n_quarters" in body else "sample_size"
        n_quarters = _parse_body_int(body, size_key, 120, min_value=16, max_value=400)
        seed = _parse_body_int(body, "seed", 42, min_value=0)
        lamb = _parse_body_float(body, "lamb", 1600.0, allow_zero=True)
        q = _parse_body_float(body, "q", 0.04, allow_zero=True)
        r = _parse_body_float(body, "r", 0.35, allow_zero=False)
        r_star_shock_std = (
            _parse_body_float(body, "r_star_shock_std", 0.14, allow_zero=True, max_value=5.0)
            if "r_star_shock_std" in body and body["r_star_shock_std"] is not None
            else None
        )
        initial_r_star = _parse_body_float(body, "initial_r_star", 2.6, allow_negative=True, min_value=-10.0, max_value=20.0)
        regime_shift = _parse_body_float(body, "regime_shift", -1.6, allow_negative=True, min_value=-15.0, max_value=15.0)
        zlb_floor = (
            _parse_body_float(body, "zlb_floor", 0.125, allow_negative=True, min_value=-5.0, max_value=10.0)
            if "zlb_floor" in body and body["zlb_floor"] is not None
            else None
        )
        fit_mle = bool(body.get("fit_mle", False))

        series = generate_playground_series(
            drift=drift,
            shock_volatility=vol,
            n_quarters=n_quarters,
            seed=seed,
            r_star_shock_std=r_star_shock_std,
            initial_r_star=initial_r_star,
            regime_shift=regime_shift,
            zlb_floor=zlb_floor,
        )
        if fit_mle:
            ll_mle = optimize_local_level_mle(series.real_rate)
            q = ll_mle.state_var
            r = ll_mle.obs_var
        return build_estimate_payload(series, lamb=lamb, q=q, r=r)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/":
            self._send_html(HTTPStatus.OK, WORKBENCH_HTML)
            return

        if path == "/api/regimes":
            self._send_json(HTTPStatus.OK, {"regimes": list_regimes(self.fixtures_dir)})
            return

        if path == "/api/series":
            query = parse_qs(parsed.query, keep_blank_values=True)
            regime = query.get("regime", [None])[-1]
            if regime:
                try:
                    series = load_regime_fixture(regime, fixtures_dir=self.fixtures_dir)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, series.to_dict())
                return
            self._send_json(HTTPStatus.OK, self.fixture_series.to_dict())
            return

        if path == "/api/estimate":
            query = parse_qs(parsed.query, keep_blank_values=True)
            regime = query.get("regime", [None])[-1]
            try:
                lamb = _parse_float_param(query, "lamb", 1600.0, allow_zero=True)
                q = _parse_float_param(query, "q", 0.04, allow_zero=True)
                r = _parse_float_param(query, "r", 0.35, allow_zero=False)
                fixture_seed = int(self.fixture_series.metadata.get("seed", 42))
                seed = _parse_seed_param(query, default=fixture_seed)
                series = self._resolve_series(seed, regime=regime)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            payload = build_estimate_payload(series, lamb=lamb, q=q, r=r)
            self._send_json(HTTPStatus.OK, payload)
            return

        if path == "/api/mle":
            query = parse_qs(parsed.query, keep_blank_values=True)
            regime = query.get("regime", [None])[-1]
            try:
                lamb = _parse_float_param(query, "lamb", 1600.0, allow_zero=True)
                fixture_seed = int(self.fixture_series.metadata.get("seed", 42))
                seed = _parse_seed_param(query, default=fixture_seed)
                series = self._resolve_series(seed, regime=regime)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            ll_mle = optimize_local_level_mle(series.real_rate)
            payload = build_estimate_payload(
                series,
                lamb=lamb,
                q=ll_mle.state_var,
                r=ll_mle.obs_var,
            )
            self._send_json(HTTPStatus.OK, payload)
            return

        if path == "/api/export.csv":
            query = parse_qs(parsed.query, keep_blank_values=True)
            regime = query.get("regime", [None])[-1]
            ci_mode = query.get("ci_mode", ["smoothed"])[-1]
            try:
                lamb = _parse_float_param(query, "lamb", 1600.0, allow_zero=True)
                q = _parse_float_param(query, "q", 0.04, allow_zero=True)
                r = _parse_float_param(query, "r", 0.35, allow_zero=False)
                fixture_seed = int(self.fixture_series.metadata.get("seed", 42))
                seed = _parse_seed_param(query, default=fixture_seed)
                series = self._resolve_series(seed, regime=regime)
                payload = build_estimate_payload(series, lamb=lamb, q=q, r=r)
                csv_text = format_estimate_csv(payload, ci_mode=ci_mode)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            suffix = regime if regime in REGIME_SPECS else f"seed{seed}"
            self._send_csv(HTTPStatus.OK, csv_text, filename=f"neutral_rate_{suffix}.csv")
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/generate":
            try:
                body = self._read_json_body()
                payload = self._build_generated_payload(body)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.OK, payload)
            return

        if path == "/api/export.csv":
            try:
                body = self._read_json_body()
                ci_mode = str(body.get("ci_mode", "smoothed"))
                payload = self._build_generated_payload(body)
                csv_text = format_estimate_csv(payload, ci_mode=ci_mode)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            self._send_csv(HTTPStatus.OK, csv_text, filename="neutral_rate_custom.csv")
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
        fixtures_dir = target.parent
    else:
        series = generate_synthetic_macro(n_quarters=120, seed=42)
        fixtures_dir = FIXTURES_DIR

    handler_cls = partial(DiagnosticRequestHandler, fixture_series=series, fixtures_dir=fixtures_dir)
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
