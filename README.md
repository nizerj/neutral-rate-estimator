# Neutral Rate Estimator (`neutral-rate-estimator`)

An unobserved-components macroeconomic filtering and natural interest rate ($r^*$) estimation engine implemented in Python and NumPy.

The project provides a deterministic synthetic macroeconomic data-generating process (DGP), exact linear-algebra and state-space filtering primitives, econometric innovation diagnostics, macroeconomic regime fixtures, a synthetic data playground, CSV export, and a zero-dependency interactive SVG diagnostic workbench served over HTTP for Chrome.

## Architecture

```
neutral-rate-estimator/
├── fixtures/
│   ├── synthetic_macro.json      # Pre-generated 120-quarter baseline series (seed=42)
│   ├── great_moderation.json     # Low-volatility expansion regime fixture (1985-2007)
│   ├── inflation_shock.json      # Supply-driven inflation surge regime fixture (1970-1994)
│   └── zlb_regime.json           # Zero lower bound (0.125% ELB) regime fixture (2000-2024)
├── src/
│   └── neutral_rate/
│       ├── __init__.py
│       ├── synthetic.py          # Quarterly macro DGP, regime fixtures, playground generator & JSON I/O
│       ├── filters.py            # HP filter, local-level/LLT Kalman filters, RTS smoother & profile MLE
│       ├── diagnostics.py        # Ground-truth RMSE/MAE, ACF/PACF, Ljung-Box Q, Jarque-Bera, Taylor rule & CSV export
│       └── server.py             # Local HTTP/SVG diagnostic workbench & REST API
└── tests/
    ├── test_synthetic.py
    ├── test_filters.py
    ├── test_smoother_mle.py
    ├── test_diagnostics.py
    ├── test_server.py
    └── test_milestone3.py
```

## Implemented

1. **Synthetic Macroeconomic DGP & Regime Fixtures (`synthetic.py`, `fixtures/`)**
   - Generates quarterly records (`quarter`, `log_gdp`, `core_inflation`, `nominal_rate`, `real_rate`) together with known latent states (`true_r_star`, `true_y_star`, `true_output_gap`).
   - Models potential output $y_t^*$ as a random walk with drift, the output gap $\tilde{y}_t$ as a stationary AR(2) process responding to the lagged real-rate gap, core inflation via a Phillips curve, and the natural rate $r_t^*$ with a smooth logistic regime shift and random-walk innovations.
   - Deterministic fixture serialization and loading for the baseline series (`fixtures/synthetic_macro.json`) and three macroeconomic regime fixtures:
     - `fixtures/great_moderation.json` (low-volatility expansion with anchored inflation)
     - `fixtures/inflation_shock.json` (inflation surge with elevated volatility and tightening)
     - `fixtures/zlb_regime.json` (secular $r^*$ decline binding against the 0.125% effective lower bound)
   - Synthetic playground generator (`generate_playground_series`) parameterized by trend drift, shock volatility, sample size, and RNG seed.

2. **Filtering, Smoothing & MLE Primitives (`filters.py`)**
   - **Hodrick-Prescott Filter (`hp_filter`)**: Solves the second-difference penalized least-squares system $(I + \lambda K^\top K)\tau = y$ exactly via NumPy linear algebra, returning `(trend, cycle)`.
   - **Univariate Local-Level & Local-Linear-Trend Kalman Filters (`LocalLevelKalmanFilter`, `LocalLinearTrendKalmanFilter`)**: Forward pass computing predicted states, filtered states, variances, innovations, Kalman gains, and Gaussian marginal log-likelihoods.
   - **Rauch-Tung-Striebel Smoother (`rts_smooth`) & Profile MLE (`optimize_local_level_mle`, `optimize_llt_mle`)**: Two-sided smoothed $r^*$ trajectories with 95% confidence bands and L-BFGS-B / profile likelihood variance estimation.

3. **Econometric Diagnostics & CSV Export (`diagnostics.py`)**
   - Ground-truth accuracy metrics (RMSE and MAE) for filtered $r^*$, RTS smoothed $r^*$, MLE smoothed $r^*$, and HP output-gap estimates.
   - Innovation diagnostics: standardized innovations, sample ACF/PACF, Ljung-Box $Q$ statistic with $\chi^2$ $p$-value, Jarque-Bera normality test, and Taylor-rule policy-rate benchmark and policy gap.
   - CSV export (`format_estimate_csv`) producing `date,observed,filtered,smoothed,ci_lower,ci_upper,taylor_gap`.

4. **Interactive SVG Diagnostic Workbench (`server.py`)**
   - Pure stdlib `http.server` serving a self-contained HTML/CSS/SVG page (zero external URLs or CDNs) with interactive synchronized-crosshair SVG charts for $r^*$ decomposition, output gap and Taylor benchmark, standardized innovations, and sample ACF/PACF.
   - Regime fixture selector (`GET /api/regimes`) to switch between Baseline, Great Moderation, Inflation Shock, and Zero Lower Bound fixtures.
   - Synthetic Data Playground with controls for trend drift, shock volatility, sample size, and seed (`POST /api/generate`), running the filter and smoother and displaying true $r^*$ recovery RMSE.
   - One-click CSV export (`GET /api/export.csv`, `POST /api/export.csv`, and client-side download) of date, observed rate, filtered $r^*$, smoothed $r^*$, 95% CI lower/upper bounds, and Taylor gap.

## Running Tests and the Workbench

Run the test suite from the repository root:

```bash
pytest -v
```

Start the local HTTP/Chrome diagnostic workbench (with `PYTHONPATH=src` if the package is not editable-installed):

```bash
PYTHONPATH=src python3 -m neutral_rate.server --port 8080
```

Pass `--no-browser` to start the server without launching a browser tab:

```bash
PYTHONPATH=src python3 -m neutral_rate.server --host 127.0.0.1 --port 8080 --no-browser
```

Available HTTP endpoints:
- `GET /`: Interactive SVG diagnostic workbench.
- `GET /api/regimes`: Metadata list of available macroeconomic regime fixtures.
- `GET /api/series`: Baseline synthetic macro fixture (or `?regime=<id>` for a named regime fixture).
- `GET /api/estimate?lamb=1600&q=0.04&r=0.35&seed=42`: Runs HP filtering, local-level Kalman filtering, RTS smoothing, MLE, Taylor benchmark, and diagnostics, returning JSON (supports optional `regime=<id>`).
- `GET /api/mle?lamb=1600&seed=42`: Fits local-level MLE variance parameters and returns the full estimate payload (supports optional `regime=<id>`).
- `POST /api/generate`: Generates a custom synthetic series from `{drift, shock_volatility, n_quarters, seed, lamb, q, r}`, runs the filter and smoother, and returns the full estimate payload with true $r^*$ recovery RMSE.
- `GET /api/export.csv` and `POST /api/export.csv`: Exports `date,observed,filtered,smoothed,ci_lower,ci_upper,taylor_gap` as CSV.

## Remaining C2 Roadmap (8+ Hours)

- **General Multivariate State-Space Engine**: Support vector observations $y_t = Z_t \alpha_t + d_t + \varepsilon_t$ and state transitions $\alpha_{t+1} = T_t \alpha_t + c_t + R_t \eta_t$ with time-invariant or time-varying system matrices.
- **Rauch-Tung-Striebel (RTS) Smoother**: Full backward pass computing two-sided smoothed state estimates $\hat{\alpha}_{t|T}$, smoothed state covariances $V_{t|T}$, and disturbance smoothing for diagnostic decomposition.
- **Exact Diffuse Initialization**: Implement Koopman (1997) / Durbin-Koopman exact diffuse Kalman filter and smoother ($P_\infty$, $P_*$, exact $F_\infty$ / $F_*$ switching) to handle integrated latent trends ($y_t^*$, $g_t$, $z_t$) without arbitrary large-variance approximations.
- **Maximum Likelihood Estimation (L-BFGS-B / EM)**: Parameter estimation over unconstrained variance/coefficient transforms with numerical/analytical score checks, plus Monte Carlo standard errors and Stock-Watson median unbiased estimation for small-variance trend-break parameters ($\lambda_g$, $\lambda_z$).
- **Laubach-Williams & Holston-Laubach-Williams (HLW) $r^*$ Decomposition**: Full multi-stage structural estimation decomposing $r_t^* = c \cdot g_t + z_t$ into trend output growth $g_t$ and other persistent factors $z_t$, jointly with latent potential GDP $y_t^*$ and the Phillips/IS curves.

## Done-When Benchmark

- Across 100 synthetic macroeconomic series covering varying trend-growth drifts, regime shifts, and signal-to-noise ratios, the multivariate state-space filter, exact diffuse initialization, RTS smoother, and MLE parameter estimates match `statsmodels.tsa.statespace.MLEModel` filtered/smoothed state paths and marginal log-likelihoods within `1e-6`.
