# Neutral Rate Estimator (`neutral-rate-estimator`)

An unobserved-components macroeconomic filtering and natural interest rate ($r^*$) estimation engine implemented in Python and NumPy.

The project provides a deterministic synthetic macroeconomic data-generating process (DGP), exact linear-algebra and state-space filtering primitives, econometric innovation diagnostics, and a zero-dependency interactive SVG diagnostic workbench served over HTTP for Chrome.

## Architecture

```
neutral-rate-estimator/
├── fixtures/
│   └── synthetic_macro.json      # Pre-generated 120-quarter baseline series (seed=42)
├── src/
│   └── neutral_rate/
│       ├── __init__.py
│       ├── synthetic.py          # Quarterly macro DGP & JSON fixture I/O
│       ├── filters.py            # Exact HP filter & univariate local-level Kalman filter
│       ├── diagnostics.py        # Ground-truth errors, innovation ACF, Ljung-Box Q, JSON payloads
│       └── server.py             # Local HTTP/SVG diagnostic workbench & REST API
└── tests/
    ├── test_synthetic.py
    ├── test_filters.py
    └── test_server.py
```

## Implemented Baseline

1. **Synthetic Macroeconomic DGP (`synthetic.py`)**
   - Generates quarterly records (`quarter`, `log_gdp`, `core_inflation`, `nominal_rate`, `real_rate`) together with known latent states (`true_r_star`, `true_y_star`, `true_output_gap`).
   - Models potential output $y_t^*$ as a random walk with drift, the output gap $\tilde{y}_t$ as a stationary AR(2) process responding to the lagged real-rate gap, core inflation via a Phillips curve, and the natural rate $r_t^*$ with a smooth logistic regime shift and random-walk innovations.
   - Deterministic fixture serialization and loading (`fixtures/synthetic_macro.json`).

2. **Filtering Primitives (`filters.py`)**
   - **Hodrick-Prescott Filter (`hp_filter`)**: Solves the second-difference penalized least-squares system $(I + \lambda K^\top K)\tau = y$ exactly via NumPy linear algebra, returning `(trend, cycle)`.
   - **Univariate Local-Level Kalman Filter (`LocalLevelKalmanFilter`)**: Forward pass computing predicted states (`a_pred`), predicted variances (`p_pred`), filtered states (`a_filt`), filtered variances (`p_filt`), innovations (`v`), innovation variances (`f`), Kalman gains (`k`), and exact/concentrated Gaussian marginal log-likelihoods.

3. **Econometric Diagnostics (`diagnostics.py`)**
   - Ground-truth accuracy metrics (RMSE and MAE) for filtered $r^*$ and HP output-gap estimates.
   - Innovation diagnostics: mean, standard deviation, lag-1 autocorrelation, Ljung-Box $Q$ statistic with $\chi^2$ $p$-value, and the estimated real-rate gap ($r_t - \hat{r}_t^*$).

4. **Interactive SVG Diagnostic Workbench (`server.py`)**
   - Pure stdlib `http.server` serving a self-contained HTML/CSS/SVG page (no external CDNs) with three interactive SVG charts:
     1. Ex-post Real Policy Rate vs. True $r^*$ vs. Kalman Filtered $r^*$ (with $\pm 1.96\sigma$ confidence band)
     2. Output Gap (HP Cycle vs. True Latent Output Gap)
     3. One-Step-Ahead Kalman Innovations (with $\pm 1.96\sigma$ bands)
   - Controls for HP $\lambda$, state variance $q = \sigma_\eta^2$, observation variance $r = \sigma_\varepsilon^2$, and synthetic seed dynamically query `/api/estimate` and re-render the charts.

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
- `GET /api/series`: Baseline 120-quarter synthetic macro fixture (`fixtures/synthetic_macro.json`).
- `GET /api/estimate?lamb=1600&q=0.04&r=0.35&seed=42`: Runs HP filtering, local-level Kalman filtering, and diagnostics, returning JSON.

## Remaining C2 Roadmap (8+ Hours)

- **General Multivariate State-Space Engine**: Support vector observations $y_t = Z_t \alpha_t + d_t + \varepsilon_t$ and state transitions $\alpha_{t+1} = T_t \alpha_t + c_t + R_t \eta_t$ with time-invariant or time-varying system matrices.
- **Rauch-Tung-Striebel (RTS) Smoother**: Full backward pass computing two-sided smoothed state estimates $\hat{\alpha}_{t|T}$, smoothed state covariances $V_{t|T}$, and disturbance smoothing for diagnostic decomposition.
- **Exact Diffuse Initialization**: Implement Koopman (1997) / Durbin-Koopman exact diffuse Kalman filter and smoother ($P_\infty$, $P_*$, exact $F_\infty$ / $F_*$ switching) to handle integrated latent trends ($y_t^*$, $g_t$, $z_t$) without arbitrary large-variance approximations.
- **Maximum Likelihood Estimation (L-BFGS-B / EM)**: Parameter estimation over unconstrained variance/coefficient transforms with numerical/analytical score checks, plus Monte Carlo standard errors and Stock-Watson median unbiased estimation for small-variance trend-break parameters ($\lambda_g$, $\lambda_z$).
- **Laubach-Williams & Holston-Laubach-Williams (HLW) $r^*$ Decomposition**: Full multi-stage structural estimation decomposing $r_t^* = c \cdot g_t + z_t$ into trend output growth $g_t$ and other persistent factors $z_t$, jointly with latent potential GDP $y_t^*$ and the Phillips/IS curves.

## Done-When Benchmark

- Across 100 synthetic macroeconomic series covering varying trend-growth drifts, regime shifts, and signal-to-noise ratios, the multivariate state-space filter, exact diffuse initialization, RTS smoother, and MLE parameter estimates match `statsmodels.tsa.statespace.MLEModel` filtered/smoothed state paths and marginal log-likelihoods within `1e-6`.
