# TACTICA.SIM — Pan-European Quantitative Football Simulation, Spatial xT Engine & Coach Workbench

[![CI](https://github.com/indexkon/tactica-sim-prototype/actions/workflows/ci.yml/badge.svg)](https://github.com/indexkon/tactica-sim-prototype/actions/workflows/ci.yml)
[![Stage](https://img.shields.io/badge/TRL-4--5%20Pre--Commercial%20Prototype-10B981)](#)
[![Data](https://img.shields.io/badge/Europe%20Big--5-5%2C256%20Real%20Matches-059669)](#empirical-validation--4-step-ablation-study-5256-real-big-5-matches)
[![Compliance](https://img.shields.io/badge/Italy-D.L.%20179%2F2012%20%26%20L.%20193%2F2024-2563EB)](#regulatory--compliance-firewall)
[![ATECO](https://img.shields.io/badge/ATECO-62.01.00%20Software%20Production-F59E0B)](#)
[![Languages](https://img.shields.io/badge/UI-IT%20%7C%20EN%20%7C%20ZH-6366F1)](#)

**TACTICA.SIM S.r.l.** (planned headquarters: **Turin, Piedmont, Italy**) is a Sports Tech SaaS & Sports EdTech software platform combining a **Pan-European Time-Decayed Empirical Bayes Dixon-Coles statistical engine** (calibrated across **5,256 real Big-5 matches / 119 clubs**), a **12×8 Spatial Expected Threat (xT) absorbing Markov solver**, a **4,000× Monte Carlo tactical match-prep workbench** for grassroots football coaches, and an interactive **2D spatial pitch simulator & tactical academy**.

> **Live Interactive Prototype (Zero Registration Required):**  
> 👉 [https://indexkon.github.io/tactica-sim-prototype/](https://indexkon.github.io/tactica-sim-prototype/) *(Defaults to Italian `IT`; supports live `IT / EN / ZH` switching; loads Python-calibrated Big-5 parameters via `calibrated_europe_params.json` and 12×8 Markov xT surfaces via `xt_markov_grid.json`)*

---

## Repository Structure

All runtime engines, Clean-Room empirical datasets, diagnostic figures, and automated tests are organized for frictionless technical evaluation:

```text
tactica-sim-prototype/
├── .github/workflows/ci.yml               # GitHub Actions CI (19 automated pytest checks)
├── assets/
│   ├── icons/                             # Minimalist brand SVG, Apple Touch & maskable PWA icons
│   ├── styles.css                         # Precompiled minified Tailwind CSS (zero CDN, 100% offline PWA)
│   ├── europe_big5_backtest_diagnostics.png  # Big-5 Calibration Curve (ECE -71.7%) & Cross-League RPS
│   ├── serie_a_backtest_diagnostics.png      # Serie A Reliability Diagram & Cumulative RPS Gain
│   └── serie_a_posterior_and_xt.png          # 25-Club 95% Laplace CI Map & 12×8 Markov xT
├── tests/
│   └── test_engines.py                    # 19 invariant, live ablation, Laplace CI, xT coupling, FastAPI & PWA tests
├── index.html                             # v3.16 Offline PWA (Big-5 Bayes+CI, xT coupling, PDF Brief, FastAPI bridge)
├── manifest.webmanifest & sw.js           # Native Add-to-Home-Screen fullscreen standalone PWA & offline cache
├── calibrated_europe_params.json          # Python-fitted Big-5 parameters + 119-club 95% Laplace CIs + live ablation
├── calibrated_serie_a_params.json         # Serie A calibration subset (1,140 matches, 25 clubs)
├── xt_markov_grid.json                    # Converged 12×8 Spatial Markov xT surfaces + Dixon-Coles tacticalCoupling
├── tactica_bayes_dc_engine.py             # Analytical-gradient Empirical Bayes Dixon-Coles ETL & --ablation engine
├── tactica_xt_engine.py                   # 12×8 Spatial xT Markov solver, tacticalCoupling & --fit-events calibration
├── generate_diagnostics.py                # Reproducible Big-5 charts & Laplace 95% CI generator
├── api_server.py                          # Production FastAPI microservice (lifespan, typed OpenAPI, xT coupling, CI)
├── Dockerfile & docker-compose.yml        # Non-root containerized FastAPI microservice + Nginx PWA stack
├── europe_big5_cleanroom_2023_2026.csv    # 5,256 anonymized real Big-5 scores (2023–26, zero odds)
├── serie_a_cleanroom_2023_2026.csv        # 1,140 anonymized real Serie A scores (2023–26, zero odds)
├── DATA_PROVENANCE.md                     # SHA-256 checksums, Clean-Room audit, xT modes & GDPR Art. 8 governance
├── requirements.txt                       # Python runtime dependencies
├── LICENSE                                # Prototype repository license
└── README.md                              # Technical overview & reproduction guide
```

---

## Core Architecture & Live Data Pipeline

```text
europe_big5_cleanroom_2023_2026.csv (5,256 real Big-5 scorelines, 2023–26, 119 clubs, zero odds)
        │
        ▼
tactica_bayes_dc_engine.py (Analytical-Gradient Empirical Bayes Dixon-Coles MLE + Observed Fisher CI + Live Ablation)
        ├──► calibrated_europe_params.json ───────────────────────────┐
        │                                                             ▼
tactica_xt_engine.py (12×8 Bellman xT + tacticalCoupling) ─► xt_markov_grid.json ─► index.html (Offline PWA + Optional FastAPI Bridge)
        │                                                             ▲
        ├──► generate_diagnostics.py ──► assets/*.png (Big-5 ECE, Ablation, 95% CI, xT)
        └──► api_server.py (/health, /leagues, /predict, /xt-grid) ◄── Dockerfile / tests/test_engines.py (CI)
```

---

## Empirical Validation & 4-Step Ablation Study (5,256 Real Big-5 Matches)

### 1. Cross-League Walk-Forward Out-of-Sample Backtest (3,504 OOS Matches, 2024–2026)

Trained on the 2023–24 season (warm-up) and refitted every 14 days across 2024–25 and 2025–26 with zero look-ahead bias using `europe_big5_cleanroom_2023_2026.csv` (strictly stripped of any bookmaker odds and mapped to Clean-Room 3-letter geographic codes; SHA-256 checksums and methodology in [`DATA_PROVENANCE.md`](DATA_PROVENANCE.md)). The Time-Decayed Empirical Bayes Dixon-Coles engine outperforms the static independent Poisson baseline in **5 out of 5 major European leagues**:

| League (Clean-Room ID) | Total / OOS Matches | Clubs | Baseline RPS | Bayes DC RPS | RPS Change | Log-Loss Change | Fitted γ (Home Adv) | Fitted ρ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Serie A (`calcio`)** | 1,140 / 760 | 25 | `0.20172` | **`0.19729`** | **-2.20%** | -1.96% | `+0.1091` | `-0.0321` |
| **Premier League (`albion`)** | 1,140 / 760 | 25 | `0.20839` | **`0.20465`** | **-1.79%** | -1.65% | `+0.1690` | `-0.1008` |
| **La Liga (`iberia`)** | 1,140 / 760 | 26 | `0.20541` | **`0.19976`** | **-2.75%** | -1.99% | `+0.2941` | `+0.0125` |
| **Bundesliga (`rheinland`)** | 918 / 612 | 21 | `0.21197` | **`0.20498`** | **-3.30%** | -2.45% | `+0.1708` | `-0.0687` |
| **Ligue 1 (`gallia`)** | 918 / 612 | 22 | `0.21360` | **`0.20906`** | **-2.13%** | -1.50% | `+0.1902` | `-0.0507` |
| **Pooled Europe Big-5** | **5,256 / 3,504** | **119** | **`0.20783`** | **`0.20282`** | **-2.41%** | **-1.90%** | — | — |

### 2. Live Reproducible 4-Step Architectural Ablation Study (n = 3,504 OOS Matches / 10,512 Predictions)

Reproducible live via `python tactica_bayes_dc_engine.py --ablation`. Every mathematical layer delivers a **strictly monotonic reduction** across all four proper scoring and calibration metrics, cutting Expected Calibration Error (ECE) by **-71.7%** down to `0.00813`:

| Ablation Stage (Pooled Europe Big-5, n = 3,504 OOS) | RPS | Log-Loss | Brier Score | Expected Calibration Error (ECE) |
| :--- | :---: | :---: | :---: | :---: |
| **1. Static Independent Poisson (Baseline)** | `0.20783` | `1.01286` | `0.60425` | `0.02868` |
| **2. + Dixon-Coles MLE (ρ)** | `0.20409` (-1.80%) | `0.99776` (-1.49%) | `0.59508` (-1.52%) | `0.01338` (-53.3%) |
| **3. + Exponential Time Decay (ξ = 0.0020)** | `0.20347` (-2.10%) | `0.99664` (-1.60%) | `0.59413` (-1.67%) | `0.01199` (-58.2%) |
| **4. + Empirical Bayes L2 Shrinkage (Full Model)** | **`0.20282` (-2.41%)** | **`0.99357` (-1.90%)** | **`0.59259` (-1.93%)** | **`0.00813` (-71.7%)** |

![Pan-European Big-5 Calibration Curve & Cross-League RPS Generalization](assets/europe_big5_backtest_diagnostics.png)

### 3. Posterior Uncertainty (95% Laplace Credible Intervals) & Coupled 12×8 Spatial Markov xT

Observed Fisher Information (numerical Hessian of the negative log-posterior) quantifies club strength uncertainty across all **119 Big-5 clubs** (exported in `calibrated_europe_params.json` and visualized directly inside the frontend inspector and FastAPI `/predict` responses): 3-season regulars (`n = 114`) exhibit strictly tighter 95% credible intervals than 1-season promoted/relegated clubs (`n = 38`), confirming proper Bayesian shrinkage. In parallel, `tactica_xt_engine.py` solves the 96-state absorbing Markov chain via Bellman value iteration (`28 iterations`, spectral radius `ρ(M) = 0.53243 < 1`, max deviation vs. exact linear solver `(I - M)⁻¹(s·g)` = `6.39e-9`), supports empirical academy event-stream Bayesian updating (`--fit-events <csv>`), and analytically derives `tacticalCoupling` multipliers that modulate Dixon-Coles scoring intensities:

| 12×8 Spatial Markov xT Metric | Baseline (`balanced`) | Wing Overload (`wingOverload`) | High Press (`highPress`) | Catenaccio (`catenaccio`) |
| :--- | :---: | :---: | :---: | :---: |
| **Zone 14 Mean xT** | `0.03760` | `0.03622` | **`0.04557`** | `0.04299` |
| **Flank Delivery xT** | `0.04135` | **`0.04788`** | `0.04806` | `0.04462` |
| **Six-Yard Box Peak xT** | `0.39189` | `0.39111` | `0.41324` | **`0.41561`** |
| **Coupled DC λ Attack Mult** | `×1.000` | `×1.211` | `×1.288` | `×0.878` |

![Serie A Empirical Bayes 95% Credible Intervals & 12x8 Spatial Markov xT](assets/serie_a_posterior_and_xt.png)

---

## Core Implemented Features

* **Offline-Ready Fullscreen Mobile PWA (`index.html` — v3.16):** Precompiled minified production Tailwind CSS (`assets/styles.css`, zero external CSS CDN warning), Service Worker (`sw.js`), Web App Manifest (`manifest.webmanifest`), and bespoke multi-platform icons for native iOS/Android "Add to Home Screen" full-screen launch. Automatically loads `calibrated_europe_params.json` (119 clubs with 95% Laplace CI uncertainty bands) and `xt_markov_grid.json` (with coupled Spatial xT ↔ Dixon-Coles tactical multipliers), supports live FastAPI bridging (`?api=http://127.0.0.1:8000` or Profile settings), deterministic seeded **4,000× Monte Carlo (`1,000×/tactic`, ±95% CI)**, and one-click **Printable Visual PDF Tactical Briefs** (embedded 12×8 xT heatmap SVG + crests + Monte Carlo table).
* **Quantitative Backend & Spatial Engines (`tactica_bayes_dc_engine.py`, `tactica_xt_engine.py`, `generate_diagnostics.py`):** Exact vectorized analytical-gradient L-BFGS-B MLE, reproducible `--ablation` walk-forward pipeline, 119-club Observed Fisher Information Laplace 95% CIs, 96-state Bellman xT solver with `--fit-events` Empirical Bayes event-stream calibration, and publication-grade diagnostic plots.
* **Containerized FastAPI Microservice (`api_server.py`, `Dockerfile`, `docker-compose.yml`):** Lifespan-managed pre-calibrated startup with typed Pydantic OpenAPI response schemas, `X-Inference-Ms` latency telemetry, configurable CORS, coupled Spatial xT `tactic_h`/`tactic_a` predictions, and propagated 95% Laplace credible intervals.
* **Automated CI/CD Verification (`tests/test_engines.py` & `.github/workflows/ci.yml`):** **19 automated `pytest` checks** running on every push to `main` verifying Clean-Room CSV integrity, 11×11 probability conservation, 5-league parity, live ablation execution, 119-club Laplace CIs, Markov xT contraction/coupling/event-fitting, typed FastAPI endpoints, and offline PWA + XSS security invariants.

---

## Quick Start & Technical Verification

### 1. Run the Frontend Prototype (Native Fullscreen PWA)
Open the [GitHub Pages Live Demo](https://indexkon.github.io/tactica-sim-prototype/) directly (add to iOS/Android Home Screen for native full-screen launch), or open `index.html` locally. Append `?api=http://127.0.0.1:8000` to connect live to the FastAPI microservice.

### 2. Run Engines, Live Ablation, Diagnostics & Automated Test Suite
Requires Python 3.10+. Install dependencies:

```bash
pip install -r requirements.txt
pip install pytest httpx matplotlib
```

Run all 19 automated verification tests:

```bash
python -m pytest -v
```

Re-run the live 4-step ablation study, Pan-European Big-5 calibration, 12×8 Markov xT solver, and diagnostic charts:

```bash
python tactica_bayes_dc_engine.py --ablation
python tactica_bayes_dc_engine.py
python tactica_xt_engine.py
python generate_diagnostics.py
```

### 3. Launch the FastAPI Microservice (Local or Docker Compose)

```bash
uvicorn api_server:app --reload --port 8000
# Or launch containerized FastAPI + Nginx PWA stack:
docker compose up --build
```

Open interactive typed Swagger UI at **`http://127.0.0.1:8000/docs`** or test coupled Spatial xT `/predict` and `/xt-grid`:

```bash
curl "http://127.0.0.1:8000/health"

curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"home_team":"AMB","away_team":"MIL","tactic_h":"highPress","tactic_a":"catenaccio"}'

curl "http://127.0.0.1:8000/xt-grid?tactic=wingOverload"
```

---

## Regulatory & Compliance Firewall

Designed to meet **Italia Startup Visa (MIMIT)** standards (*D.L. 179/2012* Art. 25, *Legge 193/2024* Art. 28, ATECO `62.01.00`):
* **Zero Gambling / ADM Exemption:** Pure coaching & educational interface using star-rated tactical drills (`★☆☆ / ★★☆ / ★★★`) with zero odds or betting multipliers. Virtual coins and XP operate strictly in a closed loop with zero cash-out, zero P2P trading, and zero wagering.
* **100% Clean-Room IP & Transparent Provenance:** All 60 clubs, 119 statistical geographic codes (e.g., `TOR` - *Torino Zebre*), and geometric SVG crests are original creations; full dataset checksums, xT prior disclosures, and GDPR Art. 8 minor-protection rules are documented in [`DATA_PROVENANCE.md`](DATA_PROVENANCE.md).
* **IP Scope Notice:** This public repository serves as a pre-commercial TRL 4–5 demonstration prototype for technical evaluation. Post-incorporation production backend modules (FastAPI/PostgreSQL cluster, automated Bayesian ETL, adaptive AI coaching diagnostics, and B2B academy portal) will be developed as proprietary software and registered with **SIAE** (*Registro Pubblico Speciale per i Programmi per Elaboratore*, Codice 068).
