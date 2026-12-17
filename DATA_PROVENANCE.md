# TACTICA.SIM — Data Provenance, Clean-Room Integrity & GDPR Governance

This document provides verifiable provenance, cryptographic checksums, modeling disclosures, and EU data-protection guarantees for all datasets and statistical artifacts in the **TACTICA.SIM S.r.l.** TRL 4–5 pre-commercial prototype.

---

## 1. Historical Match Scoreline Datasets (100% Clean-Room)

All empirical backtests and Empirical Bayes Dixon-Coles calibrations rely exclusively on **public historical final match scorelines** (dates and full-time integer goal counts) across Europe's Big-5 domestic leagues.

| File | Scope | Seasons | Date Range | Matches | Clubs | SHA-256 Checksum |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `europe_big5_cleanroom_2023_2026.csv` | Serie A (`calcio`), Premier League (`albion`), La Liga (`iberia`), Bundesliga (`rheinland`), Ligue 1 (`gallia`) | 2023–24, 2024–25, 2025–26 | `2023-08-11` → `2026-05-24` | **5,256** | **119** | `aa9d5367a1e2789257cef1a216719722bd7c660e6c3f53586446a5c49ed412bf` |
| `serie_a_cleanroom_2023_2026.csv` | Italian Serie A subset (`calcio`) | 2023–24, 2024–25, 2025–26 | `2023-08-19` → `2026-05-24` | **1,140** | **25** | `78781cac34334eb9efa579926b96a76ebd907bc5f3ded154b6dfc21ec145ed0b` |

### Clean-Room Sanitization Guarantees
1. **Zero Commercial Feed Dependency:** Stripped of all proprietary commercial provider IDs, optical tracking coordinates, player biometric records, and bookmaker odds columns (`B365*`, `PS*`, `Avg*`, etc.).
2. **Zero Trademark / League IP Infringement:** Official club trademarks, badges, and copyrighted team names are replaced by original 3-letter geographic Clean-Room identifiers (e.g., `AMB`, `MIL`, `TOR`, `TRG`) and procedurally generated geometric SVG crests.
3. **Strict Anti-Leakage Walk-Forward Validation:** Out-of-sample evaluation (`n = 3,504` matches across 2024–25 and 2025–26) uses a strict causal split (`train_slice = df[df["Date"] < dt]`) with 14-day rolling refits and zero future data leakage.
4. **Reproducible Verification:** Evaluators can independently recompute all metrics, 4-step ablation stages, Laplace 95% credible intervals, and figures directly from the checked-in CSVs:
   ```bash
   sha256sum europe_big5_cleanroom_2023_2026.csv serie_a_cleanroom_2023_2026.csv
   python tactica_bayes_dc_engine.py --ablation
   python tactica_bayes_dc_engine.py
   python tactica_xt_engine.py
   python generate_diagnostics.py
   ```

---

## 2. Spatial Expected Threat (xT) Calibration Transparency

To maintain 100% Clean-Room IP independence without commercial event-stream licensing (e.g., Opta/StatsBomb commercial feeds), [`tactica_xt_engine.py`](tactica_xt_engine.py) clearly separates two calibration modes (explicitly stamped in `xt_markov_grid.json` under `calibrationMode`):

1. **`cleanroom_parametric_prior` (Default Pre-Commercial Mode):** Constructs the 96-state (`12×8`) shot probability $s(z)$, geometric conversion probability $g(z)$ (subtended goal angle + metric distance), and sub-stochastic transition kernel $P_{\text{succ}}(z \to z')$ analytically from pitch geometry (`105m × 68m`), then solves the exact Bellman fixed point $xT^* = (I - M)^{-1}(s \cdot g)$.
2. **`empirical_event_stream` (Academy / Open-Data Mode via `--fit-events`):** Accepts any open-license or club-owned event CSV (`x_start, y_start, x_end, y_end, action_type, outcome, is_goal`) and performs conjugate Empirical Bayes Beta/Dirichlet posterior updating against the geometric prior, guaranteeing smooth contraction ($\rho(M) < 1$) even for small grassroots academy sample sizes.
3. **Cross-Engine Coupling (`tacticalCoupling`):** The converged 96-state Markov surfaces analytically derive bounded scoring-intensity (`attackLambdaMult`) and defensive-exposure (`defenseExposureMult`) multipliers that couple directly into the Dixon-Coles goal intensities ($\lambda_H, \lambda_A$) across both `api_server.py` and `index.html`.

---

## 3. Privacy, GDPR & Youth Academy (ASD) Minor Protection

- **Zero PII Collection in Prototype:** The web/PWA prototype stores user preferences and custom club drafts strictly on-device via `localStorage` (`tactica_sim_state_v315_mimit`), with zero third-party analytics trackers, zero advertising SDKs, and zero cookies.
- **EU GDPR Art. 8 Minor Protection (B2B ASD Isolation Mode):** Enabling **ASD / Settore Giovanile** mode enforces 100% physical UI isolation from all sponsor clip triggers and external promotional surfaces, restricting interaction to closed-loop educational credits (`✦`) and quantitative coaching tools.
- **Regulatory Firewall (ADM Exemption):** The platform contains zero wagering mechanics, zero monetary odds, zero cash-out paths, and zero peer-to-peer asset trading.
