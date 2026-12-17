"""
TACTICA.SIM S.r.l. — Pan-European Automated Verification & Mathematical Invariant Test Suite
============================================================================================
Run locally or in GitHub Actions CI:
    python -m pytest -v
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from tactica_bayes_dc_engine import (
    LEAGUE_META,
    TimeDecayedBayesDixonColes,
    brier_score,
    build_dixon_coles_prediction,
    load_default_dataset,
    load_europe_big5_dataset,
    multiclass_log_loss,
    outcome_to_one_hot,
    ranked_probability_score,
)
from tactica_xt_engine import build_full_xt_artifact, solve_expected_threat
from generate_diagnostics import compute_laplace_posterior_se

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_europe_big5_cleanroom_csv_integrity():
    csv_path = REPO_ROOT / "europe_big5_cleanroom_2023_2026.csv"
    assert csv_path.exists(), "Europe Big-5 Clean-Room CSV must exist in repository root"
    df = pd.read_csv(csv_path)
    assert list(df.columns) == ["Date", "League", "Season", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    assert len(df) == 5256
    assert df.isna().sum().sum() == 0
    assert set(df["League"].unique()) == set(LEAGUE_META.keys())
    unique_clubs = set(df["HomeTeam"]).union(set(df["AwayTeam"]))
    assert len(unique_clubs) == 119
    assert all(len(c) == 3 and c.isupper() for c in unique_clubs)
    assert (df["FTHG"] >= 0).all() and (df["FTAG"] >= 0).all()


def test_serie_a_cleanroom_csv_integrity():
    csv_path = REPO_ROOT / "serie_a_cleanroom_2023_2026.csv"
    assert csv_path.exists(), "Real Serie A Clean-Room CSV must exist in repository root"
    df = pd.read_csv(csv_path)
    assert list(df.columns) == ["Date", "Season", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    assert len(df) == 1140
    assert df.isna().sum().sum() == 0
    assert len(set(df["HomeTeam"]).union(set(df["AwayTeam"]))) == 25


def test_dixon_coles_matrix_invariants():
    pred = build_dixon_coles_prediction("AMB", "MIL", lambda_h=2.0035, lambda_a=1.0549, rho=-0.0321)
    assert pred.matrix.shape == (11, 11)
    assert np.all(pred.matrix >= 0.0)
    assert math.isclose(float(np.sum(pred.matrix)), 1.0, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(pred.prob_home + pred.prob_draw + pred.prob_away, 1.0, rel_tol=1e-9, abs_tol=1e-9)
    assert 0.0 <= pred.shannon_entropy <= 1.0
    assert pred.modal_prob > 0.0


def test_dixon_coles_low_score_correlation():
    p_indep = build_dixon_coles_prediction("TOR", "AMB", lambda_h=1.20, lambda_a=1.50, rho=0.0)
    p_corr = build_dixon_coles_prediction("TOR", "AMB", lambda_h=1.20, lambda_a=1.50, rho=-0.08)
    assert p_corr.matrix[0, 0] > p_indep.matrix[0, 0]
    assert p_corr.matrix[1, 1] > p_indep.matrix[1, 1]


def test_pan_european_big5_fit_and_json_parity():
    df_big5, _ = load_europe_big5_dataset()
    eu_json = json.loads((REPO_ROOT / "calibrated_europe_params.json").read_text(encoding="utf-8"))

    assert eu_json["totalMatches"] == 5256
    assert eu_json["totalLeagues"] == 5
    assert eu_json["uniqueClubs"] == 119
    assert eu_json["pooledBacktest"]["evaluatedMatches"] == 3504
    assert eu_json["pooledBacktest"]["rpsImprovementPct"] > 2.0
    assert eu_json["pooledBacktest"]["eceImprovementPct"] > 60.0

    for lg_id in LEAGUE_META:
        sub = df_big5[df_big5["League"] == lg_id]
        m = TimeDecayedBayesDixonColes(xi=0.0020, prior_var=0.25).fit(sub)
        lg_json = eu_json["leagues"][lg_id]
        assert lg_json["totalMatches"] == len(sub)
        assert lg_json["uniqueClubs"] == len(m.teams)
        assert math.isclose(m.mu, lg_json["global"]["mu"], abs_tol=1e-3)
        assert math.isclose(m.home_adv, lg_json["global"]["homeAdvantage"], abs_tol=1e-3)
        assert math.isclose(m.rho, lg_json["global"]["rho"], abs_tol=1e-3)
        # Positive out-of-sample RPS & Log-Loss reduction in every league
        assert lg_json["backtest"]["rpsImprovementPct"] > 0.0
        assert lg_json["backtest"]["logLossImprovementPct"] > 0.0


def test_ablation_study_monotonic_improvement():
    eu_json = json.loads((REPO_ROOT / "calibrated_europe_params.json").read_text(encoding="utf-8"))
    ab = eu_json["ablationStudy"]
    assert len(ab) == 4
    # Strictly decreasing RPS, LogLoss, Brier, and ECE across all 4 ablation stages
    for metric in ("RPS", "LogLoss", "Brier", "ECE"):
        vals = [row[metric] for row in ab]
        assert vals[0] > vals[1] > vals[2] > vals[3], f"Ablation not strictly monotonic for {metric}: {vals}"


def test_serie_a_backward_compatible_json_parity():
    df, _ = load_default_dataset()
    model = TimeDecayedBayesDixonColes(xi=0.0020, prior_var=0.25).fit(df)
    cal = json.loads((REPO_ROOT / "calibrated_serie_a_params.json").read_text(encoding="utf-8"))
    assert cal["totalMatches"] == 1140 and cal["uniqueClubs"] == 25
    pred = model.predict("AMB", "MIL")
    assert math.isclose(pred.lambda_h, 2.0035, abs_tol=1e-2)
    assert math.isclose(pred.lambda_a, 1.0549, abs_tol=1e-2)


def test_empirical_bayes_shrinkage_monotonicity():
    df, _ = load_default_dataset()
    m_loose = TimeDecayedBayesDixonColes(xi=0.0020, prior_var=1.00).fit(df)
    m_tight = TimeDecayedBayesDixonColes(xi=0.0020, prior_var=0.10).fit(df)
    norm_loose = float(np.sum(m_loose.attack ** 2) + np.sum(m_loose.defense ** 2))
    norm_tight = float(np.sum(m_tight.attack ** 2) + np.sum(m_tight.defense ** 2))
    assert norm_tight < norm_loose


def test_proper_scoring_rules_bounds():
    actual_home = outcome_to_one_hot(2, 0)
    perfect = np.array([1.0, 0.0, 0.0])
    good = np.array([0.7, 0.2, 0.1])
    bad = np.array([0.1, 0.2, 0.7])
    assert ranked_probability_score(perfect, actual_home) == 0.0
    assert brier_score(perfect, actual_home) == 0.0
    assert ranked_probability_score(good, actual_home) < ranked_probability_score(bad, actual_home)
    assert multiclass_log_loss(good, actual_home) < multiclass_log_loss(bad, actual_home)
    assert brier_score(good, actual_home) < brier_score(bad, actual_home)


def test_xt_markov_contraction_and_json_parity():
    sol = solve_expected_threat("balanced")
    assert sol["dimensions"] == {"nx": 12, "ny": 8, "states": 96}
    assert 0.0 < sol["convergence"]["spectralRadius"] < 1.0
    assert sol["convergence"]["analyticalMaxDiff"] < 1e-7
    artifact_disk = json.loads((REPO_ROOT / "xt_markov_grid.json").read_text(encoding="utf-8"))
    artifact_live = build_full_xt_artifact()
    assert np.allclose(np.array(artifact_disk["grid"]), np.array(artifact_live["grid"]), atol=1e-5)


def test_xt_spatial_symmetry_and_zone_ordering():
    sol = solve_expected_threat("balanced")
    grid = np.array(sol["grid"])
    assert grid.shape == (8, 12)
    assert np.all((grid > 0.0) & (grid < 1.0))
    assert np.allclose(grid, grid[::-1, :], atol=1e-5)
    s = sol["summary"]
    assert s["centralBoxPeakXT"] > s["zone14XT"] > s["ownBuildUpXT"]


def test_xt_wing_overload_increases_flank_threat():
    art = build_full_xt_artifact()
    assert art["regimeSummaries"]["wingOverload"]["flankDeliveryXT"] > art["regimeSummaries"]["balanced"]["flankDeliveryXT"]


def test_laplace_posterior_credible_intervals():
    df, _ = load_default_dataset()
    model = TimeDecayedBayesDixonColes(xi=0.0020, prior_var=0.25).fit(df)
    team_ci = compute_laplace_posterior_se(df, model)
    assert len(team_ci) == 25
    assert team_ci["AMB"]["alpha_ci95"] < team_ci["PIS"]["alpha_ci95"]
    assert team_ci["TOR"]["alpha_ci95"] < team_ci["VEN"]["alpha_ci95"]


def test_frontend_html_pan_european_bridge_integrity():
    html = (REPO_ROOT / "index.html").read_text(encoding="utf-8")
    for required_token in [
        "calibrated_europe_params.json",
        "FALLBACK_BAYES_EUROPE",
        "loadCalibratedEuropeParams",
        "BAYES_LEAGUE_SHORT",
        "xt_markov_grid.json",
        "FALLBACK_XT_MARKOV",
        "loadXtMarkovGrid",
        "toggleXtHeatmap",
    ]:
        assert required_token in html, f"Missing live bridge token in index.html: {required_token}"
    assert html.find("classic-spotlight-milano-derby") < html.find("classic-on-this-day-tor-mad")


def test_fastapi_pan_european_endpoints():
    if importlib.util.find_spec("fastapi") is None or importlib.util.find_spec("httpx") is None:
        return  # Installed unconditionally in GitHub Actions CI
    from fastapi.testclient import TestClient
    from api_server import app

    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    body_h = r_health.json()
    assert body_h["status"] == "ok"
    assert body_h["leagues_calibrated"] == 5
    assert body_h["matches_calibrated"] == 5256
    assert body_h["teams_calibrated"] == 119
    assert body_h["xt_states"] == 96

    r_lgs = client.get("/leagues")
    assert r_lgs.status_code == 200
    assert set(r_lgs.json().keys()) == set(LEAGUE_META.keys())

    # Auto-detect Serie A (AMB vs MIL) & Premier League (MRY vs MCB)
    r_sa = client.post("/predict", json={"home_team": "AMB", "away_team": "MIL"})
    assert r_sa.status_code == 200 and r_sa.json()["league"] == "calcio"

    r_pl = client.post("/predict", json={"home_team": "MRY", "away_team": "MCB"})
    assert r_pl.status_code == 200 and r_pl.json()["league"] == "albion"
    assert math.isclose(sum(r_pl.json()["probabilities"].values()), 100.0, abs_tol=0.1)

    r_bad = client.post("/predict", json={"home_team": "TOR", "away_team": "TOR"})
    assert r_bad.status_code == 400

    # Coupled Spatial xT -> Dixon-Coles prediction + Laplace 95% CI propagation
    r_cpl = client.post(
        "/predict",
        json={"home_team": "AMB", "away_team": "MIL", "tactic_h": "highPress", "tactic_a": "catenaccio"},
    )
    assert r_cpl.status_code == 200
    body_cpl = r_cpl.json()
    assert body_cpl["tacticCoupling"]["source"] == "spatial_markov_xt"
    assert body_cpl["tacticCoupling"]["homeTactic"] == "highPress"
    lo_h, hi_h = body_cpl["uncertainty"]["lambda_h_ci95"]
    assert 0.0 < lo_h < body_cpl["xG_H"] < hi_h
    assert "x-inference-ms" in r_cpl.headers

    r_xt = client.get("/xt-grid", params={"tactic": "wingOverload"})
    assert r_xt.status_code == 200
    body_xt = r_xt.json()
    assert len(body_xt["grid"]) == 8 and len(body_xt["grid"][0]) == 12
    assert body_xt["calibrationMode"] == "cleanroom_parametric_prior"
    assert body_xt["coupling"]["attackLambdaMult"] > 1.0


def test_big5_json_includes_laplace_ci_for_all_119_clubs():
    eu_json = json.loads((REPO_ROOT / "calibrated_europe_params.json").read_text(encoding="utf-8"))
    club_count = 0
    for lg_id in LEAGUE_META:
        teams = eu_json["leagues"][lg_id]["teams"]
        for code, entry in teams.items():
            club_count += 1
            assert "alphaCI95" in entry and 0.05 < entry["alphaCI95"] < 1.2, f"Invalid alphaCI95 for {lg_id}/{code}"
            assert "betaCI95" in entry and 0.05 < entry["betaCI95"] < 1.2, f"Invalid betaCI95 for {lg_id}/{code}"
    assert club_count == 119


def test_live_ablation_execution_on_serie_a():
    from tactica_bayes_dc_engine import run_ablation_study

    df, _ = load_default_dataset()
    df["League"] = "calcio"
    rows = run_ablation_study(df, xi=0.0020, prior_var=0.25, refit_step_days=28)
    assert len(rows) == 4
    assert [r["key"] for r in rows] == ["static_poisson", "dc_mle", "dc_time_decay", "bayes_dc_full"]
    assert rows[-1]["RPS"] < rows[0]["RPS"]
    assert rows[-1]["ECE"] < rows[0]["ECE"]


def test_xt_tactical_coupling_and_empirical_event_stream_fit():
    art = json.loads((REPO_ROOT / "xt_markov_grid.json").read_text(encoding="utf-8"))
    assert art["calibrationMode"] == "cleanroom_parametric_prior"
    cpl = art["tacticalCoupling"]
    assert math.isclose(cpl["balanced"]["attackLambdaMult"], 1.0, abs_tol=1e-6)
    assert cpl["highPress"]["attackLambdaMult"] > 1.15
    assert cpl["wingOverload"]["deltaFlankPct"] > 10.0
    assert cpl["catenaccio"]["defenseExposureMult"] < 0.80

    # Verify empirical event-stream Empirical Bayes updating converges smoothly
    sample_events = pd.DataFrame([
        {"x_start": 88.0, "y_start": 34.0, "x_end": 96.0, "y_end": 34.0, "action_type": "pass", "outcome": "complete", "is_goal": 0},
        {"x_start": 96.0, "y_start": 34.0, "x_end": 105.0, "y_end": 34.0, "action_type": "shot", "outcome": "complete", "is_goal": 1},
        {"x_start": 82.0, "y_start": 10.0, "x_end": 98.0, "y_end": 32.0, "action_type": "pass", "outcome": "complete", "is_goal": 0},
        {"x_start": 50.0, "y_start": 34.0, "x_end": 75.0, "y_end": 28.0, "action_type": "pass", "outcome": "incomplete", "is_goal": 0},
    ])
    sol_ev = solve_expected_threat("balanced", events_df=sample_events)
    assert sol_ev["calibrationMode"] == "empirical_event_stream"
    assert sol_ev["eventsFitted"] == 4
    assert 0.0 < sol_ev["convergence"]["spectralRadius"] < 1.0
    assert sol_ev["convergence"]["analyticalMaxDiff"] < 1e-7


def test_pwa_offline_assets_and_frontend_security_integrity():
    manifest_path = REPO_ROOT / "manifest.webmanifest"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["display"] == "standalone"
    assert manifest["start_url"] == "./"
    for icon in manifest["icons"]:
        assert (REPO_ROOT / icon["src"]).exists(), f"Missing PWA icon: {icon['src']}"

    for req_file in ["sw.js", "assets/styles.css", "Dockerfile", "docker-compose.yml", "DATA_PROVENANCE.md", "favicon.svg", "favicon.ico"]:
        assert (REPO_ROOT / req_file).exists(), f"Missing required deployment asset: {req_file}"

    html = (REPO_ROOT / "index.html").read_text(encoding="utf-8")
    assert "cdn.tailwindcss.com" not in html, "Production index.html must use compiled assets/styles.css, not dev Tailwind CDN"
    for tok in ["assets/styles.css", "manifest.webmanifest", "escapeHtml", "printVisualCoachBrief", "probeAndSyncFastApi", "getXtCoupling", "mulberry32"]:
        assert tok in html, f"Missing production/security frontend token: {tok}"

