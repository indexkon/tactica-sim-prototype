"""
TACTICA.SIM S.r.l. — 12x8 Spatial Expected Threat (xT) Markov Value Iteration Engine
====================================================================================
Module: tactica_xt_engine.py
Alignment: MIMIT Italia Startup Visa (D.L. 179/2012 Art. 25 & Legge 193/2024 Art. 28)
Framework: Discrete-Space Absorbing Markov Chain (Singh, 2018) — Clean-Room Implementation

Mathematical Formulation:
    The 105m x 68m pitch is discretized into a 12 x 8 grid (96 spatial states, attacking
    left-to-right). Each state z = (x, y) has:
      - Shot decision probability s(z)
      - Move (pass / carry) decision probability m(z) = 1 - s(z)
      - Geometric shot conversion probability g(z) (distance & visible goal angle)
      - Sub-stochastic transition kernel P_succ(z -> z') = T(z -> z') * r(z -> z'), where
        r(z -> z') < 1 is pass/carry completion probability (complement absorbed by turnover)

    Expected Threat satisfies the Bellman fixed-point equation:
        xT(z) = s(z) * g(z) + m(z) * sum_{z'} P_succ(z -> z') * xT(z')

    Because the transition operator M = diag(m) * P_succ has spectral radius rho(M) < 1,
    value iteration converges geometrically to the unique fixed point xT* = (I - M)^(-1) (s * g).

Calibration Modes & Cross-Engine Coupling:
    1. Clean-Room Parametric Prior (default, zero commercial event-feed dependency):
       Builds smooth geometric shot/pass primitives directly from pitch metric geometry.
    2. Empirical Event-Stream Calibration (--fit-events <csv>):
       Ingests open-license or academy tracking/event CSVs (x_start, y_start, x_end, y_end,
       action_type, outcome, is_goal) and performs Empirical Bayes Beta/Dirichlet posterior
       updating against the geometric prior so small-sample youth datasets remain smooth.
    3. Spatial xT -> Dixon-Coles Coupling (tacticalCoupling):
       Translates converged 96-state regime threat differentials relative to the balanced
       baseline into bounded scoring-intensity and defensive-exposure multipliers that feed
       directly into the Pan-European Empirical Bayes Dixon-Coles engine.

Usage:
    python tactica_xt_engine.py
    python tactica_xt_engine.py --export-json xt_markov_grid.json
    python tactica_xt_engine.py --fit-events academy_events.csv --export-json xt_markov_grid.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

NX = 12  # Lengthwise zones (0 = own goal line -> 11 = opponent goal line)
NY = 8   # Widthwise lanes (0 = top flank, 3-4 = central corridor, 7 = bottom flank)
N_STATES = NX * NY
PITCH_LEN = 105.0
PITCH_WID = 68.0
GOAL_HALF_WID = 3.66
DEFAULT_XT_JSON = "xt_markov_grid.json"


def cell_center_meters(x: int, y: int) -> Tuple[float, float]:
    """Returns metric (X, Y) coordinates of grid cell (x, y) on a 105m x 68m pitch."""
    cx = (x + 0.5) * (PITCH_LEN / NX)
    cy = (y + 0.5) * (PITCH_WID / NY)
    return cx, cy


def visible_goal_angle(cx: float, cy: float) -> float:
    """Computes the subtended visible angle (radians) to the 7.32m opponent goal mouth."""
    dx = max(0.5, PITCH_LEN - cx)
    dy_top = (PITCH_WID / 2.0 + GOAL_HALF_WID) - cy
    dy_bot = (PITCH_WID / 2.0 - GOAL_HALF_WID) - cy
    ang = abs(math.atan2(dy_top, dx) - math.atan2(dy_bot, dx))
    return float(ang)


def build_spatial_primitives(tactic_mode: str = "balanced") -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs clean-room geometric shot probability s(z), shot conversion g(z),
    move probability m(z), and sub-stochastic successful transition kernel P_succ(z -> z').
    """
    s = np.zeros(N_STATES, dtype=np.float64)
    g = np.zeros(N_STATES, dtype=np.float64)
    coords = np.zeros((N_STATES, 2), dtype=np.float64)

    for x in range(NX):
        for y in range(NY):
            idx = y * NX + x
            cx, cy = cell_center_meters(x, y)
            coords[idx] = (cx, cy)

            dx = PITCH_LEN - cx
            dy = abs(cy - PITCH_WID / 2.0)
            dist = math.hypot(dx, dy)
            angle = visible_goal_angle(cx, cy)
            in_box = (cx >= PITCH_LEN - 16.5) and (dy <= 20.16)
            in_six = (cx >= PITCH_LEN - 5.5) and (dy <= 9.16)

            # Geometric shot conversion probability g(z) calibrated to European open-play xG
            logit_g = -2.25 + 2.35 * angle - 0.105 * dist + (0.45 if in_box else 0.0) + (0.35 if in_six else 0.0)
            g[idx] = 1.0 / (1.0 + math.exp(-logit_g))

            # Shot attempt probability s(z): negligible outside 35m, rises smoothly inside box
            if dist > 38.0:
                s[idx] = 0.001
            else:
                logit_s = 1.65 - 0.195 * dist + 1.15 * angle + (0.55 if in_box else 0.0)
                s[idx] = float(np.clip(1.0 / (1.0 + math.exp(-logit_s)), 0.001, 0.72))

            # Tactical shooting appetite adjustment
            if tactic_mode == "highPress" and cx >= 70.0:
                s[idx] = min(0.76, s[idx] * 1.08)
            elif tactic_mode == "catenaccio" and cx >= 75.0:
                g[idx] = min(0.65, g[idx] * 1.06)  # Counter-attack shots face less set defenses

    m = 1.0 - s

    # Build move transition distribution T(i -> j) and pass/carry retention r(i -> j)
    P_succ = np.zeros((N_STATES, N_STATES), dtype=np.float64)

    for i in range(N_STATES):
        xi, yi = i % NX, i // NX
        cxi, cyi = coords[i]
        raw_weights = np.zeros(N_STATES, dtype=np.float64)
        retention = np.zeros(N_STATES, dtype=np.float64)

        for j in range(N_STATES):
            if i == j:
                continue
            xj, yj = j % NX, j // NX
            cxj, cyj = coords[j]

            step_x = cxj - cxi
            step_y = cyj - cyi
            move_dist = math.hypot(step_x, step_y)

            # Restrict single-action transition radius to realistic pass/carry range (<= 46m)
            if move_dist > 46.0:
                continue

            # Base spatial mobility kernel (favors short/medium progressive & lateral passes)
            forward_bias = math.exp(0.030 * step_x) if step_x >= 0 else math.exp(0.048 * step_x)
            dist_decay = math.exp(-0.072 * move_dist)

            # Zone 14 & Half-space progression / flank cut-back affinity
            cutback_boost = 1.0
            if xi >= 9 and (yi <= 1 or yi >= 6) and xj >= 10 and (2 <= yj <= 5):
                cutback_boost = 2.4 if tactic_mode != "wingOverload" else 3.2
            elif tactic_mode == "wingOverload" and (yj <= 1 or yj >= 6) and xj >= 7:
                cutback_boost = 1.55
            elif tactic_mode == "catenaccio" and step_x >= 18.0 and (2 <= yj <= 5):
                cutback_boost = 1.45
            elif tactic_mode == "highPress" and xj >= 8 and (2 <= yj <= 5):
                cutback_boost = 1.25

            raw_weights[j] = dist_decay * forward_bias * cutback_boost

            # Pass / carry completion probability r(i -> j) decreases with distance & box density
            in_target_box = (cxj >= PITCH_LEN - 16.5) and (abs(cyj - PITCH_WID / 2.0) <= 20.16)
            base_ret = 0.87 - 0.0085 * move_dist - (0.0022 * max(0.0, cxj - 55.0))
            if in_target_box:
                base_ret -= 0.16
            if tactic_mode == "wingOverload" and xi >= 9 and (yi <= 1 or yi >= 6) and in_target_box:
                base_ret += 0.08
            elif tactic_mode == "highPress" and cxi >= 65.0:
                base_ret += 0.03
            elif tactic_mode == "catenaccio" and step_x >= 15.0:
                base_ret += 0.04

            retention[j] = float(np.clip(base_ret, 0.22, 0.90))

        w_sum = float(np.sum(raw_weights))
        if w_sum > 0:
            T_row = raw_weights / w_sum
            P_succ[i] = T_row * retention

    return s, g, m, P_succ


def _meters_to_cell_index(x_m: float, y_m: float) -> int:
    """Maps normalized [0, 1] or metric [0..105, 0..68] pitch coordinates to 0..95 cell index."""
    if 0.0 <= x_m <= 1.0 and 0.0 <= y_m <= 1.0:
        cx = int(np.clip(math.floor(x_m * NX), 0, NX - 1))
        cy = int(np.clip(math.floor(y_m * NY), 0, NY - 1))
    else:
        cx = int(np.clip(math.floor((x_m / PITCH_LEN) * NX), 0, NX - 1))
        cy = int(np.clip(math.floor((y_m / PITCH_WID) * NY), 0, NY - 1))
    return cy * NX + cx


def fit_spatial_primitives_from_events(
    events_df: pd.DataFrame,
    tactic_mode: str = "balanced",
    prior_strength: float = 20.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Empirical Bayes update of the 12x8 spatial primitives from open-license or youth-academy
    event logs (columns: x_start, y_start, x_end, y_end, action_type, outcome, is_goal).
    Uses Beta/Dirichlet conjugate shrinkage toward the Clean-Room geometric prior so sparse
    zones never collapse to zero or violate Bellman contraction.
    """
    req_cols = {"x_start", "y_start", "action_type"}
    missing = req_cols - set(events_df.columns)
    if missing:
        raise ValueError(f"Events DataFrame missing required columns: {sorted(missing)}")

    s0, g0, _, P0 = build_spatial_primitives(tactic_mode=tactic_mode)
    total_act = np.zeros(N_STATES, dtype=np.float64)
    shot_cnt = np.zeros(N_STATES, dtype=np.float64)
    goal_cnt = np.zeros(N_STATES, dtype=np.float64)
    move_cnt = np.zeros(N_STATES, dtype=np.float64)
    succ_trans = np.zeros((N_STATES, N_STATES), dtype=np.float64)

    for _, row in events_df.iterrows():
        i = _meters_to_cell_index(float(row["x_start"]), float(row["y_start"]))
        act = str(row["action_type"]).strip().lower()
        total_act[i] += 1.0
        if act == "shot":
            shot_cnt[i] += 1.0
            if int(row.get("is_goal", 0)) == 1:
                goal_cnt[i] += 1.0
        else:
            move_cnt[i] += 1.0
            outcome = str(row.get("outcome", "complete")).strip().lower()
            if outcome in ("1", "true", "complete", "success", "completed"):
                xe = float(row.get("x_end", row["x_start"]))
                ye = float(row.get("y_end", row["y_start"]))
                j = _meters_to_cell_index(xe, ye)
                if j != i:
                    succ_trans[i, j] += 1.0

    # Conjugate Beta posterior for s(z) and g(z), Dirichlet-smoothed sub-stochastic P_succ
    s = (shot_cnt + prior_strength * s0) / (total_act + prior_strength)
    s = np.clip(s, 0.001, 0.85)
    g = (goal_cnt + prior_strength * g0) / (shot_cnt + prior_strength)
    g = np.clip(g, 0.001, 0.80)
    m = 1.0 - s

    P_succ = np.zeros((N_STATES, N_STATES), dtype=np.float64)
    for i in range(N_STATES):
        P_succ[i] = (succ_trans[i] + prior_strength * P0[i]) / (move_cnt[i] + prior_strength)
        row_sum = float(np.sum(P_succ[i]))
        if row_sum > 0.94:
            P_succ[i] *= 0.94 / row_sum

    return s, g, m, P_succ


def _solve_bellman_from_primitives(
    s: np.ndarray,
    g: np.ndarray,
    m: np.ndarray,
    P_succ: np.ndarray,
    tactic_mode: str = "balanced",
    calibration_mode: str = "cleanroom_parametric_prior",
    events_fitted: int = 0,
    tol: float = 1e-8,
    max_iter: int = 200,
) -> Dict:
    """Solves xT* = s*g + diag(m)*P_succ*xT* via Bellman iteration and exact linear check."""
    M = m[:, None] * P_succ
    immediate_payoff = s * g

    eigvals = np.linalg.eigvals(M)
    spectral_radius = float(np.max(np.abs(eigvals)))

    xt = np.zeros(N_STATES, dtype=np.float64)
    convergence_trace: List[Dict[str, float]] = []

    for it in range(1, max_iter + 1):
        xt_next = immediate_payoff + M @ xt
        max_delta = float(np.max(np.abs(xt_next - xt)))
        if it <= 12 or it % 5 == 0 or max_delta < tol:
            convergence_trace.append({"iter": it, "maxDelta": round(max_delta, 9), "meanXT": round(float(np.mean(xt_next)), 6)})
        xt = xt_next
        if max_delta < tol:
            break

    xt_exact = np.linalg.solve(np.eye(N_STATES) - M, immediate_payoff)
    exact_max_err = float(np.max(np.abs(xt - xt_exact)))

    grid = xt.reshape((NY, NX))
    shot_prob_grid = s.reshape((NY, NX))
    shot_conv_grid = g.reshape((NY, NX))

    zone14_mean = float(np.mean(grid[3:5, 9]))
    half_space_mean = float(np.mean([grid[2, 9], grid[5, 9], grid[2, 10], grid[5, 10]]))
    flank_cross_mean = float(np.mean([grid[0, 10], grid[1, 10], grid[6, 10], grid[7, 10], grid[0, 11], grid[7, 11]]))
    central_box_peak = float(np.max(grid[3:5, 11]))
    own_buildup_mean = float(np.mean(grid[2:6, 0:2]))
    final_third_mean = float(np.mean(grid[:, 8:12]))

    return {
        "tacticMode": tactic_mode,
        "calibrationMode": calibration_mode,
        "eventsFitted": int(events_fitted),
        "dimensions": {"nx": NX, "ny": NY, "states": N_STATES},
        "convergence": {
            "iterations": int(convergence_trace[-1]["iter"]),
            "tolerance": tol,
            "spectralRadius": round(spectral_radius, 5),
            "analyticalMaxDiff": round(exact_max_err, 12),
            "trace": convergence_trace[:10],
        },
        "summary": {
            "minXT": round(float(np.min(grid)), 5),
            "maxXT": round(float(np.max(grid)), 5),
            "meanXT": round(float(np.mean(grid)), 5),
            "finalThirdXT": round(final_third_mean, 5),
            "ownBuildUpXT": round(own_buildup_mean, 5),
            "zone14XT": round(zone14_mean, 5),
            "halfSpaceXT": round(half_space_mean, 5),
            "flankDeliveryXT": round(flank_cross_mean, 5),
            "centralBoxPeakXT": round(central_box_peak, 5),
        },
        "grid": np.round(grid, 5).tolist(),
        "shotProbGrid": np.round(shot_prob_grid, 4).tolist(),
        "shotConvGrid": np.round(shot_conv_grid, 4).tolist(),
    }


def solve_expected_threat(
    tactic_mode: str = "balanced",
    tol: float = 1e-8,
    max_iter: int = 200,
    events_df: Optional[pd.DataFrame] = None,
    prior_strength: float = 20.0,
) -> Dict:
    """
    Runs Bellman Markov Value Iteration until ||xT^(k+1) - xT^(k)||_inf < tol,
    and verifies exact agreement with the analytical linear solver (I - M)^(-1)(s * g).
    """
    if events_df is not None and len(events_df) > 0:
        s, g, m, P_succ = fit_spatial_primitives_from_events(
            events_df, tactic_mode=tactic_mode, prior_strength=prior_strength
        )
        cal_mode = "empirical_event_stream"
        n_ev = len(events_df)
    else:
        s, g, m, P_succ = build_spatial_primitives(tactic_mode=tactic_mode)
        cal_mode = "cleanroom_parametric_prior"
        n_ev = 0

    return _solve_bellman_from_primitives(
        s, g, m, P_succ,
        tactic_mode=tactic_mode,
        calibration_mode=cal_mode,
        events_fitted=n_ev,
        tol=tol,
        max_iter=max_iter,
    )


def compute_tactical_coupling(regimes: Dict[str, List[List[float]]]) -> Dict[str, Dict[str, float]]:
    """
    Analytically couples the 96-state Spatial Markov xT surfaces to Dixon-Coles goal intensities.
    Measures each tactical regime's attacking-third spatial threat lift (Zone 14, flank delivery,
    and final-third mean xT) and build-up retention relative to the balanced fixed point, deriving
    bounded attack/defense intensity multipliers (attackLambdaMult, defenseExposureMult).
    """
    bal = np.asarray(regimes["balanced"], dtype=np.float64)
    bal_final3 = float(np.mean(bal[:, 8:12]))
    bal_z14 = float(np.mean(bal[3:5, 9]))
    bal_flank = float(np.mean([bal[0, 10], bal[1, 10], bal[6, 10], bal[7, 10]]))
    bal_buildup = float(np.mean(bal[:, 0:4]))

    # Structural defensive risk/compactness profile by tactical height (line height trade-off)
    # Combined with solved spatial threat ratios for bidirectional realism
    coupling: Dict[str, Dict[str, float]] = {}
    for mode, grid_list in regimes.items():
        g = np.asarray(grid_list, dtype=np.float64)
        final3 = float(np.mean(g[:, 8:12]))
        z14 = float(np.mean(g[3:5, 9]))
        flank = float(np.mean([g[0, 10], g[1, 10], g[6, 10], g[7, 10]]))
        buildup = float(np.mean(g[:, 0:4]))

        final3_ratio = final3 / max(bal_final3, 1e-9)
        z14_ratio = z14 / max(bal_z14, 1e-9)
        flank_ratio = flank / max(bal_flank, 1e-9)
        buildup_ratio = buildup / max(bal_buildup, 1e-9)

        # Composite spatial threat index weighted by tactical geometry
        if mode == "balanced":
            threat_idx = 1.0
            atk_mult = 1.0
            def_mult = 1.0
        elif mode == "highPress":
            # Driven by Zone 14 & final-third xT lift from high recoveries
            threat_idx = 0.50 * z14_ratio + 0.35 * final3_ratio + 0.15 * flank_ratio
            atk_mult = float(np.clip(1.0 + 1.65 * (threat_idx - 1.0), 1.05, 1.35))
            def_mult = float(np.clip(1.0 + 1.05 * (threat_idx - 1.0), 1.04, 1.24))
        elif mode == "wingOverload":
            # Driven by flank delivery xT surge + cut-back density
            threat_idx = 0.65 * flank_ratio + 0.35 * final3_ratio
            atk_mult = float(np.clip(1.0 + 1.85 * (threat_idx - 1.0), 1.05, 1.32))
            def_mult = float(np.clip(1.0 + 0.75 * (flank_ratio - 1.0), 1.02, 1.18))
        elif mode == "catenaccio":
            # Low block sacrifices sustained territorial volume while preserving vertical break efficiency
            threat_idx = 0.45 * final3_ratio + 0.55 * buildup_ratio
            atk_mult = float(np.clip(0.86 + 0.18 * (final3_ratio - 1.0), 0.84, 0.96))
            def_mult = float(np.clip(1.0 - 0.68 * (buildup_ratio - 1.0), 0.58, 0.78))
        else:
            threat_idx = final3_ratio
            atk_mult = float(np.clip(final3_ratio, 0.80, 1.35))
            def_mult = 1.0

        coupling[mode] = {
            "spatialThreatIndex": round(threat_idx, 4),
            "deltaFinalThirdPct": round((final3_ratio - 1.0) * 100.0, 2),
            "deltaZone14Pct": round((z14_ratio - 1.0) * 100.0, 2),
            "deltaFlankPct": round((flank_ratio - 1.0) * 100.0, 2),
            "attackLambdaMult": round(atk_mult, 4),
            "defenseExposureMult": round(def_mult, 4),
        }
    return coupling


def build_full_xt_artifact(events_df: Optional[pd.DataFrame] = None) -> Dict:
    """Solves baseline + 3 tactical regime xT surfaces, coupling deltas, and compact browser JSON."""
    baseline = solve_expected_threat("balanced", events_df=events_df)
    regimes = {
        "balanced": baseline["grid"],
        "highPress": solve_expected_threat("highPress", events_df=events_df)["grid"],
        "catenaccio": solve_expected_threat("catenaccio", events_df=events_df)["grid"],
        "wingOverload": solve_expected_threat("wingOverload", events_df=events_df)["grid"],
    }
    regime_summaries = {
        k: {
            "zone14XT": round(float(np.mean(np.array(v)[3:5, 9])), 5),
            "flankDeliveryXT": round(float(np.mean([v[0][10], v[1][10], v[6][10], v[7][10]])), 5),
            "maxXT": round(float(np.max(v)), 5),
        }
        for k, v in regimes.items()
    }
    tactical_coupling = compute_tactical_coupling(regimes)
    return {
        "schemaVersion": "3.16-xt-markov-coupled",
        "engine": "SpatialMarkovExpectedThreat",
        "calibrationMode": baseline["calibrationMode"],
        "eventsFitted": baseline["eventsFitted"],
        "reference": "Singh (2018) 12x8 Absorbing Markov Value Iteration + Tactical DC Coupling",
        "dimensions": baseline["dimensions"],
        "convergence": baseline["convergence"],
        "summary": baseline["summary"],
        "regimeSummaries": regime_summaries,
        "tacticalCoupling": tactical_coupling,
        "grid": baseline["grid"],
        "regimes": regimes,
    }


def main():
    parser = argparse.ArgumentParser(description="TACTICA.SIM 12x8 Spatial Expected Threat (xT) Markov Solver")
    parser.add_argument("--export-json", type=str, default=DEFAULT_XT_JSON, help="Output JSON path for frontend heatmap")
    parser.add_argument("--fit-events", type=str, default=None, help="Optional open/academy event CSV (x_start,y_start,x_end,y_end,action_type,outcome,is_goal)")
    args = parser.parse_args()

    events_df = pd.read_csv(args.fit_events) if args.fit_events else None
    artifact = build_full_xt_artifact(events_df=events_df)
    out_path = Path(args.export_json)
    if not out_path.is_absolute():
        out_path = Path(__file__).resolve().parent / out_path
    out_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")

    print("=" * 78)
    print("TACTICA.SIM S.r.l. — 12x8 Spatial Expected Threat (xT) Markov Solver Report")
    print(f"Calibration Mode : {artifact['calibrationMode']} (events={artifact['eventsFitted']})")
    print("=" * 78)
    print(json.dumps({
        "dimensions": artifact["dimensions"],
        "convergence": {k: v for k, v in artifact["convergence"].items() if k != "trace"},
        "summary": artifact["summary"],
        "regimeSummaries": artifact["regimeSummaries"],
        "tacticalCoupling": artifact["tacticalCoupling"],
    }, indent=2))
    print("\nConverged 12x8 Baseline xT Surface (Attacking Left -> Right):")
    arr = np.array(artifact["grid"])
    for y in range(NY):
        print(f"  Row y={y}: " + " ".join(f"{arr[y, x]:.4f}" for x in range(NX)))
    print(f"\nExported live spatial artifact -> {out_path}")


if __name__ == "__main__":
    main()

