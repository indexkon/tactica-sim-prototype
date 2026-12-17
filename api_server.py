"""
TACTICA.SIM S.r.l. — Pan-European FastAPI Inference & Spatial xT Microservice (TRL 5)
=====================================================================================
Run locally: uvicorn api_server:app --reload --port 8000
Swagger UI:  http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from tactica_bayes_dc_engine import (
    DEFAULT_EUROPE_JSON,
    LEAGUE_META,
    TimeDecayedBayesDixonColes,
    compute_laplace_posterior_se,
    load_europe_big5_dataset,
)
from tactica_xt_engine import DEFAULT_XT_JSON, build_full_xt_artifact

logger = logging.getLogger("tactica.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

REPO_ROOT = Path(__file__).resolve().parent
TacticMode = Literal["balanced", "highPress", "catenaccio", "wingOverload"]


# ---------------------------------------------------------------------------
# Runtime State Container (Initialized via FastAPI lifespan or lazy bootstrap)
# ---------------------------------------------------------------------------
class EngineRuntime:
    def __init__(self) -> None:
        self.loaded: bool = False
        self.data_source: str = ""
        self.league_models: Dict[str, TimeDecayedBayesDixonColes] = {}
        self.league_ci: Dict[str, Dict[str, Dict[str, float]]] = {}
        self.team_to_league: Dict[str, str] = {}
        self.xt_artifact: Dict[str, Any] = {}
        self.boot_mode: str = "uninitialized"

    def _hydrate_model_from_json(self, lg_payload: Dict[str, Any]) -> Tuple[TimeDecayedBayesDixonColes, Dict[str, Dict[str, float]]]:
        hp = lg_payload.get("hyperparameters", {})
        gl = lg_payload["global"]
        teams_dict = lg_payload["teams"]
        m = TimeDecayedBayesDixonColes(
            xi=float(hp.get("xi", 0.0020)),
            prior_var=float(hp.get("priorVar", 0.25)),
        )
        m.teams = sorted(teams_dict.keys())
        m.team_to_idx = {code: idx for idx, code in enumerate(m.teams)}
        m.attack = np.array([float(teams_dict[c]["alpha"]) for c in m.teams], dtype=np.float64)
        m.defense = np.array([float(teams_dict[c]["beta"]) for c in m.teams], dtype=np.float64)
        m.mu = float(gl["mu"])
        m.home_adv = float(gl["homeAdvantage"])
        m.rho = float(gl["rho"])
        m.matches_fitted = int(lg_payload.get("totalMatches", 0))

        ci_map: Dict[str, Dict[str, float]] = {}
        for code in m.teams:
            td = teams_dict[code]
            ci_map[code] = {
                "alpha_ci95": float(td.get("alphaCI95", 0.22)),
                "beta_ci95": float(td.get("betaCI95", 0.22)),
                "matches": int(td.get("matches", 0)),
            }
        return m, ci_map

    def ensure_loaded(self) -> None:
        if self.loaded:
            return
        t0 = time.perf_counter()
        force_refit = os.getenv("TACTICA_REFIT_ON_START", "0").strip().lower() in ("1", "true", "yes")
        eu_json_path = REPO_ROOT / DEFAULT_EUROPE_JSON
        xt_json_path = REPO_ROOT / DEFAULT_XT_JSON

        if not force_refit and eu_json_path.exists():
            try:
                eu_payload = json.loads(eu_json_path.read_text(encoding="utf-8"))
                leagues_block = eu_payload.get("leagues", {})
                if set(LEAGUE_META.keys()).issubset(set(leagues_block.keys())):
                    self.data_source = str(eu_payload.get("dataSource", DEFAULT_EUROPE_JSON))
                    for lg_id in LEAGUE_META:
                        m, ci_map = self._hydrate_model_from_json(leagues_block[lg_id])
                        self.league_models[lg_id] = m
                        self.league_ci[lg_id] = ci_map
                        for tm in m.teams:
                            self.team_to_league[tm] = lg_id
                    self.boot_mode = "precalibrated_json"
            except Exception as exc:
                logger.warning("Falling back to live CSV calibration (%s)", exc)
                self.league_models.clear()
                self.league_ci.clear()
                self.team_to_league.clear()

        if not self.league_models:
            df_big5, data_src = load_europe_big5_dataset()
            self.data_source = data_src
            for lg_id in LEAGUE_META:
                sub = df_big5[df_big5["League"] == lg_id]
                if len(sub) > 0:
                    m = TimeDecayedBayesDixonColes(xi=0.0020, prior_var=0.25).fit(sub)
                    self.league_models[lg_id] = m
                    self.league_ci[lg_id] = compute_laplace_posterior_se(sub, m)
                    for tm in m.teams:
                        self.team_to_league[tm] = lg_id
            self.boot_mode = "live_csv_fit"

        if not force_refit and xt_json_path.exists():
            try:
                xt_disk = json.loads(xt_json_path.read_text(encoding="utf-8"))
                if "tacticalCoupling" in xt_disk and "regimes" in xt_disk:
                    self.xt_artifact = xt_disk
            except Exception:
                self.xt_artifact = {}

        if not self.xt_artifact:
            self.xt_artifact = build_full_xt_artifact()

        self.loaded = True
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "TACTICA.SIM engine ready (%s, %d leagues, %d clubs, %.1f ms)",
            self.boot_mode,
            len(self.league_models),
            sum(len(m.teams) for m in self.league_models.values()),
            elapsed_ms,
        )

    @property
    def default_model(self) -> TimeDecayedBayesDixonColes:
        self.ensure_loaded()
        return self.league_models.get("calcio") or next(iter(self.league_models.values()))


runtime = EngineRuntime()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    runtime.ensure_loaded()
    yield


app = FastAPI(
    title="TACTICA.SIM Pan-European Bayes Dixon-Coles & Spatial xT Engine",
    description="Quantitative football simulation microservice coupling Time-Decayed Empirical Bayes Dixon-Coles (5,256 Big-5 matches) with 12×8 Spatial Markov Expected Threat (xT).",
    version="3.16-mimit",
    lifespan=lifespan,
)

_raw_origins = os.getenv("TACTICA_CORS_ORIGINS", "*").strip()
_cors_origins = ["*"] if _raw_origins == "*" else [o.strip() for o in _raw_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_inference_timing_header(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Inference-Ms"] = f"{(time.perf_counter() - t0) * 1000.0:.2f}"
    return response


# ---------------------------------------------------------------------------
# Typed Pydantic Request & Response Schemas (Clean Swagger / OpenAPI Docs)
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    home_team: str = Field("AMB", min_length=2, max_length=6, examples=["AMB"])
    away_team: str = Field("MIL", min_length=2, max_length=6, examples=["MIL"])
    league: Optional[str] = Field(None, examples=["calcio"])
    tactic_h: Optional[TacticMode] = Field(None, description="Optional home Spatial xT tactical regime")
    tactic_a: Optional[TacticMode] = Field(None, description="Optional away Spatial xT tactical regime")
    tactic_mult_h: Optional[float] = Field(None, ge=0.5, le=1.8)
    tactic_mult_a: Optional[float] = Field(None, ge=0.5, le=1.8)


class HealthResponse(BaseModel):
    status: str
    version: str
    boot_mode: str
    model: str
    data_source: str
    leagues_calibrated: int
    matches_calibrated: int
    teams_calibrated: int
    serie_a_rho: float
    serie_a_home_advantage: float
    xt_states: int
    xt_spectral_radius: float
    xt_calibration_mode: str


class LeagueSummary(BaseModel):
    name: str
    matches: int
    clubs: int
    mu: float
    home_advantage: float
    rho: float


class OutcomeProbabilities(BaseModel):
    home: float
    draw: float
    away: float


class ModalScore(BaseModel):
    h: int
    a: int
    probPct: float


class UncertaintyBand(BaseModel):
    alpha_h_ci95: float
    beta_h_ci95: float
    alpha_a_ci95: float
    beta_a_ci95: float
    lambda_h_ci95: List[float]
    lambda_a_ci95: List[float]


class PredictResponse(BaseModel):
    home: str
    away: str
    league: str
    xG_H: float
    xG_A: float
    rho: float
    probabilities: OutcomeProbabilities
    modalScore: ModalScore
    shannonEntropy: float
    matrix6x6: List[List[float]]
    tacticCoupling: Dict[str, Any]
    uncertainty: UncertaintyBand


class XtGridResponse(BaseModel):
    schemaVersion: str
    calibrationMode: str
    tacticMode: TacticMode
    dimensions: Dict[str, int]
    convergence: Dict[str, Any]
    summary: Dict[str, float]
    coupling: Dict[str, float]
    grid: List[List[float]]


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
def health():
    runtime.ensure_loaded()
    model = runtime.default_model
    return {
        "status": "ok",
        "version": "3.16-mimit",
        "boot_mode": runtime.boot_mode,
        "model": "PanEuropeanTimeDecayedBayesDixonColes + CoupledSpatialMarkovXT",
        "data_source": runtime.data_source,
        "leagues_calibrated": len(runtime.league_models),
        "matches_calibrated": int(sum(m.matches_fitted for m in runtime.league_models.values())),
        "teams_calibrated": int(sum(len(m.teams) for m in runtime.league_models.values())),
        "serie_a_rho": round(model.rho, 4),
        "serie_a_home_advantage": round(model.home_adv, 4),
        "xt_states": int(runtime.xt_artifact["dimensions"]["states"]),
        "xt_spectral_radius": float(runtime.xt_artifact["convergence"]["spectralRadius"]),
        "xt_calibration_mode": str(runtime.xt_artifact.get("calibrationMode", "cleanroom_parametric_prior")),
    }


@app.get("/leagues", response_model=Dict[str, LeagueSummary])
def list_leagues():
    runtime.ensure_loaded()
    return {
        lg_id: {
            "name": LEAGUE_META[lg_id]["name"],
            "matches": m.matches_fitted,
            "clubs": len(m.teams),
            "mu": round(m.mu, 4),
            "home_advantage": round(m.home_adv, 4),
            "rho": round(m.rho, 4),
        }
        for lg_id, m in runtime.league_models.items()
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    runtime.ensure_loaded()
    h_code = req.home_team.strip().upper()
    a_code = req.away_team.strip().upper()
    if h_code == a_code:
        raise HTTPException(status_code=400, detail="home_team and away_team must differ")

    target_lg = req.league.strip().lower() if req.league else None
    if target_lg is None:
        lg_h = runtime.team_to_league.get(h_code)
        lg_a = runtime.team_to_league.get(a_code)
        target_lg = lg_h if (lg_h and lg_h == lg_a) else (lg_h or "calcio")

    if target_lg not in runtime.league_models:
        raise HTTPException(status_code=404, detail=f"Unknown league '{target_lg}'")

    # Couple 12x8 Spatial Markov xT tactical regimes into Dixon-Coles goal intensities
    coupling_map = runtime.xt_artifact.get("tacticalCoupling", {})
    tac_h = req.tactic_h or "balanced"
    tac_a = req.tactic_a or "balanced"
    c_h = coupling_map.get(tac_h, {"attackLambdaMult": 1.0, "defenseExposureMult": 1.0})
    c_a = coupling_map.get(tac_a, {"attackLambdaMult": 1.0, "defenseExposureMult": 1.0})

    # Pre-match active tactical phase weighting (55% active window) combined with cross-exposure
    eff_xt_h = (1.0 + (c_h["attackLambdaMult"] - 1.0) * 0.55) * (1.0 + (c_a["defenseExposureMult"] - 1.0) * 0.55)
    eff_xt_a = (1.0 + (c_a["attackLambdaMult"] - 1.0) * 0.55) * (1.0 + (c_h["defenseExposureMult"] - 1.0) * 0.55)

    mult_h = req.tactic_mult_h if req.tactic_mult_h is not None else round(float(np.clip(eff_xt_h, 0.55, 1.75)), 4)
    mult_a = req.tactic_mult_a if req.tactic_mult_a is not None else round(float(np.clip(eff_xt_a, 0.55, 1.75)), 4)

    pred = runtime.league_models[target_lg].predict(
        h_code,
        a_code,
        tactic_mult_h=mult_h,
        tactic_mult_a=mult_a,
    )

    # Propagate Laplace 95% credible intervals via delta method in log-intensity space
    ci_lg = runtime.league_ci.get(target_lg, {})
    ci_h = ci_lg.get(h_code, {"alpha_ci95": 0.28, "beta_ci95": 0.28})
    ci_a = ci_lg.get(a_code, {"alpha_ci95": 0.28, "beta_ci95": 0.28})
    log_ci_h = math.hypot(ci_h["alpha_ci95"], ci_a["beta_ci95"])
    log_ci_a = math.hypot(ci_a["alpha_ci95"], ci_h["beta_ci95"])

    out = pred.to_frontend_json()
    out["league"] = target_lg
    out["tacticCoupling"] = {
        "homeTactic": tac_h,
        "awayTactic": tac_a,
        "effectiveMultH": round(mult_h, 4),
        "effectiveMultA": round(mult_a, 4),
        "source": "manual_override" if (req.tactic_mult_h is not None or req.tactic_mult_a is not None) else "spatial_markov_xt",
    }
    out["uncertainty"] = {
        "alpha_h_ci95": round(ci_h["alpha_ci95"], 4),
        "beta_h_ci95": round(ci_h["beta_ci95"], 4),
        "alpha_a_ci95": round(ci_a["alpha_ci95"], 4),
        "beta_a_ci95": round(ci_a["beta_ci95"], 4),
        "lambda_h_ci95": [round(max(0.10, pred.lambda_h * math.exp(-log_ci_h)), 3), round(pred.lambda_h * math.exp(log_ci_h), 3)],
        "lambda_a_ci95": [round(max(0.10, pred.lambda_a * math.exp(-log_ci_a)), 3), round(pred.lambda_a * math.exp(log_ci_a), 3)],
    }
    return out


@app.get("/xt-grid", response_model=XtGridResponse)
def get_xt_grid(
    tactic: TacticMode = Query("balanced", description="Tactical regime for 12×8 Spatial Markov xT surface")
):
    runtime.ensure_loaded()
    return {
        "schemaVersion": runtime.xt_artifact["schemaVersion"],
        "calibrationMode": runtime.xt_artifact.get("calibrationMode", "cleanroom_parametric_prior"),
        "tacticMode": tactic,
        "dimensions": runtime.xt_artifact["dimensions"],
        "convergence": {k: v for k, v in runtime.xt_artifact["convergence"].items() if k != "trace"},
        "summary": runtime.xt_artifact["regimeSummaries"][tactic],
        "coupling": runtime.xt_artifact["tacticalCoupling"][tactic],
        "grid": runtime.xt_artifact["regimes"][tactic],
    }
