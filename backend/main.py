"""BasketIQ REST API (FastAPI). Also serves the static frontend, so one Railway service
runs the whole stack.

    uvicorn backend.main:app --reload            # local dev  ->  http://localhost:8000
"""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import networkx as nx
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from basketiq import analytics
from basketiq.recommend import COMPONENTS, Recommender, family_key

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
FRONTEND = ROOT / "frontend"
STATE: dict = {}


def records(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> JSON-safe list of dicts (NaN -> null, numpy -> python)."""
    return json.loads(df.to_json(orient="records"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not (ART / "metrics.json").exists():
        raise RuntimeError("artifacts/ missing: run `python -m basketiq.pipeline` first")
    products = pd.read_parquet(ART / "products.parquet")
    rules = pd.read_parquet(ART / "rules.parquet")
    seg_pop = pd.read_parquet(ART / "segment_popularity.parquet").set_index("segment")
    desc = products.set_index("stock_code")["description"].to_dict()
    STATE.update(
        metrics=json.loads((ART / "metrics.json").read_text()),
        products=products, rules=rules, desc=desc, seg_pop=seg_pop,
        customers=pd.read_parquet(ART / "customers.parquet"),
        seg_profile=pd.read_parquet(ART / "segment_profile.parquet"),
        seg_diag=pd.read_parquet(ART / "segment_diagnostics.parquet"),
        rec=Recommender(products["stock_code"].tolist(), rules, pd.read_parquet(ART / "neighbors.parquet"),
                        seg_pop, products.set_index("stock_code")["share"], desc),
    )
    yield
    STATE.clear()


app = FastAPI(title="BasketIQ API", version="1.0.0", lifespan=lifespan)
# Only needed if the frontend is hosted on a different origin (split deployment).
origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
if origins:
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])


def nm(code: str) -> str:
    return STATE["desc"].get(code, code)


def item(code: str) -> dict:
    return {"code": code, "description": nm(code)}


# ----------------------------------------------------------------------------- schema
class RecommendRequest(BaseModel):
    cart: list[str] = Field(default_factory=list, max_length=60)
    segment: str | None = None
    method: Literal["hybrid", "rules", "cf", "segment", "popularity"] = "hybrid"
    k: int = Field(8, ge=1, le=30)
    weights: dict[str, float] | None = None

    @field_validator("weights")
    @classmethod
    def _clean_weights(cls, w):
        if w is None:
            return w
        if set(w) - set(COMPONENTS) or any(v < 0 for v in w.values()):
            raise ValueError(f"weights must be >= 0 and keys in {list(COMPONENTS)}")
        return w


# ----------------------------------------------------------------------------- routes
@app.get("/api/health")
def health():
    return {"status": "ok", "data_source": STATE["metrics"]["meta"]["data_source"]}


@app.get("/api/meta")
def meta():
    M = STATE["metrics"]
    return {"meta": M["meta"], "summary": M["eda"]["summary"], "n_rules": int(len(STATE["rules"])),
            "segments": STATE["rec"].segments, "components": list(COMPONENTS),
            "tuned_weights": M["evaluation"]["best_weights"]}


@app.get("/api/products")
def search_products(q: str = Query("", max_length=60), limit: int = Query(15, ge=1, le=50)):
    p = STATE["products"]
    if q.strip():
        needle = q.strip().upper()
        p = p[p["description"].str.contains(needle, regex=False) | p["stock_code"].str.upper().str.contains(needle, regex=False)]
    return [{"code": r.stock_code, "description": r.description, "baskets": int(r.n_baskets)}
            for r in p.head(limit).itertuples()]


@app.get("/api/example-cart")
def example_cart():
    r = STATE["rules"]
    pick = r[r["antecedent_len"] == 2].head(1)
    pick = pick if len(pick) else r.head(1)
    return [item(c) for c in pick.iloc[0]["antecedents"].split("|")]


@app.post("/api/recommend")
def recommend(req: RecommendRequest):
    rec: Recommender = STATE["rec"]
    unknown = [c for c in req.cart if c not in rec.idx]
    if unknown:
        raise HTTPException(422, detail=f"Unknown product codes: {unknown[:5]}")
    if req.segment is not None and req.segment not in rec.segments:
        raise HTTPException(422, detail=f"Unknown segment: {req.segment}")
    weights = req.weights if req.weights and sum(req.weights.values()) > 0 else STATE["metrics"]["evaluation"]["best_weights"]
    method = req.method if req.cart else "popularity"          # nothing to condition on
    out = rec.recommend(req.cart, req.segment, req.k, weights=weights, method=method)
    return {"method": method, "weights": weights, "cart": [item(c) for c in req.cart],
            "recommendations": records(out)}


@app.get("/api/rules")
def get_rules(min_support: float = Query(0.0, ge=0, le=1), min_confidence: float = Query(0.2, ge=0, le=1),
              min_lift: float = Query(2.0, ge=1, le=1000), significant: bool = True, exclude_variants: bool = True,
              limit: int = Query(300, ge=1, le=1000)):
    r = STATE["rules"]
    f = r[(r["support"] >= min_support) & (r["confidence"] >= min_confidence) & (r["lift"] >= min_lift)]
    if significant:
        f = f[f["q_value"] < 0.05]
    if exclude_variants:        # drop rules that only link colour/size variants of one product family
        fam = {c: family_key(d) for c, d in STATE["desc"].items()}
        f = f[[fam.get(x.consequent) not in {fam.get(a) for a in x.antecedents.split("|")}
               for x in f.itertuples()]]
    shown = f.sort_values("score", ascending=False).head(limit)
    rows = [{"antecedents": [item(a) for a in x.antecedents.split("|")], "consequent": item(x.consequent),
             "support": x.support, "confidence": x.confidence, "lift": x.lift, "leverage": x.leverage,
             "conviction": x.conviction, "q_value": x.q_value} for x in shown.itertuples()]
    # product network of the 40 highest-lift rules (layout computed server side)
    G = nx.DiGraph()
    for x in f.sort_values("lift", ascending=False).head(40).itertuples():
        for a in x.antecedents.split("|"):
            G.add_edge(a, x.consequent)
    pos = nx.spring_layout(G, seed=7, k=0.9) if len(G) else {}
    network = {"nodes": [{"code": n, "description": nm(n), "x": float(pos[n][0]), "y": float(pos[n][1]),
                          "degree": int(G.degree(n))} for n in G.nodes()],
               "edges": [{"source": u, "target": v} for u, v in G.edges()]}
    return {"total": int(len(f)), "total_all": int(len(r)), "rules": json.loads(json.dumps(rows, default=float)),
            "network": network}


@app.get("/api/segments")
def segments():
    c = STATE["customers"]
    sample = c.sample(min(len(c), 3000), random_state=1)[["segment", "pc1", "pc2", "recency", "frequency", "monetary"]]
    return {"info": STATE["metrics"]["segmentation"], "profile": records(STATE["seg_profile"]),
            "points": records(sample), "diagnostics": records(STATE["seg_diag"])}


@app.get("/api/segments/{name}/top-products")
def segment_top(name: str, limit: int = Query(12, ge=1, le=50)):
    if name not in STATE["seg_pop"].index:
        raise HTTPException(404, detail="Unknown segment")
    t = analytics.segment_overindex(STATE["seg_pop"], STATE["customers"], name, limit)
    t.insert(0, "description", [nm(i) for i in t.index])
    t.insert(0, "code", t.index)
    return records(t.reset_index(drop=True))


@app.get("/api/evaluation")
def evaluation():
    return STATE["metrics"]["evaluation"]


@app.get("/api/impact")
def impact(accept: float = Query(0.05, ge=0.001, le=0.5), min_confidence: float = Query(0.15, ge=0, le=1),
           top: int = Query(12, ge=1, le=30)):
    S = STATE["metrics"]["eda"]["summary"]
    r = analytics.bundle_scenarios(STATE["rules"], STATE["products"], S["n_months"], accept, min_confidence, top)
    rows = [{"antecedent": item(x.antecedents), "consequent": item(x.consequent), "confidence": x.confidence,
             "lift": x.lift, "baskets_per_month": x.baskets_per_month, "without_b": x.without_b,
             "uplift": x.uplift} for x in r.itertuples()]
    monthly_rev = S["total_revenue"] / max(S["n_months"], 1.0)
    total = float(r["uplift"].sum()) if len(r) else 0.0
    return {"bundles": json.loads(json.dumps(rows, default=float)), "total_uplift": total,
            "share_of_revenue": total / monthly_rev if monthly_rev else 0.0}


@app.get("/api/eda")
def eda():
    M = STATE["metrics"]
    return {**M["eda"], "cleaning_log": M["cleaning_log"]}


@app.exception_handler(Exception)
async def unhandled(_, exc: Exception):                       # never leak tracebacks to clients
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


# Frontend last, so /api/* routes win.
if FRONTEND.exists():
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
