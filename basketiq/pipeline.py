"""End-to-end pipeline: load -> clean -> EDA -> fit/evaluate -> refit on all data -> save.

    python -m basketiq.pipeline --source synthetic
    python -m basketiq.pipeline --source real --raw data/raw/online_retail_II.xlsx
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config as C
from .cf import item_neighbors
from .data import clean_transactions, load_raw
from .evaluate import evaluate
from .recommend import Recommender
from .rules import build_basket_matrix, mine_rules
from .segments import compute_rfm, fit_segments, segment_popularity


@dataclass
class Models:
    items: list
    products: pd.DataFrame
    rules: pd.DataFrame
    rule_info: dict
    neighbors: pd.DataFrame
    seg: dict
    seg_pop: pd.DataFrame
    pop: pd.Series
    n_invoices: int

    def recommender(self) -> Recommender:
        return Recommender(self.items, self.rules, self.neighbors, self.seg_pop, self.pop,
                           self.products.set_index("stock_code")["description"].to_dict())


def fit_models(df: pd.DataFrame, min_support: float | None = None) -> Models:
    n_invoices = df["invoice"].nunique()
    prod = df.groupby("stock_code").agg(
        description=("description", "first"), n_baskets=("invoice", "nunique"),
        n_customers=("customer_id", "nunique"), avg_price=("price", "mean"),
        revenue=("revenue", "sum")).reset_index()
    prod["share"] = prod["n_baskets"] / n_invoices
    prod = prod.sort_values("n_baskets", ascending=False).head(C.N_ITEMS).reset_index(drop=True)
    items = prod["stock_code"].tolist()

    X, _ = build_basket_matrix(df, items)
    rules, rule_info = mine_rules(X, items, min_support=min_support or C.MIN_SUPPORT)
    neighbors = item_neighbors(df, items)
    seg = fit_segments(compute_rfm(df))
    seg_pop = segment_popularity(df, items, seg["customers"]["segment"])
    pop = prod.set_index("stock_code")["share"]
    return Models(items, prod, rules, rule_info, neighbors, seg, seg_pop, pop, n_invoices)


def compute_eda(df: pd.DataFrame, rfm: pd.DataFrame) -> dict:
    inv = df.groupby("invoice").agg(date=("invoice_date", "min"), lines=("stock_code", "nunique"),
                                    revenue=("revenue", "sum"), customer=("customer_id", "first"))
    monthly = inv.groupby(inv["date"].dt.to_period("M").astype(str)).agg(
        revenue=("revenue", "sum"), invoices=("revenue", "size")).reset_index()
    monthly.columns = ["month", "revenue", "invoices"]
    size_counts = inv["lines"].clip(upper=40).value_counts().sort_index()
    cover = df.groupby("stock_code")["invoice"].nunique().sort_values(ascending=False)
    cum = cover.cumsum() / cover.sum()
    top = (df.groupby(["stock_code", "description"]).agg(baskets=("invoice", "nunique"),
                                                         revenue=("revenue", "sum"))
           .reset_index().sort_values("baskets", ascending=False).head(15))
    country = df.groupby("country")["revenue"].sum().sort_values(ascending=False).head(8)
    n_months = max((inv["date"].max() - inv["date"].min()).days / 30.4, 1.0)
    return {
        "summary": {
            "rows": int(len(df)), "invoices": int(len(inv)),
            "customers": int(df["customer_id"].nunique()), "products": int(df["stock_code"].nunique()),
            "countries": int(df["country"].nunique()),
            "date_min": str(inv["date"].min().date()), "date_max": str(inv["date"].max().date()),
            "n_months": float(n_months),
            "guest_invoice_share": float(inv["customer"].isna().mean()),
            "total_revenue": float(df["revenue"].sum()),
            "avg_invoice_value": float(inv["revenue"].mean()),
            "median_invoice_value": float(inv["revenue"].median()),
            "basket_size_mean": float(inv["lines"].mean()), "basket_size_median": float(inv["lines"].median()),
            "basket_size_std": float(inv["lines"].std()), "basket_size_skew": float(inv["lines"].skew()),
            "basket_size_p95": float(inv["lines"].quantile(0.95)),
            "single_item_basket_share": float((inv["lines"] == 1).mean()),
            "products_for_80pct_of_baskets": int((cum < 0.8).sum() + 1),
            "matrix_density": float(df.drop_duplicates(["invoice", "stock_code"]).shape[0]
                                    / (len(inv) * df["stock_code"].nunique())),
        },
        "monthly": monthly.to_dict("records"),
        "basket_size_hist": {int(k): int(v) for k, v in size_counts.items()},
        "top_products": top.to_dict("records"),
        "top_countries": {k: float(v) for k, v in country.items()},
        "rfm_spearman": rfm[["recency", "frequency", "monetary"]].corr(method="spearman").round(3).to_dict(),
    }


def save_artifacts(final: Models, eda: dict, log: list, eval_res: dict, meta: dict, out=C.ART_DIR) -> None:
    out.mkdir(parents=True, exist_ok=True)
    final.products.to_parquet(out / "products.parquet", index=False)
    final.rules.to_parquet(out / "rules.parquet", index=False)
    final.neighbors.to_parquet(out / "neighbors.parquet", index=False)
    cust = final.seg["customers"].reset_index().rename(columns={"index": "customer_id"})
    cust.to_parquet(out / "customers.parquet", index=False)
    final.seg["profile"].to_parquet(out / "segment_profile.parquet", index=False)
    final.seg["diagnostics"].to_parquet(out / "segment_diagnostics.parquet", index=False)
    final.seg_pop.reset_index().to_parquet(out / "segment_popularity.parquet", index=False)
    seg_meta = {"k": final.seg["k"], "silhouette": final.seg["silhouette"],
                "pca_explained": final.seg["pca_explained"], "kruskal": final.seg["kruskal"]}
    metrics = {"meta": meta, "cleaning_log": log, "eda": eda, "rule_mining": final.rule_info,
               "segmentation": seg_meta, "evaluation": eval_res}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))


def run(source: str = "synthetic", raw_path: str | None = None, min_support: float | None = None,
        out=C.ART_DIR, report: bool = True) -> dict:
    t0 = time.time()
    if source == "synthetic":
        from .synth import generate
        print("[1/6] Generating SYNTHETIC data (dev/test only)…")
        from .data import standardize
        raw = standardize(generate())
    else:
        if not raw_path:
            raise SystemExit("--raw is required with --source real")
        print(f"[1/6] Loading {raw_path} …")
        raw = load_raw(raw_path)

    print("[2/6] Cleaning…")
    df, log = clean_transactions(raw)
    inv_date = df.groupby("invoice")["invoice_date"].min()
    df["inv_date"] = df["invoice"].map(inv_date)
    t1, t2 = inv_date.quantile([C.TRAIN_END_Q, C.VALID_END_Q])
    train, valid, test = (df[df["inv_date"] <= t1], df[(df["inv_date"] > t1) & (df["inv_date"] <= t2)],
                          df[df["inv_date"] > t2])

    print("[3/6] EDA…")
    eda = compute_eda(df, compute_rfm(df))

    print(f"[4/6] Fitting on train window ({len(train):,} rows) and evaluating…")
    m_train = fit_models(train, min_support)
    eval_res = evaluate(m_train.recommender(), valid, test, m_train.seg["customers"]["segment"])
    eval_res["split"] = {"train_end": str(t1.date()), "valid_end": str(t2.date()),
                         "train_rows": int(len(train)), "valid_rows": int(len(valid)),
                         "test_rows": int(len(test)), "train_rules": m_train.rule_info.get("n_rules", 0)}

    print("[5/6] Refitting on all data for deployment…")
    final = fit_models(df, min_support)

    meta = {"data_source": source, "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tuned_weights": eval_res["best_weights"], "n_items": len(final.items),
            "params": {"min_support": final.rule_info.get("min_support_used"),
                       "min_confidence": C.MIN_CONFIDENCE, "min_lift": C.MIN_LIFT,
                       "max_rule_len": C.MAX_RULE_LEN, "cf_neighbors": C.CF_NEIGHBORS, "seed": C.SEED}}
    print("[6/6] Saving artifacts…")
    save_artifacts(final, eda, log, eval_res, meta, out)

    if report:
        from .report import build_report
        path = build_report(out)
        print(f"Report written to {path}")
    print(f"Done in {time.time() - t0:.0f}s. Artifacts in {out}")
    return json.loads((out / "metrics.json").read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--raw", help="path to online_retail_II.xlsx / .csv")
    ap.add_argument("--min-support", type=float, default=None)
    ap.add_argument("--no-report", action="store_true")
    a = ap.parse_args()
    run(a.source, a.raw, a.min_support, report=not a.no_report)
