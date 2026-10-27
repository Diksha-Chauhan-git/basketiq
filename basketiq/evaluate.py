"""Offline evaluation: time-based split + hidden-item basket completion.

Protocol
--------
Models are fitted on the TRAIN window only. For each held-out basket (>= 3 products
from the item universe) one product is hidden at random; the rest is the "cart". A
method scores a hit if the hidden product appears in its top-K. Hyper-parameters
(hybrid weights) are tuned on the VALID window; final numbers are on the TEST window.
Ties are counted against the method (pessimistic ranking), so sparse signals such as
rules-only do not look better than they are.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from . import config as C
from .recommend import COMPONENTS, METHOD_WEIGHTS, Recommender, family_key


def build_cases(df: pd.DataFrame, rec: Recommender, cust_segment: pd.Series,
                rng: np.random.Generator, max_cases: int) -> list[dict]:
    sub = df[df["stock_code"].isin(rec.idx)].drop_duplicates(["invoice", "stock_code"])
    g = sub.groupby("invoice").agg(items=("stock_code", list), cust=("customer_id", "first"))
    g = g[g["items"].str.len() >= 3]
    if len(g) > max_cases:
        g = g.sample(max_cases, random_state=int(rng.integers(0, 2**31 - 1)))
    cases = []
    for items, cust in zip(g["items"], g["cust"]):
        hidden = items[int(rng.integers(0, len(items)))]
        seg = None
        if pd.notna(cust):
            seg = cust_segment.get(int(cust))
        cases.append({"cart": [i for i in items if i != hidden], "hidden": hidden, "segment": seg})
    return cases


def case_arrays(rec: Recommender, cases: list[dict]) -> dict:
    n = len(cases)
    comps = {c: np.zeros((n, rec.n), dtype=np.float32) for c in COMPONENTS}
    cart_mask = np.zeros((n, rec.n), dtype=bool)
    hidden = np.zeros(n, dtype=int)
    for i, cs in enumerate(cases):
        arrs, _ = rec.components(cs["cart"], cs["segment"])
        for c in COMPONENTS:
            comps[c][i] = arrs[c]
        cart_mask[i, [rec.idx[x] for x in cs["cart"]]] = True
        hidden[i] = rec.idx[cs["hidden"]]
    return {"comps": comps, "cart_mask": cart_mask, "hidden": hidden}


def _scores(arrs: dict, weights: dict[str, float]) -> np.ndarray:
    s = sum(weights.get(c, 0.0) * arrs["comps"][c] for c in COMPONENTS)
    return np.where(arrs["cart_mask"], -1.0, s)


def _ranks(s: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    hs = s[np.arange(len(s)), hidden]
    return (s >= hs[:, None]).sum(axis=1)             # ties count against the method


def _metrics(ranks: np.ndarray, k: int) -> dict:
    hit = ranks <= k
    ndcg = np.where(hit, 1.0 / np.log2(ranks + 1.0), 0.0)
    return {"hit_rate": float(hit.mean()), "precision": float(hit.mean() / k),
            "recall": float(hit.mean()), "ndcg": float(ndcg.mean())}


def _weight_grid(step: float):
    m = int(round(1 / step))
    for combo in itertools.product(range(m + 1), repeat=len(COMPONENTS) - 1):
        if sum(combo) <= m:
            vals = list(combo) + [m - sum(combo)]
            yield {c: v / m for c, v in zip(COMPONENTS, vals)}


def tune_weights(arrs: dict, k: int = 10, step: float = C.WEIGHT_STEP) -> tuple[dict, list[dict]]:
    results = []
    for w in _weight_grid(step):
        m = _metrics(_ranks(_scores(arrs, w), arrs["hidden"]), k)
        results.append({"weights": w, "hit_rate": m["hit_rate"], "ndcg": m["ndcg"]})
    results.sort(key=lambda r: (r["hit_rate"], r["ndcg"]), reverse=True)
    return results[0]["weights"], results[:5]


def evaluate(rec: Recommender, valid_df: pd.DataFrame, test_df: pd.DataFrame,
             cust_segment: pd.Series, seed: int = C.SEED) -> dict:
    rng = np.random.default_rng(seed)
    valid_cases = build_cases(valid_df, rec, cust_segment, rng, C.MAX_EVAL_CASES)
    test_cases = build_cases(test_df, rec, cust_segment, rng, C.MAX_EVAL_CASES)
    if len(valid_cases) < 30 or len(test_cases) < 30:
        raise RuntimeError("Too few evaluation baskets; check the time split / item universe.")

    v_arrs = case_arrays(rec, valid_cases)
    best_w, top_grid = tune_weights(v_arrs, k=10)
    t_arrs = case_arrays(rec, test_cases)

    methods = {
        "Popularity (baseline)": METHOD_WEIGHTS["popularity"],
        "Segment popularity": METHOD_WEIGHTS["segment"],
        "Association rules": METHOD_WEIGHTS["rules"],
        "Item-based CF": METHOD_WEIGHTS["cf"],
        "Hybrid (default weights)": C.DEFAULT_WEIGHTS,
        "Hybrid (tuned)": best_w,
    }
    # cases where the hidden product has NO same-family sibling (colour variant) in the cart
    fam = lambda c: family_key(rec.desc.get(c, c))  # noqa: E731
    no_sib = np.array([fam(cs["hidden"]) not in {fam(x) for x in cs["cart"]} for cs in test_cases])
    out, hits10, ranks_by = {}, {}, {}
    for name, w in methods.items():
        s = _scores(t_arrs, w)
        r = _ranks(s, t_arrs["hidden"])
        ranks_by[name] = r
        entry = {"weights": w}
        for k in C.TOP_K:
            entry[f"@{k}"] = _metrics(r, k)
        topk = np.argpartition(-s, 10, axis=1)[:, :10]
        topk = topk[np.take_along_axis(s, topk, axis=1) > 0]       # zero-score items are not recommendations
        entry["coverage@10"] = float(len(np.unique(topk)) / rec.n)
        entry["@10_no_variant"] = float((r <= 10)[no_sib].mean()) if no_sib.any() else None
        hits10[name] = (r <= 10)
        out[name] = entry

    # bootstrap 95% CI of HitRate@10
    n = len(test_cases)
    boot_idx = rng.integers(0, n, size=(1000, n))
    for name in out:
        means = hits10[name][boot_idx].mean(axis=1)
        out[name]["@10"]["ci_lo"], out[name]["@10"]["ci_hi"] = (float(np.percentile(means, 2.5)),
                                                                float(np.percentile(means, 97.5)))

    # paired exact McNemar: tuned hybrid vs popularity baseline at K=10
    a, b = hits10["Hybrid (tuned)"], hits10["Popularity (baseline)"]
    only_h, only_b = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(only_h, only_h + only_b, 0.5).pvalue if (only_h + only_b) > 0 else 1.0
    rule_cov = float((t_arrs["comps"]["rules"].max(axis=1) > 0).mean())
    return {
        "protocol": "time-based split; hide one product per held-out basket; rank all non-cart products",
        "n_valid_cases": len(valid_cases), "n_test_cases": len(test_cases),
        "n_items": rec.n, "n_no_variant_cases": int(no_sib.sum()), "best_weights": best_w, "tuning_top5": top_grid,
        "methods": out, "rule_coverage": rule_cov,
        "mcnemar_hybrid_vs_popularity": {"hybrid_only": only_h, "baseline_only": only_b, "p_value": float(p)},
    }
