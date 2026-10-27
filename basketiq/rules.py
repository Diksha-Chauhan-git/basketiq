"""Association-rule mining (FP-Growth / Apriori family) with significance testing."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import chi2 as chi2_dist

from . import config as C


def build_basket_matrix(df: pd.DataFrame, items: list[str]):
    """Binary invoice x item sparse matrix restricted to the item universe."""
    sub = df[df["stock_code"].isin(set(items))][["invoice", "stock_code"]].drop_duplicates()
    inv_codes, inv_index = pd.factorize(sub["invoice"])
    item_idx = {c: i for i, c in enumerate(items)}
    cols = sub["stock_code"].map(item_idx).to_numpy()
    X = sparse.csr_matrix((np.ones(len(sub), dtype=np.int8), (inv_codes, cols)),
                          shape=(len(inv_index), len(items)))
    return X, inv_index


def _bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.clip(ranked, 0, 1)
    return q


def mine_rules(X: sparse.csr_matrix, items: list[str],
               min_support: float = C.MIN_SUPPORT, min_confidence: float = C.MIN_CONFIDENCE,
               min_lift: float = C.MIN_LIFT, max_len: int = C.MAX_RULE_LEN) -> tuple[pd.DataFrame, dict]:
    """Mine rules with a single-item consequent.

    Returns (rules_df, info). Each rule carries support, confidence, lift, leverage,
    conviction, a chi-square test of independence (A vs C) and BH-adjusted q-value.
    """
    from mlxtend.frequent_patterns import association_rules, fpgrowth

    # only baskets with >= 2 items can express an association
    keep = np.asarray(X.sum(axis=1)).ravel() >= 2
    Xb = X[keep]
    n_baskets = Xb.shape[0]
    sdf = pd.DataFrame.sparse.from_spmatrix(Xb.astype(bool), columns=items)

    ms = min_support
    while True:
        freq = fpgrowth(sdf, min_support=ms, use_colnames=True, max_len=max_len)
        if len(freq) <= C.MAX_ITEMSETS:
            break
        ms *= 1.3                                   # keep memory bounded on dense data
    info = {"n_baskets_mined": int(n_baskets), "min_support_used": float(ms),
            "n_frequent_itemsets": int(len(freq))}
    if len(freq) == 0:
        return pd.DataFrame(), info

    rules = association_rules(freq, num_itemsets=n_baskets, metric="confidence",
                              min_threshold=min_confidence)
    rules = rules[(rules["lift"] >= min_lift) & (rules["consequents"].apply(len) == 1)].copy()
    if rules.empty:
        return pd.DataFrame(), info

    N = float(n_baskets)
    a_cnt = rules["antecedent support"].to_numpy() * N
    c_cnt = rules["consequent support"].to_numpy() * N
    ac_cnt = rules["support"].to_numpy() * N
    a, b = ac_cnt, a_cnt - ac_cnt
    c, d = c_cnt - ac_cnt, N - a_cnt - c_cnt + ac_cnt
    denom = (a + b) * (c + d) * (a + c) * (b + d)
    chi2 = np.where(denom > 0, N * (a * d - b * c) ** 2 / np.where(denom > 0, denom, 1), 0.0)
    pval = chi2_dist.sf(chi2, 1)

    out = pd.DataFrame({
        "antecedents": ["|".join(sorted(x)) for x in rules["antecedents"]],
        "consequent": [next(iter(x)) for x in rules["consequents"]],
        "antecedent_len": rules["antecedents"].apply(len).to_numpy(),
        "support": rules["support"].to_numpy(),
        "confidence": rules["confidence"].to_numpy(),
        "lift": rules["lift"].to_numpy(),
        "leverage": rules["leverage"].to_numpy(),
        "conviction": rules["conviction"].replace([np.inf], np.nan).fillna(99.0).to_numpy(),
        "n_antecedent": np.round(a_cnt).astype(int),
        "n_both": np.round(ac_cnt).astype(int),
        "chi2": chi2,
        "p_value": pval,
    })
    out["q_value"] = _bh_fdr(out["p_value"].to_numpy())
    # lift-adjusted confidence: favours rules that are both reliable AND non-obvious
    out["score"] = out["confidence"] * np.log2(1.0 + out["lift"])
    out = out.sort_values("score", ascending=False).reset_index(drop=True)
    info["n_rules"] = int(len(out))
    info["share_significant_q05"] = float((out["q_value"] < 0.05).mean())
    return out, info
