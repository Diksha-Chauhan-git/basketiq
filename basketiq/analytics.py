"""Business-analytics helpers shared by the API (numpy/pandas only)."""
from __future__ import annotations

import pandas as pd


def bundle_scenarios(rules: pd.DataFrame, products: pd.DataFrame, n_months: float,
                     accept: float = 0.05, min_conf: float = 0.15, topn: int = 12) -> pd.DataFrame:
    """Estimated monthly uplift = baskets/month with A that lack B x acceptance x avg price of B."""
    price = products.set_index("stock_code")["avg_price"]
    r = rules[(rules["q_value"] < 0.05) & (rules["confidence"] >= min_conf) &
              (rules["antecedent_len"] == 1)].copy()
    r["baskets_per_month"] = r["n_antecedent"] / max(n_months, 1.0)
    r["without_b"] = r["baskets_per_month"] * (1 - r["confidence"])
    r["uplift"] = r["without_b"] * accept * r["consequent"].map(price)
    return r.sort_values("uplift", ascending=False).head(topn)


def segment_overindex(seg_pop: pd.DataFrame, customers: pd.DataFrame, segment: str,
                      topn: int = 12, min_share: float = 0.05) -> pd.DataFrame:
    """Products a segment buys disproportionately often vs all customers."""
    sizes = customers["segment"].value_counts()
    overall = seg_pop.mul(sizes.reindex(seg_pop.index), axis=0).sum() / sizes.sum()
    t = pd.DataFrame({"segment_share": seg_pop.loc[segment], "overall_share": overall})
    t = t[t["segment_share"] >= min_share]
    t["over_index"] = t["segment_share"] / t["overall_share"]
    return t.sort_values("over_index", ascending=False).head(topn)
