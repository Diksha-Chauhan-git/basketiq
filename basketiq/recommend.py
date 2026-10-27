"""Hybrid recommender. Light imports only (numpy / pandas) so the web app stays small."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

COMPONENTS = ("rules", "cf", "segment", "popularity")
METHOD_WEIGHTS = {
    "popularity": {"popularity": 1.0},
    "rules": {"rules": 1.0, "popularity": 0.01},       # tiny popularity term = tie-break
    "cf": {"cf": 1.0, "popularity": 0.01},
    "segment": {"segment": 1.0, "popularity": 0.01},
}


def family_key(description: str) -> str:
    """Product family = description minus its last word (colour / variant), e.g. REGENCY TEA PLATE PINK -> REGENCY TEA PLATE."""
    toks = str(description).split()
    return " ".join(toks[:-1]) if len(toks) >= 3 else str(description)


class Recommender:
    """Scores every product in the item universe for a given cart (+ optional segment).

    Four signals, each normalised to [0, 1] over the candidate set:
      rules       best matching association rule, lift-adjusted confidence
      cf          summed item-item cosine similarity to the cart items
      segment     share of the customer's segment that buys the product
      popularity  share of all baskets containing the product
    """

    def __init__(self, items, rules: pd.DataFrame, neighbors: pd.DataFrame,
                 seg_pop: pd.DataFrame, pop: pd.Series, descriptions: dict[str, str] | None = None):
        self.items = list(items)
        self.idx = {c: i for i, c in enumerate(self.items)}
        self.n = len(self.items)
        self.desc = descriptions or {}

        self.ant_sets, self.cons_idx, self.rule_conf, self.rule_lift, self.rule_score = [], [], [], [], []
        self.by_item: dict[int, list[int]] = defaultdict(list)
        for r in rules.itertuples(index=False):
            ant = frozenset(r.antecedents.split("|"))
            if r.consequent not in self.idx or any(a not in self.idx for a in ant):
                continue
            k = len(self.ant_sets)
            self.ant_sets.append(ant)
            self.cons_idx.append(self.idx[r.consequent])
            self.rule_conf.append(float(r.confidence))
            self.rule_lift.append(float(r.lift))
            self.rule_score.append(float(r.score))
            for a in ant:
                self.by_item[self.idx[a]].append(k)
        self.cons_idx = np.array(self.cons_idx, dtype=int)
        self.rule_score = np.array(self.rule_score)

        nb: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if len(neighbors):
            for item, g in neighbors.groupby("item"):
                if item in self.idx:
                    keep = g[g["neighbor"].isin(self.idx)]
                    nb[self.idx[item]] = (keep["neighbor"].map(self.idx).to_numpy(),
                                          keep["sim"].to_numpy(dtype=float))
        self.nb = nb
        self.seg_pop = {s: seg_pop.loc[s].reindex(self.items).fillna(0).to_numpy(dtype=float)
                        for s in seg_pop.index}
        self.pop = pop.reindex(self.items).fillna(0).to_numpy(dtype=float)

    @property
    def segments(self) -> list[str]:
        return list(self.seg_pop)

    # ------------------------------------------------------------------ scoring
    def components(self, cart: list[str], segment: str | None = None):
        """Return (dict of normalised arrays over the item universe, best-rule index per item)."""
        cart_idx = [self.idx[c] for c in cart if c in self.idx]
        cart_set = set(cart)
        r = np.zeros(self.n)
        best_rule = {}
        seen = set()
        for ci in cart_idx:
            for k in self.by_item.get(ci, ()):
                if k in seen:
                    continue
                seen.add(k)
                if self.ant_sets[k] <= cart_set:
                    j = self.cons_idx[k]
                    if self.rule_score[k] > r[j]:
                        r[j] = self.rule_score[k]
                        best_rule[j] = k
        cf = np.zeros(self.n)
        for ci in cart_idx:
            if ci in self.nb:
                cols, sims = self.nb[ci]
                cf[cols] += sims
        seg = self.seg_pop.get(segment, np.zeros(self.n)).copy() if segment else np.zeros(self.n)
        comps = {"rules": r, "cf": cf, "segment": seg, "popularity": self.pop.copy()}
        for name, arr in comps.items():
            arr[cart_idx] = 0.0
            m = arr.max()
            comps[name] = arr / m if m > 0 else arr
        return comps, best_rule

    def recommend(self, cart: list[str], segment: str | None = None, k: int = 10,
                  weights: dict[str, float] | None = None, method: str = "hybrid") -> pd.DataFrame:
        from .config import DEFAULT_WEIGHTS
        w = METHOD_WEIGHTS.get(method) or (weights or DEFAULT_WEIGHTS)
        comps, best_rule = self.components(cart, segment)
        score = sum(w.get(c, 0.0) * comps[c] for c in COMPONENTS)
        cart_idx = [self.idx[c] for c in cart if c in self.idx]
        score[cart_idx] = -1.0
        top = np.argsort(-score, kind="stable")[:k]
        rows = []
        for rank, j in enumerate(top, 1):
            code = self.items[j]
            if score[j] <= 0:
                break
            rows.append({
                "rank": rank, "stock_code": code, "description": self.desc.get(code, code),
                "score": float(score[j]),
                **{f"{c}_signal": float(comps[c][j]) for c in COMPONENTS},
                "why": self._explain(j, cart, best_rule, comps),
            })
        return pd.DataFrame(rows)

    def _explain(self, j: int, cart: list[str], best_rule: dict, comps: dict) -> str:
        parts = []
        if j in best_rule:
            k = best_rule[j]
            ants = " + ".join(self.desc.get(a, a) for a in sorted(self.ant_sets[k]))
            parts.append(f"{ants} → bought together in {self.rule_conf[k]:.0%} of baskets "
                         f"(lift {self.rule_lift[k]:.1f}×)")
        if comps["cf"][j] > 0:
            best, best_sim = None, 0.0
            for c in cart:
                ci = self.idx.get(c)
                if ci in self.nb:
                    cols, sims = self.nb[ci]
                    hit = np.where(cols == j)[0]
                    if len(hit) and sims[hit[0]] > best_sim:
                        best, best_sim = c, sims[hit[0]]
            if best:
                parts.append(f"customers who buy {self.desc.get(best, best)} also buy it (similarity {best_sim:.2f})")
        if comps["segment"][j] > 0.5:
            parts.append("popular in this customer segment")
        if not parts and comps["popularity"][j] > 0:
            parts.append("best-seller")
        return "; ".join(parts)
