"""Item-based collaborative filtering on the customer x product purchase matrix."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from . import config as C


def item_neighbors(df: pd.DataFrame, items: list[str], top_n: int = C.CF_NEIGHBORS) -> pd.DataFrame:
    """Cosine similarity between products based on WHICH CUSTOMERS bought them.

    Complements association rules (same-basket co-occurrence) with a customer-level
    signal (products bought by the same people over time). Returns a long table of
    the top-N neighbours per item: columns item, neighbor, sim.
    """
    d = df.dropna(subset=["customer_id"])
    d = d[d["stock_code"].isin(set(items))][["customer_id", "stock_code"]].drop_duplicates()
    if d.empty:
        return pd.DataFrame(columns=["item", "neighbor", "sim"])
    cust_codes, cust_index = pd.factorize(d["customer_id"])
    item_idx = {c: i for i, c in enumerate(items)}
    cols = d["stock_code"].map(item_idx).to_numpy()
    M = sparse.csr_matrix((np.ones(len(d), dtype=np.float32), (cust_codes, cols)),
                          shape=(len(cust_index), len(items)))
    co = (M.T @ M).toarray().astype(np.float32)
    norm = np.sqrt(np.diag(co))
    norm[norm == 0] = 1.0
    sim = co / norm[:, None] / norm[None, :]
    np.fill_diagonal(sim, 0.0)

    top = min(top_n, len(items) - 1)
    nb_idx = np.argpartition(-sim, top, axis=1)[:, :top]
    rows = []
    for i in range(len(items)):
        s = sim[i, nb_idx[i]]
        mask = s > 0
        for j, v in zip(nb_idx[i][mask], s[mask]):
            rows.append((items[i], items[j], float(v)))
    return pd.DataFrame(rows, columns=["item", "neighbor", "sim"])
