"""RFM customer segmentation with K-means, PCA visualisation and segment popularity."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config as C


def compute_rfm(df: pd.DataFrame, snapshot: pd.Timestamp | None = None) -> pd.DataFrame:
    d = df.dropna(subset=["customer_id"])
    snapshot = snapshot or (d["invoice_date"].max().normalize() + pd.Timedelta(days=1))
    g = d.groupby("customer_id")
    rfm = pd.DataFrame({
        "recency": (snapshot - g["invoice_date"].max()).dt.days.astype(int),
        "frequency": g["invoice"].nunique(),
        "monetary": g["revenue"].sum(),
        "n_products": g["stock_code"].nunique(),
    })
    rfm.index = rfm.index.astype(int)
    return rfm


def _name_clusters(centroids: np.ndarray) -> list[str]:
    names, used = [], {}
    for zr, zf, zm in centroids:                      # z-scores of log R, F, M
        if zf > 0.5 and zm > 0.5 and zr < 0.3:
            n = "Champions"
        elif zr > 0.5 and zf < 0.2:
            n = "Lapsed"
        elif zf > 0:
            n = "Loyal"
        elif zr < 0:
            n = "Recent / Promising"
        else:
            n = "At Risk"
        used[n] = used.get(n, 0) + 1
        names.append(n if used[n] == 1 else f"{n} {['', 'II', 'III', 'IV'][min(used[n] - 1, 3)]}")
    return names


def fit_segments(rfm: pd.DataFrame, seed: int = C.SEED) -> dict:
    """K-means on standardised log(R,F,M); k chosen by silhouette over C.K_RANGE."""
    X = np.log1p(rfm[["recency", "frequency", "monetary"]].to_numpy(dtype=float))
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)

    diag = []
    best = (-1.0, None, None)
    for k in C.K_RANGE:
        if k >= len(Z):
            break
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
        sil = float(silhouette_score(Z, km.labels_, sample_size=min(5000, len(Z)), random_state=seed))
        diag.append({"k": k, "inertia": float(km.inertia_), "silhouette": sil})
        if sil > best[0]:
            best = (sil, k, km)
    _, k, km = best
    names = _name_clusters(km.cluster_centers_)
    labels = pd.Series([names[i] for i in km.labels_], index=rfm.index, name="segment")

    pca = PCA(n_components=2, random_state=seed).fit(Z)
    coords = pca.transform(Z)
    cust = rfm.copy()
    cust["segment"] = labels
    cust["pc1"], cust["pc2"] = coords[:, 0], coords[:, 1]

    prof = cust.groupby("segment").agg(
        customers=("recency", "size"), avg_recency_days=("recency", "mean"),
        avg_orders=("frequency", "mean"), avg_revenue=("monetary", "mean"),
        total_revenue=("monetary", "sum"), avg_distinct_products=("n_products", "mean"))
    prof["customer_share"] = prof["customers"] / prof["customers"].sum()
    prof["revenue_share"] = prof["total_revenue"] / prof["total_revenue"].sum()
    prof = prof.sort_values("total_revenue", ascending=False).reset_index()

    groups = [g["monetary"].to_numpy() for _, g in cust.groupby("segment") if len(g) > 1]
    kw = kruskal(*groups) if len(groups) > 1 else None
    return {
        "customers": cust, "profile": prof, "diagnostics": pd.DataFrame(diag),
        "k": int(k), "silhouette": float(best[0]),
        "pca_explained": [float(x) for x in pca.explained_variance_ratio_],
        "kruskal": {"H": float(kw.statistic), "p": float(kw.pvalue)} if kw else None,
    }


def segment_popularity(df: pd.DataFrame, items: list[str], labels: pd.Series) -> pd.DataFrame:
    """Share of customers in each segment who bought each product (segment x item)."""
    d = df.dropna(subset=["customer_id"])
    d = d[d["stock_code"].isin(set(items))][["customer_id", "stock_code"]].drop_duplicates()
    d["customer_id"] = d["customer_id"].astype(int)
    d["segment"] = d["customer_id"].map(labels)
    d = d.dropna(subset=["segment"])
    counts = d.groupby(["segment", "stock_code"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=items, fill_value=0)
    sizes = labels.value_counts()
    return counts.div(sizes.reindex(counts.index), axis=0)
