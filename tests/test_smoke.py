"""Fast smoke tests: run with `pytest -q` (needs requirements-pipeline.txt)."""
import numpy as np
import pandas as pd

from basketiq.data import clean_transactions, standardize
from basketiq.recommend import Recommender
from basketiq.rules import _bh_fdr
from basketiq.synth import generate


def test_cleaning_removes_bad_rows():
    df, log = clean_transactions(standardize(generate(n_customers=200, n_invoices=1500)))
    assert (df["quantity"] > 0).all() and (df["price"] > 0).all()
    assert not df["invoice"].str.startswith("C").any()
    assert "POST" not in set(df["stock_code"])
    assert log[-1]["rows_after"] == len(df)


def test_bh_fdr_monotone_and_bounded():
    q = _bh_fdr(np.array([0.001, 0.01, 0.02, 0.5, 0.9]))
    assert ((q >= 0) & (q <= 1)).all()
    assert (np.diff(q[np.argsort([0.001, 0.01, 0.02, 0.5, 0.9])]) >= -1e-12).all()


def test_recommender_excludes_cart_and_ranks():
    items = ["A", "B", "C", "D"]
    rules = pd.DataFrame([{"antecedents": "A", "consequent": "B", "confidence": 0.6, "lift": 5.0,
                           "score": 0.6 * np.log2(6)}])
    nb = pd.DataFrame({"item": ["A", "A"], "neighbor": ["C", "B"], "sim": [0.2, 0.5]})
    seg_pop = pd.DataFrame([[0.1, 0.1, 0.1, 0.1]], index=pd.Index(["S"], name="segment"), columns=items)
    pop = pd.Series([0.4, 0.3, 0.2, 0.1], index=items)
    rec = Recommender(items, rules, nb, seg_pop, pop, {c: c for c in items})
    out = rec.recommend(["A"], "S", k=3)
    assert "A" not in out["stock_code"].tolist()
    assert out.iloc[0]["stock_code"] == "B"
