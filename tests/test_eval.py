"""Unit tests for evaluation ranking / tie handling and the product-family key."""
import numpy as np

from basketiq.evaluate import _metrics, _ranks, _scores
from basketiq.recommend import family_key


def test_ties_count_against_the_method():
    s = np.array([[0.0, 0.0, 0.0, 0.0]])
    assert _ranks(s, np.array([2]))[0] == 4          # hidden item ties with all -> worst rank


def test_rank_and_metrics():
    s = np.array([[0.9, 0.5, 0.1], [0.1, 0.5, 0.9]])
    r = _ranks(s, np.array([1, 1]))
    assert r.tolist() == [2, 2]
    m = _metrics(r, 1)
    assert m["hit_rate"] == 0.0 and _metrics(r, 2)["hit_rate"] == 1.0


def test_cart_items_are_masked():
    arrs = {"comps": {c: np.ones((1, 3)) for c in ("rules", "cf", "segment", "popularity")},
            "cart_mask": np.array([[True, False, False]])}
    assert _scores(arrs, {"rules": 1.0})[0, 0] == -1.0


def test_family_key():
    assert family_key("REGENCY TEA PLATE PINK") == family_key("REGENCY TEA PLATE GREEN")
    assert family_key("RED MUG") == "RED MUG"
