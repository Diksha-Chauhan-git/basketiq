"""API tests: run with `pytest -q` (needs requirements-pipeline.txt)."""
import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_and_frontend(client):
    assert client.get("/api/health").json()["status"] == "ok"
    r = client.get("/")
    assert r.status_code == 200 and "BasketIQ" in r.text


def test_recommend_flow(client):
    meta = client.get("/api/meta").json()
    cart = [p["code"] for p in client.get("/api/example-cart").json()]
    r = client.post("/api/recommend", json={"cart": cart, "segment": meta["segments"][0], "k": 5})
    assert r.status_code == 200
    recs = r.json()["recommendations"]
    assert 0 < len(recs) <= 5
    assert not set(cart) & {x["stock_code"] for x in recs}          # never recommend what's in the cart
    assert all(recs[i]["score"] >= recs[i + 1]["score"] for i in range(len(recs) - 1))


def test_validation_errors(client):
    assert client.post("/api/recommend", json={"cart": ["NOPE"]}).status_code == 422
    assert client.post("/api/recommend", json={"k": 999}).status_code == 422
    assert client.post("/api/recommend", json={"segment": "zzz"}).status_code == 422
    assert client.get("/api/segments/zzz/top-products").status_code == 404


def test_empty_cart_falls_back_to_popularity(client):
    assert client.post("/api/recommend", json={"cart": [], "k": 3}).json()["method"] == "popularity"


def test_read_endpoints(client):
    for path in ["/api/rules?min_lift=2", "/api/segments", "/api/evaluation", "/api/impact", "/api/eda",
                 "/api/products?q=a"]:
        assert client.get(path).status_code == 200, path


def test_default_weights_are_tuned_and_weights_validated(client):
    best = client.get("/api/evaluation").json()["best_weights"]
    cart = [p["code"] for p in client.get("/api/example-cart").json()]
    assert client.post("/api/recommend", json={"cart": cart}).json()["weights"] == best
    assert client.post("/api/recommend", json={"cart": cart, "weights": {"rules": -1}}).status_code == 422
    assert client.post("/api/recommend", json={"cart": cart, "weights": {"bogus": 1}}).status_code == 422


def test_rules_variant_filter(client):
    a = client.get("/api/rules?min_lift=2&exclude_variants=false").json()["total"]
    b = client.get("/api/rules?min_lift=2").json()["total"]
    assert b <= a
