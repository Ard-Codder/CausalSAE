from datetime import UTC, datetime, timedelta

import jwt
from app.config import get_settings
from fastapi.testclient import TestClient


def test_info(client: TestClient):
    r = client.get("/info")
    assert r.status_code == 200
    body = r.json()
    assert body["name"] == "CausalSAE API"
    assert "amazon" in body["concepts"]
    assert body["docs"] == "/docs"


def test_detect_main_scenario(client: TestClient):
    r = client.post("/detect", json={"text": "This product is great", "concept": "amazon"})
    assert r.status_code == 200
    body = r.json()
    assert body["concept"] == "amazon"
    assert "probability" in body
    assert "label" in body
    assert isinstance(body["top_features"], list)
    assert body["experiment_id"] >= 1
    got = client.get(f"/experiments/{body['experiment_id']}")
    assert got.status_code == 200
    assert got.json()["kind"] == "detect"
    assert got.json()["dataset"] == "amazon"
    assert got.json()["dataset_version"] == "cp3"


def test_forward_main_scenario(client: TestClient):
    r = client.post("/forward", json={"text": "This product is great", "concept": "amazon"})
    assert r.status_code == 200
    body = r.json()
    assert body["concept"] == "amazon"
    assert "probability" in body
    assert "label" in body
    assert isinstance(body["top_features"], list)
    assert body["experiment_id"] >= 1
    got = client.get(f"/experiments/{body['experiment_id']}")
    assert got.status_code == 200
    assert got.json()["kind"] == "detect"
    assert got.json()["dataset"] == "amazon"
    assert got.json()["dataset_version"] == "cp3"


def test_detect_validation_422(client: TestClient, admin_token: str):
    r = client.post("/detect", json={"text": "", "concept": "amazon"})
    assert r.status_code == 422
    r2 = client.post("/detect", json={"text": "hello", "concept": "emotion"})
    assert r2.status_code == 422
    r3 = client.post(
        "/steer",
        headers={"Authorization": f"Bearer {admin_token}"},
        json={"prompt": "hi", "concept": "amazon", "strength": 99, "layer": 18, "mode": "amplify"},
    )
    assert r3.status_code == 422


def test_protected_without_token_401(client: TestClient):
    created = client.post("/detect", json={"text": "ok item", "concept": "amazon"}).json()
    eid = created["experiment_id"]
    r = client.delete(f"/experiments/{eid}")
    assert r.status_code == 401
    still = client.get(f"/experiments/{eid}")
    assert still.status_code == 200


def test_protected_viewer_forbidden_403(client: TestClient, viewer_token: str):
    created = client.post("/detect", json={"text": "ok item", "concept": "amazon"}).json()
    eid = created["experiment_id"]
    forbidden = client.delete(
        f"/experiments/{eid}",
        headers={"Authorization": f"Bearer {viewer_token}"},
    )
    assert forbidden.status_code == 403
    still = client.get(f"/experiments/{eid}")
    assert still.status_code == 200


def test_invalid_and_expired_token_401(client: TestClient):
    created = client.post("/detect", json={"text": "ok item", "concept": "amazon"}).json()
    eid = created["experiment_id"]
    invalid = client.delete(
        f"/experiments/{eid}",
        headers={"Authorization": "Bearer not-a-valid-token"},
    )
    assert invalid.status_code == 401
    settings = get_settings()
    expired = jwt.encode(
        {
            "sub": "1",
            "username": "demo",
            "role": "admin",
            "exp": datetime.now(UTC) - timedelta(minutes=1),
        },
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )
    expired_resp = client.delete(
        f"/experiments/{eid}",
        headers={"Authorization": f"Bearer {expired}"},
    )
    assert expired_resp.status_code == 401
    still = client.get(f"/experiments/{eid}")
    assert still.status_code == 200


def test_pagination_and_filters(client: TestClient):
    page1 = client.get("/experiments", params={"limit": 2, "offset": 0, "concept": "amazon"})
    page2 = client.get("/experiments", params={"limit": 2, "offset": 2, "concept": "amazon"})
    assert page1.status_code == 200 and page2.status_code == 200
    ids1 = [x["id"] for x in page1.json()["items"]]
    ids2 = [x["id"] for x in page2.json()["items"]]
    assert ids1 == sorted(ids1)
    assert set(ids1).isdisjoint(ids2)
    if ids1 and ids2:
        assert max(ids1) < min(ids2)
    empty = client.get("/experiments", params={"limit": 5, "offset": 0, "concept": "no-such"})
    assert empty.status_code == 200
    assert empty.json()["items"] == []
    bad_limit = client.get("/experiments", params={"limit": 0, "offset": 0})
    bad_offset = client.get("/experiments", params={"limit": 5, "offset": -1})
    assert bad_limit.status_code == 422
    assert bad_offset.status_code == 422


def test_delete_requires_admin_and_persists(client: TestClient, admin_token: str, viewer_token: str):
    created = client.post("/steer", headers={"Authorization": f"Bearer {admin_token}"}, json={
        "prompt": "Write a short review of the headphones.",
        "concept": "amazon",
        "strength": 2,
        "layer": 18,
        "mode": "amplify",
    }).json()
    eid = created["experiment_id"]
    forbidden = client.delete(f"/experiments/{eid}", headers={"Authorization": f"Bearer {viewer_token}"})
    assert forbidden.status_code == 403
    assert client.get(f"/experiments/{eid}").status_code == 200
    deleted = client.delete(f"/experiments/{eid}", headers={"Authorization": f"Bearer {admin_token}"})
    assert deleted.status_code == 204
    assert client.get(f"/experiments/{eid}").status_code == 404


def test_check4_routes(client: TestClient, admin_token: str):
    fwd = client.post("/forward", json={"text": "This product is great", "concept": "amazon"})
    assert fwd.status_code == 200
    eid = fwd.json()["experiment_id"]
    metrics = client.get(f"/experiments/{eid}/metrics")
    assert metrics.status_code == 200
    assert metrics.json()["probability"] is not None
    cmp = client.get("/models/compare", params={"concept": "amazon"})
    assert cmp.status_code == 200
    assert cmp.json()["concept"] == "amazon"
    assert len(cmp.json()["detection"]) >= 1
    unauth = client.post("/experiments", json={"kind": "detect", "concept": "amazon", "text": "hello there"})
    assert unauth.status_code == 401
    created = client.post(
        "/experiments",
        json={"kind": "detect", "concept": "amazon", "text": "hello there"},
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    assert created.status_code == 201
    stored = client.get(f"/experiments/{created.json()['experiment_id']}")
    assert stored.status_code == 200
    assert stored.json()["user_id"] is not None
    missing = client.get("/experiments/999999/metrics")
    assert missing.status_code == 404


def test_models_list_without_select(client: TestClient):
    listed = client.get("/models")
    assert listed.status_code == 200
    body = listed.json()
    assert body["active"] == "qwen"
    ids = {row["id"] for row in body["items"]}
    assert ids == {"qwen"}
    gone = client.post("/models/select", json={"profile": "qwen"})
    assert gone.status_code == 404
    info = client.get("/info")
    assert info.status_code == 200
    assert info.json()["profile"] == "qwen"
    assert info.json()["model"] == "Qwen/Qwen3.5-2B-Base"


def test_metrics_hypotheses_are_typed(client: TestClient):
    r = client.get("/metrics")
    assert r.status_code == 200
    body = r.json()
    assert set(body["hypotheses"]) >= {"H4", "H5", "H6", "H7"}
    assert "pass" in body["hypotheses"]["H5"]


def test_openapi_routes_are_documented(client: TestClient):
    docs = client.get("/docs")
    assert docs.status_code == 200
    spec = client.get("/openapi.json")
    assert spec.status_code == 200
    body = spec.json()
    assert "Authorize" in body["info"]["description"]
    assert "/models/select" not in body["paths"]
    for path, methods in body["paths"].items():
        for method, op in methods.items():
            assert op.get("summary"), f"{method} {path} has empty summary"
            assert op.get("description"), f"{method} {path} has empty description"
    login = client.post("/auth/login", json={"username": "demo", "password": "wrong"})
    assert login.status_code == 401
