from pathlib import Path

import jwt
import pytest
from app.config import Settings, get_settings
from app.seed import run_seed
from fastapi.testclient import TestClient
from pydantic import ValidationError


def test_required_secrets(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    for name in ("JWT_SECRET", "DEMO_PASSWORD", "VIEWER_PASSWORD"):
        monkeypatch.delenv(name)
    with pytest.raises(ValidationError) as exc:
        Settings()
    assert {err["loc"][0] for err in exc.value.errors()} == {"jwt_secret", "demo_password", "viewer_password"}


def test_password_rotation(client: TestClient):
    settings = get_settings()
    updated = settings.model_copy(update={"demo_password": "updated-admin", "viewer_password": "updated-viewer"})
    run_seed(updated)
    for username, previous, current in [
        (settings.demo_username, settings.demo_password, updated.demo_password),
        (settings.viewer_username, settings.viewer_password, updated.viewer_password),
    ]:
        old = client.post("/auth/login", json={"username": username, "password": previous})
        new = client.post("/auth/login", json={"username": username, "password": current})
        assert old.status_code == 401
        assert new.status_code == 200


def test_steer_permissions_and_parameters(client: TestClient, viewer_token: str, admin_token: str):
    payload = {"concept": "amazon", "prompt": "Review a phone.", "layer": 6, "strength": 0}
    viewer = {"Authorization": f"Bearer {viewer_token}"}
    admin = {"Authorization": f"Bearer {admin_token}"}
    before = client.get("/experiments").json()["total"]
    for path, body in [("/steer", payload), ("/experiments", dict(payload, kind="steer"))]:
        assert client.post(path, json=body).status_code == 401
        assert client.post(path, json=body, headers=viewer).status_code == 403
        assert client.post(path, json=dict(body, layer=0), headers=admin).status_code == 422
    assert client.get("/experiments").json()["total"] == before

    for path, body, status in [("/steer", payload, 200), ("/experiments", dict(payload, kind="steer"), 201)]:
        response = client.post(path, json=body, headers=admin)
        assert response.status_code == status
        result = response.json()
        assert result["layer"] == 6
        assert result["strength"] == 0
        saved = client.get(f"/experiments/{result['experiment_id']}").json()
        assert saved["user_id"] is not None


def test_token_requires_expiry(client: TestClient, admin_token: str):
    settings = get_settings()
    claims = jwt.decode(admin_token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
    del claims["exp"]
    token = jwt.encode(claims, settings.jwt_secret, algorithm=settings.jwt_algorithm)
    response = client.delete("/experiments/1", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 401
