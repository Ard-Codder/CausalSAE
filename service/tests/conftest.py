import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
MAIN_ROOT = ROOT.parent

os.environ["DATABASE_URL"] = "sqlite://"
os.environ["MODEL_LOAD"] = "false"
os.environ["JWT_SECRET"] = "test-secret-not-for-prod-32bytes!!"
os.environ["CAUSALSAE_ROOT"] = str(MAIN_ROOT)
os.environ["ACTIVE_MODEL"] = "qwen"
os.environ["DEMO_USERNAME"] = "demo"
os.environ["DEMO_PASSWORD"] = "demo-pass"
os.environ["VIEWER_USERNAME"] = "viewer"
os.environ["VIEWER_PASSWORD"] = "viewer-pass"
os.environ["DEVICE"] = "cpu"

from app.config import get_settings

get_settings.cache_clear()

import app.db as dbmod
from app.main import create_app
from app.seed import run_seed


@pytest.fixture()
def client():
    dbmod.configure_engine(os.environ["DATABASE_URL"])
    dbmod.Base.metadata.drop_all(bind=dbmod.engine)
    dbmod.Base.metadata.create_all(bind=dbmod.engine)
    run_seed()
    app = create_app()
    with TestClient(app) as c:
        yield c
    dbmod.Base.metadata.drop_all(bind=dbmod.engine)
    dbmod.engine.dispose()


@pytest.fixture()
def admin_token(client: TestClient) -> str:
    r = client.post("/auth/login", json={"username": "demo", "password": "demo-pass"})
    assert r.status_code == 200
    return r.json()["access_token"]


@pytest.fixture()
def viewer_token(client: TestClient) -> str:
    r = client.post("/auth/login", json={"username": "viewer", "password": "viewer-pass"})
    assert r.status_code == 200
    return r.json()["access_token"]
