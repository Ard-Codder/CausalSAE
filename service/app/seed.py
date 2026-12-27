import json
from pathlib import Path

import pandas as pd
from sqlalchemy.orm import Session

from app.auth import hash_password, verify_password
from app.config import Settings, get_settings
from app.db import SessionLocal
from app.models import Experiment, User
from app.repositories import get_user_by_username


def ensure_users(db: Session, settings: Settings) -> None:
    specs = [
        (settings.demo_username, settings.demo_password, "admin"),
        (settings.viewer_username, settings.viewer_password, "viewer"),
    ]
    for username, password, role in specs:
        user = get_user_by_username(db, username)
        if user is None:
            db.add(User(username=username, password_hash=hash_password(password), role=role))
        else:
            user.role = role
            if not verify_password(password, user.password_hash):
                user.password_hash = hash_password(password)
    db.commit()


def seed_cp3_history(db: Session, settings: Settings) -> int:
    existing = db.query(Experiment).filter(Experiment.kind == "cp3_steer").count()
    if existing:
        return 0
    path = Path(settings.reports_dir) / "cp3_steering.csv"
    if not path.exists():
        return 0
    df = pd.read_csv(path)
    n = 0
    for rec in df.to_dict(orient="records"):
        db.add(
            Experiment(
                kind="cp3_steer",
                concept=str(rec["set"]),
                dataset=str(rec["set"]),
                dataset_version="cp3",
                status="done",
                model_name="Qwen/Qwen3.5-2B-Base",
                input_json=json.dumps(
                    {
                        "set": rec["set"],
                        "layer": int(rec["layer"]),
                        "method": rec["method"],
                        "alpha": float(rec["alpha"]),
                    },
                    ensure_ascii=False,
                ),
                output_json=json.dumps(
                    {
                        "mean_score": float(rec["mean_score"]),
                        "mean_rep": float(rec["mean_rep"]),
                        "mean_ttr": float(rec["mean_ttr"]),
                        "mean_len": float(rec.get("mean_len", 0.0)),
                    },
                    ensure_ascii=False,
                ),
            )
        )
        n += 1
    db.commit()
    return n


def run_seed(settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    db = SessionLocal()
    try:
        ensure_users(db, settings)
        seed_cp3_history(db, settings)
    finally:
        db.close()


if __name__ == "__main__":
    run_seed()
