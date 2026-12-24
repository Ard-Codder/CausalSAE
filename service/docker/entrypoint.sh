#!/bin/sh
set -eu
uv run --frozen --no-dev alembic upgrade head
uv run --frozen --no-dev python -m app.seed
exec uv run --frozen --no-dev uvicorn app.main:app --host 0.0.0.0 --port 8000
