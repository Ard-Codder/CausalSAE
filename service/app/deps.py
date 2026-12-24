from fastapi import Request

from app.config import Settings, get_settings
from app.ml.runtime import ModelHub, Runtime


def get_hub(request: Request) -> ModelHub:
    return request.app.state.hub


def get_runtime(request: Request) -> Runtime:
    return request.app.state.hub.runtime


def get_app_settings() -> Settings:
    return get_settings()
