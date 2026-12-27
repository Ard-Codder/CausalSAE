from fastapi import APIRouter, Depends

from app.config import Settings, get_settings
from app.deps import get_hub
from app.ml.runtime import ModelHub, cache_ready
from app.profiles import PROFILES
from app.schemas import ModelListResponse, ModelProfileOut

router = APIRouter(tags=["models"])


@router.get(
    "/models",
    response_model=ModelListResponse,
    summary="Карточка модели Qwen",
    description=(
        "Возвращает единственный профиль qwen: имя модели, SAE, слои 6/12/18 и готовность кэша. "
        "Переключать модель не нужно, сервис всегда работает на Qwen3.5-2B-Base."
    ),
)
def list_models(
    hub: ModelHub = Depends(get_hub),
    settings: Settings = Depends(get_settings),
) -> ModelListResponse:
    items = [
        ModelProfileOut(
            id=profile.id,
            model_name=profile.model_name,
            sae_release=profile.sae_release,
            layers=list(profile.layers),
            cache_name=profile.cache_name,
            description=profile.description,
            active=profile.id == hub.profile.id,
            cache_ready=cache_ready(settings, profile.cache_name),
        )
        for profile in PROFILES.values()
    ]
    return ModelListResponse(active=hub.profile.id, items=items)
