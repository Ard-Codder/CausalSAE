from fastapi import APIRouter, Depends

from app.concepts import concepts_for
from app.config import Settings, get_settings
from app.deps import get_hub, get_runtime
from app.ml.runtime import ModelHub, Runtime
from app.openapi_docs import RESP_404
from app.schemas import ConceptInfo, HealthResponse, InfoResponse, MetricsResponse
from app.services import concept_list, read_metrics

router = APIRouter(tags=["info"])


@router.get(
    "/info",
    response_model=InfoResponse,
    summary="Описание сервиса",
    description=(
        "Обязательный маршрут Check4. Возвращает назначение API, модель Qwen, SAE, "
        "активный профиль и список концептов. Вызывайте без токена."
    ),
)
def info(hub: ModelHub = Depends(get_hub)) -> InfoResponse:
    profile = hub.profile
    return InfoResponse(
        name="CausalSAE API",
        version="0.2.0",
        description="Detection and steering for Qwen3.5-2B-Base with Qwen-Scope SAE.",
        model=profile.model_name,
        sae_release=profile.sae_release,
        profile=profile.id,
        concepts=list(concepts_for(profile)),
        docs="/docs",
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Готовность модели",
    description=(
        "Показывает, загружена ли Qwen. Пока model_ready=false, "
        "POST /detect, POST /forward и POST /steer вернут 503."
    ),
)
def health(hub: ModelHub = Depends(get_hub), runtime: Runtime = Depends(get_runtime)) -> HealthResponse:
    ready = runtime.ready and not hub.switching
    return HealthResponse(
        status="ok" if ready else "starting",
        model_ready=ready,
        device=runtime.device,
        profile=hub.profile.id,
        detail=runtime.detail,
    )


@router.get(
    "/concepts",
    response_model=list[ConceptInfo],
    summary="Список концептов",
    description="Возвращает amazon и refusal: метки классов, лучший слой SAE и краткое описание.",
)
def concepts(hub: ModelHub = Depends(get_hub)) -> list[ConceptInfo]:
    return [ConceptInfo(**row) for row in concept_list(hub.profile)]


@router.get(
    "/metrics",
    response_model=MetricsResponse,
    summary="Сохранённые метрики CP3",
    description=(
        "Читает reports/cp3_summary.json: gaps, гипотезы H4–H7 и лучшие detection-конфигурации. "
        "Обучение через API не запускается."
    ),
    responses=RESP_404,
)
def metrics(settings: Settings = Depends(get_settings), hub: ModelHub = Depends(get_hub)) -> MetricsResponse:
    return MetricsResponse(**read_metrics(settings, hub.profile))
