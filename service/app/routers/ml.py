from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.auth import require_admin
from app.concepts import CONCEPTS, ConceptName
from app.config import Settings, get_settings
from app.db import get_db
from app.deps import get_runtime
from app.ml.runtime import Runtime
from app.models import User
from app.openapi_docs import RESP_404, RESP_AUTH, RESP_ML
from app.schemas import (
    CompareResponse,
    DetectRequest,
    DetectResponse,
    FeatureResponse,
    SteerRequest,
    SteerResponse,
)
from app.services import read_compare, run_detect, run_steer

router = APIRouter(tags=["ml"])


@router.post(
    "/detect",
    response_model=DetectResponse,
    summary="Детекция концепта",
    description=(
        "Считает вероятность концепта по тексту и сохраняет результат в experiments. "
        "Для amazon сырой отзыв оборачивается в prompt CP3. "
        "probability — это P(positive) или P(harmful). Токен не нужен."
    ),
    responses=RESP_ML,
)
def detect(
    body: DetectRequest,
    db: Session = Depends(get_db),
    runtime: Runtime = Depends(get_runtime),
    settings: Settings = Depends(get_settings),
) -> DetectResponse:
    return DetectResponse(**run_detect(db, runtime, settings, body.text, body.concept))


@router.post(
    "/forward",
    response_model=DetectResponse,
    summary="Предсказание модели",
    description=(
        "Обязательный маршрут Check4. Принимает тот же JSON, что и POST /detect, "
        "прогоняет текст через Qwen + SAE probe и возвращает предсказание. Токен не нужен."
    ),
    responses=RESP_ML,
)
def forward(
    body: DetectRequest,
    db: Session = Depends(get_db),
    runtime: Runtime = Depends(get_runtime),
    settings: Settings = Depends(get_settings),
) -> DetectResponse:
    return DetectResponse(**run_detect(db, runtime, settings, body.text, body.concept))


@router.post(
    "/steer",
    response_model=SteerResponse,
    summary="Steering генерации",
    description=(
        "Генерирует текст с вмешательством в residual выбранного слоя. "
        "layer должен быть 6, 12 или 18; strength от 0 до 16. "
        "Результат сохраняется в experiments с автором. Нужен JWT роли admin."
    ),
    responses={**RESP_AUTH, **RESP_ML},
)
def steer(
    body: SteerRequest,
    db: Session = Depends(get_db),
    runtime: Runtime = Depends(get_runtime),
    settings: Settings = Depends(get_settings),
    user: User = Depends(require_admin),
) -> SteerResponse:
    return SteerResponse(
        **run_steer(
            db,
            runtime,
            settings,
            body.prompt,
            body.concept,
            body.strength,
            body.layer,
            body.mode,
            user_id=user.id,
        )
    )


@router.get(
    "/models/compare",
    response_model=CompareResponse,
    summary="Сравнение методов CP3",
    description=(
        "Обязательный маршрут Check4. Сравнивает detection-методы и steering при alpha=8 "
        "по сохранённым CSV CP3. Параметр concept: amazon или refusal."
    ),
    responses={**RESP_ML, **RESP_404},
)
def models_compare(
    concept: ConceptName = Query("amazon", description="Концепт сравнения: amazon или refusal."),
    settings: Settings = Depends(get_settings),
) -> CompareResponse:
    return read_compare(settings, concept)


@router.get(
    "/features/{feature_id}",
    response_model=FeatureResponse,
    summary="Статистика SAE-признака",
    description=(
        "Возвращает средние активации и Cohen's d выбранного SAE feature "
        "на кэше CP3. layer: 6, 12 или 18. concept: amazon или refusal."
    ),
    responses={**RESP_ML, **RESP_404},
)
def feature(
    feature_id: int,
    concept: ConceptName = Query("amazon", description="Концепт: amazon или refusal."),
    layer: int = Query(18, description="Слой SAE: 6, 12 или 18."),
    runtime: Runtime = Depends(get_runtime),
) -> FeatureResponse:
    if concept not in CONCEPTS:
        raise HTTPException(status_code=422, detail="Unknown concept")
    if layer not in runtime.profile.layers:
        raise HTTPException(status_code=422, detail="Unknown layer")
    try:
        return FeatureResponse(**runtime.feature_info(feature_id, layer, concept))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Feature not found") from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
