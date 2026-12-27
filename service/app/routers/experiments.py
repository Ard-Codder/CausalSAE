from typing import Annotated

from fastapi import APIRouter, Body, Depends, Query, Response, status
from sqlalchemy.orm import Session

from app.auth import require_admin
from app.config import Settings, get_settings
from app.db import get_db
from app.deps import get_runtime
from app.ml.runtime import Runtime
from app.models import User
from app.openapi_docs import RESP_404, RESP_422, RESP_AUTH, RESP_ML
from app.schemas import (
    DetectResponse,
    ExperimentCreate,
    ExperimentList,
    ExperimentMetrics,
    ExperimentOut,
    SteerResponse,
)
from app.services import (
    experiment_metrics,
    experiment_to_out,
    get_experiment_or_404,
    page_experiments,
    remove_experiment,
    run_detect,
    run_steer,
)

router = APIRouter(prefix="/experiments", tags=["experiments"])


@router.get(
    "",
    response_model=ExperimentList,
    summary="Список экспериментов",
    description=(
        "История detect/steer и seed-строк CP3. Сначала применяется фильтр "
        "concept/status/model, затем пагинация. Сортировка по id. "
        "В каждой записи есть dataset и dataset_version. Токен не нужен."
    ),
    responses=RESP_422,
)
def list_experiments_route(
    limit: int = Query(20, ge=1, le=200, description="Размер страницы, от 1 до 200."),
    offset: int = Query(0, ge=0, description="Смещение, не меньше 0."),
    concept: str | None = Query(None, description="Фильтр по концепту: amazon или refusal."),
    status_filter: str | None = Query(None, alias="status", description="Фильтр по статусу, обычно done."),
    model: str | None = Query(None, description="Фильтр по имени модели, например Qwen/Qwen3.5-2B-Base."),
    db: Session = Depends(get_db),
) -> ExperimentList:
    return ExperimentList(
        **page_experiments(db, limit=limit, offset=offset, concept=concept, status=status_filter, model=model)
    )


@router.post(
    "",
    response_model=DetectResponse | SteerResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Запустить эксперимент",
    description=(
        "Обязательный маршрут Check4. Нужен JWT роли admin. "
        "kind=detect требует text, kind=steer требует prompt, strength и layer. "
        "Успешный ответ 201, результат сразу виден в GET /experiments/{id}."
    ),
    responses={**RESP_AUTH, **RESP_ML},
)
def create_experiment_route(
    body: Annotated[ExperimentCreate, Body(discriminator="kind")],
    db: Session = Depends(get_db),
    runtime: Runtime = Depends(get_runtime),
    settings: Settings = Depends(get_settings),
    user: User = Depends(require_admin),
) -> DetectResponse | SteerResponse:
    if body.kind == "detect":
        return DetectResponse(
            **run_detect(db, runtime, settings, body.text, body.concept, user_id=user.id)
        )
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
    "/{experiment_id}/metrics",
    response_model=ExperimentMetrics,
    summary="Метрики эксперимента",
    description=(
        "Обязательный маршрут Check4. Для detect возвращает probability и label, "
        "для steer — clf_score/TTR/repetition, для seed CP3 — mean_score/mean_rep/mean_ttr."
    ),
    responses={**RESP_404, **RESP_422},
)
def get_experiment_metrics_route(experiment_id: int, db: Session = Depends(get_db)) -> ExperimentMetrics:
    return experiment_metrics(get_experiment_or_404(db, experiment_id))


@router.get(
    "/{experiment_id}",
    response_model=ExperimentOut,
    summary="Карточка эксперимента",
    description="Возвращает параметры, dataset, dataset_version, статус и полный input/output записи.",
    responses={**RESP_404, **RESP_422},
)
def get_experiment_route(experiment_id: int, db: Session = Depends(get_db)) -> ExperimentOut:
    return experiment_to_out(get_experiment_or_404(db, experiment_id))


@router.delete(
    "/{experiment_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Удалить эксперимент",
    description=(
        "Защищённая операция Check4. Нужен JWT роли admin. "
        "Без токена 401, viewer получает 403, отсутствующая запись — 404. "
        "После 204 запись больше не читается даже после перезапуска."
    ),
    responses={**RESP_AUTH, **RESP_404, **RESP_422},
)
def delete_experiment_route(
    experiment_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_admin),
) -> Response:
    remove_experiment(db, experiment_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
