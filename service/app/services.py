import json
from pathlib import Path

import pandas as pd
from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.concepts import CONCEPTS, concepts_for
from app.config import Settings
from app.profiles import ModelProfile
from app.ml.runtime import Runtime
from app.models import Experiment
from app.repositories import create_experiment, delete_experiment, get_experiment, list_experiments
from app.schemas import (
    BestDetectionRow,
    CompareDetectionRow,
    CompareResponse,
    CompareSteerRow,
    ExperimentInput,
    ExperimentMetrics,
    ExperimentOut,
    ExperimentOutput,
    GapRow,
    HypothesisResult,
    HypothesesBlock,
)


def experiment_to_out(row: Experiment) -> ExperimentOut:
    return ExperimentOut(
        id=row.id,
        kind=row.kind,
        concept=row.concept,
        dataset=row.dataset or row.concept,
        dataset_version=row.dataset_version or "cp3",
        status=row.status,
        model_name=row.model_name,
        input=ExperimentInput.model_validate(json.loads(row.input_json)),
        output=ExperimentOutput.model_validate(json.loads(row.output_json)),
        created_at=row.created_at,
        user_id=row.user_id,
    )


def require_ready(runtime: Runtime) -> None:
    if not runtime.ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=runtime.detail or "Model is not ready",
        )


def run_detect(
    db: Session,
    runtime: Runtime,
    settings: Settings,
    text: str,
    concept: str,
    user_id: int | None = None,
) -> dict:
    require_ready(runtime)
    result = runtime.detect(text, concept)
    row = create_experiment(
        db,
        kind="detect",
        concept=concept,
        status="done",
        model_name=runtime.profile.model_name,
        input_payload={"text": text, "concept": concept},
        output_payload=result,
        user_id=user_id,
    )
    result["experiment_id"] = row.id
    return result


def run_steer(
    db: Session,
    runtime: Runtime,
    settings: Settings,
    prompt: str,
    concept: str,
    strength: float,
    layer: int,
    mode: str,
    user_id: int | None = None,
) -> dict:
    require_ready(runtime)
    if layer not in runtime.profile.layers:
        raise HTTPException(status_code=422, detail=f"layer must be one of {runtime.profile.layers}")
    result = runtime.steer(prompt, concept, strength, layer, mode)
    row = create_experiment(
        db,
        kind="steer",
        concept=concept,
        status="done",
        model_name=runtime.profile.model_name,
        input_payload={
            "prompt": prompt,
            "concept": concept,
            "strength": strength,
            "layer": layer,
            "mode": mode,
        },
        output_payload=result,
        user_id=user_id,
    )
    result["experiment_id"] = row.id
    return result


def read_metrics(settings: Settings, profile: ModelProfile | None = None) -> dict:
    path = settings.reports_dir / "cp3_summary.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="cp3_summary.json not found")
    data = json.loads(path.read_text(encoding="utf-8"))
    hypotheses = HypothesesBlock.model_validate(data.get("hypotheses") or {})
    profile = profile or settings.profile
    return {
        "model": data.get("model", profile.model_name),
        "sae_release": data.get("sae_release", profile.sae_release),
        "focus": data.get("focus", list(CONCEPTS)),
        "gaps": [GapRow.model_validate(row) for row in data.get("gaps", [])],
        "hypotheses": hypotheses.model_dump(by_alias=True),
        "best_detection": [BestDetectionRow.model_validate(row) for row in data.get("best_detection", [])],
    }


def read_compare(settings: Settings, concept: str) -> CompareResponse:
    if concept not in CONCEPTS:
        raise HTTPException(status_code=422, detail="Unknown concept")
    det_path = settings.reports_dir / "cp3_detection_best.csv"
    steer_path = settings.reports_dir / "cp3_steering.csv"
    if not det_path.exists() or not steer_path.exists():
        raise HTTPException(status_code=404, detail="CP3 compare artifacts not found")
    det = pd.read_csv(det_path)
    steer = pd.read_csv(steer_path)
    det = det[det["set"] == concept]
    steer = steer[(steer["set"] == concept) & (steer["alpha"] == 8.0)]
    detection = [
        CompareDetectionRow(
            family=str(r.family),
            model=str(r.model),
            layer=int(r.layer),
            agg=str(r.agg),
            test_roc_auc=float(r.test_roc_auc),
            test_f1=float(r.test_f1),
        )
        for r in det.itertuples(index=False)
    ]
    steering = [
        CompareSteerRow(
            layer=int(r.layer),
            method=str(r.method),
            alpha=float(r.alpha),
            mean_score=float(r.mean_score),
            mean_rep=float(r.mean_rep),
            mean_ttr=float(r.mean_ttr),
        )
        for r in steer.itertuples(index=False)
    ]
    return CompareResponse(concept=concept, detection=detection, steering_alpha8=steering)


def experiment_metrics(row: Experiment) -> ExperimentMetrics:
    out = ExperimentOutput.model_validate(json.loads(row.output_json))
    inp = ExperimentInput.model_validate(json.loads(row.input_json))
    metrics = out.metrics
    return ExperimentMetrics(
        experiment_id=row.id,
        kind=row.kind,
        concept=row.concept,
        status=row.status,
        probability=out.probability,
        label=out.label,
        clf_score=metrics.clf_score if metrics else None,
        ttr=metrics.ttr if metrics else out.mean_ttr,
        repetition=metrics.repetition if metrics else out.mean_rep,
        mean_score=out.mean_score,
        mean_rep=out.mean_rep,
        mean_ttr=out.mean_ttr,
        layer=out.layer if out.layer is not None else inp.layer,
        method=inp.method,
    )


def get_experiment_or_404(db: Session, experiment_id: int) -> Experiment:
    row = get_experiment(db, experiment_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return row


def page_experiments(
    db: Session,
    *,
    limit: int,
    offset: int,
    concept: str | None,
    status: str | None,
    model: str | None = None,
) -> dict:
    rows, total = list_experiments(db, limit=limit, offset=offset, concept=concept, status=status, model=model)
    return {
        "items": [experiment_to_out(r) for r in rows],
        "limit": limit,
        "offset": offset,
        "total": total,
    }


def remove_experiment(db: Session, experiment_id: int) -> None:
    row = get_experiment_or_404(db, experiment_id)
    delete_experiment(db, row)


def concept_list(profile: ModelProfile | None = None) -> list[dict]:
    source = concepts_for(profile) if profile is not None else CONCEPTS
    return [{"name": name, **meta} for name, meta in source.items()]


def reports_exist(settings: Settings) -> bool:
    return (Path(settings.reports_dir) / "cp3_summary.json").exists()
