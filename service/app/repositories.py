import json

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Experiment, User


def get_user_by_username(db: Session, username: str) -> User | None:
    return db.scalar(select(User).where(User.username == username))


def create_experiment(
    db: Session,
    *,
    kind: str,
    concept: str,
    status: str,
    model_name: str,
    input_payload: dict,
    output_payload: dict,
    user_id: int | None = None,
) -> Experiment:
    row = Experiment(
        kind=kind,
        concept=concept,
        dataset=concept,
        dataset_version="cp3",
        status=status,
        model_name=model_name,
        input_json=json.dumps(input_payload, ensure_ascii=False),
        output_json=json.dumps(output_payload, ensure_ascii=False),
        user_id=user_id,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def get_experiment(db: Session, experiment_id: int) -> Experiment | None:
    return db.get(Experiment, experiment_id)


def list_experiments(
    db: Session,
    *,
    limit: int,
    offset: int,
    concept: str | None = None,
    status: str | None = None,
    model: str | None = None,
) -> tuple[list[Experiment], int]:
    filters = []
    if concept:
        filters.append(Experiment.concept == concept)
    if status:
        filters.append(Experiment.status == status)
    if model:
        filters.append(Experiment.model_name == model)
    count_q = select(func.count()).select_from(Experiment)
    list_q = select(Experiment)
    if filters:
        count_q = count_q.where(*filters)
        list_q = list_q.where(*filters)
    total = int(db.scalar(count_q) or 0)
    rows = list(db.scalars(list_q.order_by(Experiment.id.asc()).offset(offset).limit(limit)))
    return rows, total


def delete_experiment(db: Session, row: Experiment) -> None:
    db.delete(row)
    db.commit()
