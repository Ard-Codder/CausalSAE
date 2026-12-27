"""add dataset name and version to experiments

Revision ID: 002_dataset_fields
Revises: 001_initial
Create Date: 2026-12-24
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "002_dataset_fields"
down_revision: Union[str, None] = "001_initial"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("experiments", sa.Column("dataset", sa.String(length=64), nullable=True))
    op.add_column("experiments", sa.Column("dataset_version", sa.String(length=64), nullable=True))
    op.execute("UPDATE experiments SET dataset = concept WHERE dataset IS NULL OR dataset = ''")
    op.execute("UPDATE experiments SET dataset_version = 'cp3' WHERE dataset_version IS NULL OR dataset_version = ''")
    op.alter_column("experiments", "dataset", existing_type=sa.String(length=64), nullable=False)
    op.alter_column("experiments", "dataset_version", existing_type=sa.String(length=64), nullable=False)
    op.create_index("ix_experiments_dataset", "experiments", ["dataset"])


def downgrade() -> None:
    op.drop_index("ix_experiments_dataset", table_name="experiments")
    op.drop_column("experiments", "dataset_version")
    op.drop_column("experiments", "dataset")
