"""Stage `feedback_export` (frozen): turn user feedback on live predictions into labelled postings.

Each feedback row says whether the user agrees with the API's verdict, so the posting's label is
the predicted one if they agree and the opposite otherwise. Rows are written in the layout that
`ingest` reads (`fraudulent` plus the canonical columns, without `source`), so the file can be
listed under `datasets:` in params.yaml later. It isn't yet: feedback is a user's opinion rather
than ground truth, and adding it changes every downstream result.

The stage is frozen because it reads the API's database (Neon), which `dvc repro` from a clone
can't reach; everyone else gets the file with `dvc pull`. To refresh it (needs `DATABASE_URL`):

    uv run python -m fjd.data.feedback_export
    uv run dvc commit -f feedback_export
    uv run dvc push

Postings are stored after `fjd.serving.prepare`, so their links, emails and phone numbers are
already placeholders; comments get the same treatment here.
"""

import os
from collections.abc import Iterable
from typing import Any

import pandas as pd
import sqlalchemy as sa
from dotenv import load_dotenv

from fjd.data.io import REPORTS, write_json
from fjd.data.schema import (
    BINARY_COLUMNS,
    CATEGORICAL_COLUMNS,
    COLUMNS,
    SCHEMA,
    TARGET,
    TEXT_COLUMNS,
)
from fjd.monitoring.export import sqlalchemy_url
from fjd.serving import anonymize
from fjd.utils.config import PROJECT_ROOT, load_params

SOURCE = "feedback"  # its `source` value once it is listed in params.yaml: datasets
OUT = PROJECT_ROOT / "data" / "raw" / "feedback.csv"
REPORT = REPORTS / "feedback.json"

PREDICTIONS = sa.table(
    "predictions",
    sa.column("id", sa.Uuid()),
    sa.column("created_at", sa.DateTime(timezone=True)),
    sa.column("model_version", sa.String()),
    sa.column("posting", sa.JSON()),
    sa.column("probability", sa.Float()),
    sa.column("fraud", sa.Boolean()),
    sa.column("threshold", sa.Float()),
)
FEEDBACK = sa.table(
    "feedback",
    sa.column("id", sa.Integer()),
    sa.column("prediction_id", sa.Uuid()),
    sa.column("correct", sa.Boolean()),
    sa.column("comment", sa.Text()),
    sa.column("updated_at", sa.DateTime(timezone=True)),
)
# Not used by `ingest`; kept to audit and filter the labels.
META_COLUMNS = [
    "prediction_id",
    "model_version",
    "probability",
    "predicted_fraud",
    "threshold",
    "correct",
    "comment",
    "predicted_at",
    "feedback_at",
]
# `job_id` is the feedback row's id: stable, and unique within the source.
OUT_COLUMNS = [c for c in COLUMNS if c != "source"] + META_COLUMNS


def load_feedback(url: str) -> list[dict[str, Any]]:
    """Every feedback row joined with its prediction, oldest feedback first. Only reads, naming
    its columns, so a read-only role works."""
    query = (
        sa.select(
            FEEDBACK.c.id.label("job_id"),
            FEEDBACK.c.prediction_id,
            FEEDBACK.c.correct,
            FEEDBACK.c.comment,
            FEEDBACK.c.updated_at.label("feedback_at"),
            PREDICTIONS.c.created_at.label("predicted_at"),
            PREDICTIONS.c.model_version,
            PREDICTIONS.c.posting,
            PREDICTIONS.c.probability,
            PREDICTIONS.c.fraud.label("predicted_fraud"),
            PREDICTIONS.c.threshold,
        )
        .join(PREDICTIONS, PREDICTIONS.c.id == FEEDBACK.c.prediction_id)
        .order_by(FEEDBACK.c.id)
    )
    engine = sa.create_engine(sqlalchemy_url(url))
    try:
        with engine.connect() as conn:
            return [dict(r) for r in conn.execute(query).mappings()]
    finally:
        engine.dispose()


def to_dataset(rows: list[dict[str, Any]], exclude: Iterable[str] = ()) -> pd.DataFrame:
    """Labelled postings (`OUT_COLUMNS`) from `load_feedback` rows, minus the predictions in
    `exclude` (test and smoke-test ids)."""
    skip = {str(i) for i in exclude}
    rows = [r for r in rows if str(r["prediction_id"]) not in skip]
    meta = pd.DataFrame(
        [{c: r[c] for c in ["job_id", *META_COLUMNS]} for r in rows],
        columns=["job_id", *META_COLUMNS],
    )
    postings = pd.DataFrame(
        [r["posting"] for r in rows],
        columns=TEXT_COLUMNS + CATEGORICAL_COLUMNS + BINARY_COLUMNS,
    )
    df = pd.concat([meta, postings], axis=1)

    df["job_id"] = df["job_id"].astype(int)
    df["prediction_id"] = df["prediction_id"].astype(str)
    for col in ("predicted_fraud", "correct", *BINARY_COLUMNS):
        df[col] = df[col].fillna(0).astype(int)
    df[TARGET] = (df["predicted_fraud"] == df["correct"]).astype(int)  # agree: keep the verdict
    for col in TEXT_COLUMNS + CATEGORICAL_COLUMNS + ["comment"]:
        df[col] = df[col].astype("str")  # keeps missing values missing, even with no rows
    df["comment"] = df["comment"].map(anonymize, na_action="ignore").astype("str")
    for col in ("predicted_at", "feedback_at"):
        df[col] = pd.to_datetime(df[col], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    df = df[OUT_COLUMNS]
    SCHEMA.validate(df.assign(source=SOURCE)[COLUMNS])  # what `ingest` will check
    return df


def summarize(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "rows": len(df),
        "fraud": int(df[TARGET].sum()),
        "disagreed": int((df["correct"] == 0).sum()),
        "model_versions": {
            str(k): int(v) for k, v in df["model_version"].fillna("?").value_counts().items()
        },
    }


def write_csv(df: pd.DataFrame) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    # LF line endings so the file's hash in dvc.lock is the same on Windows and Linux.
    df.to_csv(OUT, index=False, lineterminator="\n", encoding="utf-8")


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_URL isn't set: the export reads the API's database")
    exclude = load_params()["monitoring"]["exclude_predictions"]
    df = to_dataset(load_feedback(url), exclude)
    write_csv(df)
    summary = summarize(df)
    write_json(summary, REPORT)
    print(summary)


if __name__ == "__main__":
    main()
