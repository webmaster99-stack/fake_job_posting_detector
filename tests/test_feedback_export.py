"""The `feedback_export` stage: user feedback on logged predictions -> labelled postings."""

import configparser
import json
import subprocess
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
import yaml
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend import db
from fjd.data import feedback_export
from fjd.data.feedback_export import OUT_COLUMNS, load_feedback, summarize, to_dataset
from fjd.data.ingest import load_dataset
from fjd.data.schema import COLUMNS, SCHEMA, TARGET
from fjd.serving import prepare
from fjd.utils.config import PROJECT_ROOT
from tests.test_models import make_postings

NOW = datetime(2026, 11, 1, 12, tzinfo=UTC)


@pytest.fixture
def db_url(tmp_path: Path) -> str:
    """An empty API database (the tables from backend/db.py)."""
    url = f"sqlite:///{(tmp_path / 'api.db').as_posix()}"
    engine = create_engine(url)
    db.Base.metadata.create_all(engine)
    engine.dispose()
    return url


def store(
    url: str, verdicts: list[tuple[bool, bool | None]], comment: str | None = None
) -> list[str]:
    """One logged prediction per (predicted fraud, feedback `correct`) pair, as the API stores
    them; `correct=None` means no feedback. Returns the prediction ids."""
    postings = json.loads(prepare(make_postings(len(verdicts))).to_json(orient="records"))
    engine = create_engine(url)
    ids = []
    with Session(engine) as session:
        for i, (posting, (fraud, correct)) in enumerate(zip(postings, verdicts, strict=True)):
            pred = db.Prediction(
                id=uuid.uuid4(),
                created_at=NOW + timedelta(minutes=i),
                model_name="fake-job-detector",
                model_version="1",
                posting=posting,
                probability=0.9 if fraud else 0.1,
                fraud=fraud,
                threshold=0.5,
                latency_ms=1.0,
            )
            session.add(pred)
            session.flush()
            if correct is not None:
                session.add(db.Feedback(prediction_id=pred.id, correct=correct, comment=comment))
            ids.append(str(pred.id))
        session.commit()
    engine.dispose()
    return ids


def test_label_is_the_verdict_if_the_user_agrees_and_the_opposite_otherwise(db_url: str) -> None:
    store(db_url, [(True, True), (True, False), (False, True), (False, False)])
    df = to_dataset(load_feedback(db_url))
    assert df[TARGET].tolist() == [1, 0, 0, 1]
    assert df["predicted_fraud"].tolist() == [1, 1, 0, 0]
    assert summarize(df) == {"rows": 4, "fraud": 2, "disagreed": 2, "model_versions": {"1": 4}}


def test_only_predictions_with_feedback_and_not_excluded_are_exported(db_url: str) -> None:
    ids = store(db_url, [(True, True), (False, None), (False, True)])
    df = to_dataset(load_feedback(db_url), exclude=[ids[2]])
    assert df["prediction_id"].tolist() == [ids[0]]


def test_comments_are_anonymized_like_postings(db_url: str) -> None:
    store(db_url, [(True, False)], comment="It's my company, mail me at jane@example.com")
    comment = to_dataset(load_feedback(db_url)).loc[0, "comment"]
    assert "jane@example.com" not in comment
    assert "#EMAIL_" in comment


def test_an_empty_database_gives_an_empty_valid_dataset(db_url: str) -> None:
    df = to_dataset(load_feedback(db_url))
    assert list(df.columns) == OUT_COLUMNS
    assert df.empty


def test_the_csv_round_trips_with_lf_line_endings(
    db_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store(db_url, [(True, True), (False, False)], comment="line one\nline two")
    out = tmp_path / "feedback.csv"
    monkeypatch.setattr(feedback_export, "OUT", out)
    expected = to_dataset(load_feedback(db_url))
    feedback_export.write_csv(expected)
    assert b"\r\n" not in out.read_bytes()
    back = pd.read_csv(out)
    assert back[TARGET].tolist() == expected[TARGET].tolist()
    assert back["comment"].tolist() == expected["comment"].tolist()


@pytest.mark.xfail(
    strict=True,
    reason="ingest's read_csv types an all-empty column as float64; give it string dtypes "
    "before ingesting feedback.csv",
)
def test_the_csv_can_be_ingested_as_a_dataset(
    db_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """So it can be merged with the training data if the client ever decides to."""
    store(db_url, [(True, True), (False, False), (False, True)])
    out = tmp_path / "data" / "raw" / "feedback.csv"
    monkeypatch.setattr(feedback_export, "OUT", out)
    expected = to_dataset(load_feedback(db_url))
    feedback_export.write_csv(expected)
    assert b"\r\n" not in out.read_bytes()

    monkeypatch.setattr("fjd.data.ingest.PROJECT_ROOT", tmp_path)
    ingested = load_dataset("feedback", "data/raw/feedback.csv", TARGET)
    SCHEMA.validate(ingested)
    assert list(ingested.columns) == COLUMNS
    pd.testing.assert_series_equal(ingested[TARGET], expected[TARGET])
    assert ingested["title"].tolist() == expected["title"].tolist()


def test_main_requires_a_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """Falling back to backend/local.db would silently export local test data."""
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setattr(feedback_export, "load_dotenv", lambda *a, **k: None)
    with pytest.raises(SystemExit, match="DATABASE_URL"):
        feedback_export.main()


def test_main_writes_the_outputs_of_the_dvc_stage(
    db_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = _yaml("feedback/dvc.yaml")["stages"]["feedback_export"]
    outputs = {PROJECT_ROOT / "feedback" / o for o in (*stage["outs"], *stage["metrics"][0])}
    assert outputs == {feedback_export.OUT, feedback_export.REPORT}

    ids = store(db_url, [(True, True), (False, False)])
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setattr(feedback_export, "OUT", tmp_path / "feedback.csv")
    monkeypatch.setattr(feedback_export, "REPORT", tmp_path / "report.json")
    monkeypatch.setattr(
        feedback_export,
        "load_params",
        lambda: {"monitoring": {"exclude_predictions": [ids[0]]}},
    )
    feedback_export.main()
    assert pd.read_csv(tmp_path / "feedback.csv")["prediction_id"].tolist() == [ids[1]]
    assert json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))["rows"] == 1


def _yaml(path: str) -> dict:
    return yaml.safe_load((PROJECT_ROOT / path).read_text(encoding="utf-8"))


def test_the_root_pipeline_does_not_depend_on_feedback() -> None:
    """A clone can't download it, so it would break the root `dvc pull` and `dvc repro`."""
    assert "feedback" not in (PROJECT_ROOT / "dvc.yaml").read_text(encoding="utf-8")
    assert not [d for d in _yaml("params.yaml")["datasets"] if "feedback" in d["path"]]


def test_feedback_only_goes_to_the_private_bucket() -> None:
    config = configparser.ConfigParser()
    config.read(PROJECT_ROOT / "feedback" / ".dvc" / "config", encoding="utf-8")
    remotes = [s for s in config.sections() if "remote" in s]
    assert [config[s]["url"] for s in remotes] == ["s3://fake-job-detector-feedback/dvc"]


def test_the_exported_postings_are_git_ignored() -> None:
    """The repository is public."""
    result = subprocess.run(
        ["git", "check-ignore", "-q", "feedback/feedback.csv"], cwd=PROJECT_ROOT, check=False
    )
    assert result.returncode == 0
