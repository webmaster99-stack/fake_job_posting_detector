"""The hosted stores: database URLs, Hugging Face credentials and MLflow's artifact location."""

import os
import subprocess

import pytest

from fjd.utils import tracking
from fjd.utils.config import PROJECT_ROOT
from fjd.utils.remote import S3_ENDPOINT, sqlalchemy_url, use_hf_s3

POSTGRES = "postgresql+psycopg://user:secret@host/mlflow"


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """An isolated copy of the environment, with a developer's own AWS keys in it."""
    monkeypatch.setattr(os, "environ", os.environ.copy())
    for name in ("HF_S3_ACCESS_KEY_ID", "HF_S3_SECRET_ACCESS_KEY", "MLFLOW_ARTIFACT_LOCATION"):
        os.environ.pop(name, None)
    os.environ |= {"AWS_ACCESS_KEY_ID": "AKIAreal", "AWS_SECRET_ACCESS_KEY": "real"}
    os.environ["AWS_SESSION_TOKEN"] = "real"
    return monkeypatch


def test_postgres_urls_use_the_psycopg_3_driver() -> None:
    assert sqlalchemy_url("postgres://u:p@h/db?sslmode=require") == (
        "postgresql+psycopg://u:p@h/db?sslmode=require"
    )
    assert sqlalchemy_url("postgresql://h/db") == "postgresql+psycopg://h/db"
    assert sqlalchemy_url(POSTGRES) == POSTGRES
    assert sqlalchemy_url("sqlite:///x.db") == "sqlite:///x.db"


def test_hf_credentials_replace_the_developers_aws_keys(env: pytest.MonkeyPatch) -> None:
    os.environ |= {"HF_S3_ACCESS_KEY_ID": "HFAKx", "HF_S3_SECRET_ACCESS_KEY": "s"}
    use_hf_s3()
    assert os.environ["AWS_ACCESS_KEY_ID"] == "HFAKx"
    assert os.environ["AWS_SECRET_ACCESS_KEY"] == "s"
    assert "AWS_SESSION_TOKEN" not in os.environ
    assert os.environ["MLFLOW_S3_ENDPOINT_URL"] == S3_ENDPOINT


@pytest.mark.parametrize("key", ["", "AKIAreal", "hf_token"])
def test_other_credentials_are_never_sent_to_hugging_face(
    env: pytest.MonkeyPatch, key: str
) -> None:
    os.environ |= {"HF_S3_ACCESS_KEY_ID": key, "HF_S3_SECRET_ACCESS_KEY": "s"}
    with pytest.raises(RuntimeError, match="HF_S3_ACCESS_KEY_ID"):
        use_hf_s3()


def test_artifact_location(env: pytest.MonkeyPatch) -> None:
    assert tracking.artifact_location("sqlite:///x.db") == tracking.LOCAL_ARTIFACTS.as_uri()
    assert tracking.artifact_location("https://mlflow.example") is None
    with pytest.raises(RuntimeError, match="MLFLOW_ARTIFACT_LOCATION"):
        tracking.artifact_location(POSTGRES)
    os.environ["MLFLOW_ARTIFACT_LOCATION"] = "s3://bucket/artifacts/"
    assert tracking.artifact_location(POSTGRES) == "s3://bucket/artifacts"


def test_setup_mlflow_hides_the_password(env: pytest.MonkeyPatch) -> None:
    created = {}
    env.setattr(tracking, "connect_mlflow", lambda: POSTGRES)
    env.setattr(tracking, "load_dotenv", lambda *_: None)
    env.setattr(tracking.mlflow, "get_experiment_by_name", lambda name: None)
    env.setattr(
        tracking.mlflow,
        "create_experiment",
        lambda name, artifact_location: created.update({name: artifact_location}),
    )
    env.setattr(tracking.mlflow, "set_experiment", lambda name: None)
    os.environ["MLFLOW_ARTIFACT_LOCATION"] = "s3://bucket/artifacts"
    assert tracking.setup_mlflow("exp") == "postgresql+psycopg://***@host/mlflow"
    assert created == {"exp": "s3://bucket/artifacts"}


def test_connecting_to_postgres_needs_the_bucket_credentials(env: pytest.MonkeyPatch) -> None:
    os.environ["MLFLOW_TRACKING_URI"] = "postgresql://host/mlflow"
    with pytest.raises(RuntimeError, match="HF_S3_ACCESS_KEY_ID"):
        tracking.connect_mlflow()


def test_nothing_points_to_dagshub() -> None:
    """DagsHub shuts down in February 2027. The migration scripts may still name it."""
    found = subprocess.run(
        ["git", "grep", "-l", "dagshub.com", "--", ".", ":!scripts", ":!tests/test_remote.py"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert found.stdout.split() == []
