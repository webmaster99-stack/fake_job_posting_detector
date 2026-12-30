"""MLflow setup shared by pipeline stages and notebooks.

Runs go to the shared store when MLFLOW_TRACKING_URI is set (maintainer and CI, via `.env`): a
Neon Postgres database that MLflow connects to directly, without a tracking server, with artifacts
in a private Hugging Face bucket (MLFLOW_ARTIFACT_LOCATION). Otherwise they go to a local store in
the project root (`mlflow.db` + `mlartifacts/`, both git-ignored), so anyone can run `dvc repro`
without write access to the shared store.
"""

import io
import os
import re
import subprocess
import sys
from typing import Any

import mlflow
import yaml
from dotenv import load_dotenv

from fjd.utils.config import PROJECT_ROOT, load_params
from fjd.utils.remote import sqlalchemy_url, use_hf_s3

LOCAL_DB = PROJECT_ROOT / "mlflow.db"
LOCAL_ARTIFACTS = PROJECT_ROOT / "mlartifacts"
DVC_LOCK = PROJECT_ROOT / "dvc.lock"


def connect_mlflow() -> str:
    """Point MLflow at the shared store, or at the local one. Returns the tracking URI."""
    uri = sqlalchemy_url(
        os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{LOCAL_DB.as_posix()}"
    )
    if uri.startswith("postgresql"):
        use_hf_s3()  # artifacts are in the bucket
    mlflow.set_tracking_uri(uri)
    return uri


def artifact_location(uri: str) -> str | None:
    """Where a new experiment in the store at `uri` keeps its artifacts (None: a server decides)."""
    if uri.startswith("sqlite"):
        return LOCAL_ARTIFACTS.as_uri()
    if not uri.startswith("postgresql"):
        return None
    location = os.environ.get("MLFLOW_ARTIFACT_LOCATION", "")
    if not location.startswith("s3://"):
        # Without it, MLflow would silently save artifacts on this machine only.
        raise RuntimeError("Set MLFLOW_ARTIFACT_LOCATION=s3://<bucket>/<path> (see .env.example).")
    return location.rstrip("/")


def setup_mlflow(experiment: str | None = None) -> str:
    """Point MLflow at the right store and experiment. Returns its URI, password hidden."""
    # With a remote server MLflow prints "🏃 View run ..." when a run ends; piped stdout on
    # Windows is cp1252 and can't encode it, which crashes the run before it is marked finished.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    load_dotenv(PROJECT_ROOT / ".env")
    uri = connect_mlflow()
    name = experiment or load_params()["mlflow"]["experiment"]
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=artifact_location(uri))
    mlflow.set_experiment(name)
    return re.sub(r"//[^/@]*@", "//***@", uri)  # `promote` prints it


def _git(*args: str) -> str:
    """Output of a git command, or "" if git or the repo is unavailable."""
    try:
        result = subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False
        )
    except FileNotFoundError:
        return ""
    return result.stdout.strip()


def data_hashes() -> dict[str, str]:
    """md5 of each processed split, as recorded in dvc.lock by the `split` stage."""
    lock = yaml.safe_load(DVC_LOCK.read_text(encoding="utf-8"))
    outs = lock["stages"]["split"]["outs"]
    return {out["path"].rsplit("/", 1)[-1].split(".")[0]: out["md5"] for out in outs}


def run_tags(source: str) -> dict[str, str]:
    """Tags every run carries: where it came from, the code version and the data version."""
    return {
        "source": source,  # "pipeline" or a notebook name
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": str(bool(_git("status", "--porcelain"))).lower(),
        **{f"data_md5.{split}": md5 for split, md5 in data_hashes().items()},
    }


def flatten(params: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """{"a": {"b": 1}} -> {"a.b": 1}, for mlflow.log_params."""
    out: dict[str, Any] = {}
    for key, value in params.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out |= flatten(value, f"{name}.")
        else:
            out[name] = value
    return out
