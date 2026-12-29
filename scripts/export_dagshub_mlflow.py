"""One-off: archive everything in the DagsHub MLflow server before it shuts down.

    uv run python scripts/export_dagshub_mlflow.py <archive dir>

Read-only on DagsHub. Saves every experiment, run (params, metrics with full history, tags),
run artifact, logged model and registered model version/alias, then `manifest.json` with counts
and the sha256 of every file. DagsHub's API sometimes hangs, so each request has a timeout and
retries, and files that were already saved are skipped: re-run it to resume. Any failure makes the
script exit non-zero without writing a manifest.

It calls the REST API directly, because MLflow's client retries for minutes with no output.
Needs DAGSHUB_USER and DAGSHUB_TOKEN (environment or `.env`).
"""

import hashlib
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests
from dotenv import load_dotenv

from fjd.utils.config import PROJECT_ROOT

SERVER = "https://dagshub.com/webmaster99-stack/fake_job_posting_detector.mlflow"
API = f"{SERVER}/api/2.0/mlflow"
FILES = f"{SERVER}/api/2.0/mlflow-artifacts/artifacts"
SCHEME = "mlflow-artifacts:/"
WORKERS = 4
ATTEMPTS = 5
TIMEOUT = 45  # seconds without data

_local = threading.local()


def request(method: str, url: str, **kwargs: Any) -> requests.Response:
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
        _local.session.auth = (os.environ["DAGSHUB_USER"], os.environ["DAGSHUB_TOKEN"])
    error: Exception | None = None
    for attempt in range(ATTEMPTS):
        if attempt:
            time.sleep(2**attempt)
        try:
            response: requests.Response = _local.session.request(
                method, url, timeout=TIMEOUT, **kwargs
            )
        except requests.RequestException as e:
            error = e
            continue
        if response.status_code < 500 and response.status_code != 429:
            response.raise_for_status()
            return response
        error = RuntimeError(f"HTTP {response.status_code}")
    raise RuntimeError(f"{method} {url} failed {ATTEMPTS} times: {error}")


def paged(method: str, path: str, key: str, body: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    token = None
    while True:
        query = body | ({"page_token": token} if token else {})
        kwargs = {"params": query} if method == "GET" else {"json": query}
        page = request(method, f"{API}/{path}", **kwargs).json()
        items += page.get(key, [])
        token = page.get("next_page_token")
        if not token:
            return items


def write(path: Path, data: bytes) -> None:
    """Write atomically, so an interrupted download is never mistaken for a finished one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    part.replace(path)


def save_json(path: Path, value: Any) -> None:
    write(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode())


def list_files(root: str) -> list[tuple[str, int]]:
    """(path relative to `root`, size) of every file under an artifact directory."""
    found: list[tuple[str, int]] = []
    todo = [""]
    while todo:
        folder = todo.pop()
        path = f"{root}/{folder}".rstrip("/")
        for item in request("GET", FILES, params={"path": path}).json().get("files", []):
            relative = f"{folder}/{item['path'].rsplit('/', 1)[-1]}".lstrip("/")
            if item.get("is_dir"):
                todo.append(relative)
            else:
                found.append((relative, int(item.get("file_size") or 0)))
    return found


def download(root: str, relative: str, size: int, out: Path) -> None:
    if out.exists() and out.stat().st_size == size:
        return
    data = request("GET", f"{FILES}/{quote(f'{root}/{relative}')}").content
    if len(data) != size:
        raise RuntimeError(f"{root}/{relative}: got {len(data)} bytes, expected {size}")
    write(out, data)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1]).resolve()
    if out.is_relative_to(PROJECT_ROOT):
        sys.exit("keep the archive outside the repository")
    load_dotenv(PROJECT_ROOT / ".env")

    experiments = paged(
        "GET", "experiments/search", "experiments", {"max_results": 100, "view_type": "ALL"}
    )
    ids = [e["experiment_id"] for e in experiments]
    runs = paged(
        "POST",
        "runs/search",
        "runs",
        {"experiment_ids": ids, "max_results": 100, "run_view_type": "ALL"},
    )
    models = paged(
        "POST", "logged-models/search", "models", {"experiment_ids": ids, "max_results": 50}
    )
    registered = paged("GET", "registered-models/search", "registered_models", {"max_results": 100})
    versions = paged("GET", "model-versions/search", "model_versions", {"max_results": 100})
    save_json(out / "experiments.json", experiments)
    save_json(out / "logged_models.json", models)
    save_json(out / "registered_models.json", registered)
    save_json(out / "model_versions.json", versions)
    print(
        f"{len(experiments)} experiments, {len(runs)} runs, {len(models)} logged models, "
        f"{len(versions)} model versions",
        flush=True,
    )

    # Every directory of artifacts: where it is on the server and where it goes in the archive.
    roots = {r["info"]["artifact_uri"]: out / "runs" / r["info"]["run_id"] for r in runs}
    roots |= {
        m["info"]["artifact_uri"]: out / "logged_models" / m["info"]["model_id"] for m in models
    }
    other = [uri for uri in roots if not uri.startswith(SCHEME)]
    if other:
        sys.exit(f"artifacts outside the MLflow server: {other}")

    failures: list[str] = []

    def attempt(task: Callable[[], Any]) -> Any:
        try:
            return task()
        except Exception as e:
            failures.append(str(e))
            print("FAILED", e, flush=True)
            return None

    def history(run_id: str, key: str) -> list[dict[str, Any]]:
        return paged(
            "GET",
            "metrics/get-history",
            "metrics",
            {"run_id": run_id, "metric_key": key, "max_results": 1000},
        )

    with ThreadPoolExecutor(WORKERS) as pool:

        def every(tasks: Iterable[Callable[[], Any]]) -> list[Any]:
            return list(pool.map(attempt, tasks))

        pending = []
        for run in runs:
            path = out / "runs" / run["info"]["run_id"] / "run.json"
            if not path.exists():
                pending.append((run, path))
        keys = [
            (run["info"]["run_id"], m["key"])
            for run, _ in pending
            for m in run["data"].get("metrics", [])
        ]
        print(f"{len(keys)} metric histories to fetch", flush=True)
        histories = dict(
            zip(keys, every(lambda k=k: history(*k) for k in keys), strict=True)  # type: ignore[misc]
        )
        for run, path in pending:
            mine = {k: h for (run_id, k), h in histories.items() if run_id == run["info"]["run_id"]}
            if None not in mine.values():
                save_json(path, run | {"metric_history": mine})

        def listing(uri: str) -> list[tuple[str, str, int, Path]]:
            root = uri.removeprefix(SCHEME).strip("/")
            folder = roots[uri] / "artifacts"
            return [(root, rel, size, folder / rel) for rel, size in list_files(root)]

        listed = every(lambda u=u: listing(u) for u in roots)  # type: ignore[misc]
        files = [f for found in listed if found for f in found]
        total = sum(size for _, _, size, _ in files)
        print(f"{len(files)} artifact files, {total / 1e6:.1f} MB", flush=True)
        every(lambda f=f: download(*f) for f in files)  # type: ignore[misc]

    if failures:
        sys.exit(f"{len(failures)} requests failed; run again to resume")
    manifest = {
        "server": SERVER,
        "experiments": len(experiments),
        "runs": len(runs),
        "logged_models": len(models),
        "model_versions": len(versions),
        "artifact_files": len(files),
        "artifact_bytes": total,
        "sha256": {
            p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(out.rglob("*"))
            if p.is_file() and p.name != "manifest.json" and p.suffix != ".part"
        },
    }
    save_json(out / "manifest.json", manifest)
    print(f"archive complete: {out}", flush=True)


if __name__ == "__main__":
    main()
