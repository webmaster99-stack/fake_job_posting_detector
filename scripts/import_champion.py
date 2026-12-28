"""One-off: register the champion from the DagsHub archive as v1 in the new MLflow store.

    uv run python scripts/import_champion.py <archive dir>

Copies the exact model files and the `select_and_register` run (params, metrics, tags, times,
artifacts) and sets @champion. It must be the first version registered: predictions stored by the
API say `model_version = 1`. Refuses to run if the model already exists. Needs the shared store's
variables in `.env` (see .env.example) and the archive made by export_dagshub_mlflow.py.
"""

import json
import sys
from pathlib import Path
from typing import Any

from mlflow import MlflowClient
from mlflow.entities import Metric, Param, RunTag

from fjd.models.registry import CHAMPION
from fjd.utils.config import load_params
from fjd.utils.tracking import setup_mlflow


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    archive = Path(sys.argv[1])
    name = load_params()["mlflow"]["registered_model"]
    registered = next(m for m in read(archive / "registered_models.json") if m["name"] == name)
    number = next(a["version"] for a in registered["aliases"] if a["alias"] == CHAMPION)
    if number != "1":
        sys.exit(f"the archived champion is v{number}, so it can't keep its number as v1")
    old = next(
        v
        for v in read(archive / "model_versions.json")
        if v["name"] == name and v["version"] == number
    )
    model_id = old["source"].rsplit("/", 1)[-1]
    model_dir = archive / "logged_models" / model_id / "artifacts"
    run_dir = archive / "runs" / old["run_id"]
    run = read(run_dir / "run.json")

    uri = setup_mlflow()
    if not uri.startswith("postgresql"):
        sys.exit("MLFLOW_TRACKING_URI is not the shared Postgres store")
    client = MlflowClient()
    if client.search_registered_models(f"name='{name}'"):
        sys.exit(f"{name} already exists in the new store")
    experiment = client.get_experiment_by_name(load_params()["mlflow"]["experiment"])
    assert experiment is not None  # setup_mlflow creates it

    info, data = run["info"], run["data"]
    tags = {t["key"]: t["value"] for t in data.get("tags", [])}
    tags |= {"dagshub.run_id": old["run_id"], "dagshub.model_id": model_id}
    new = client.create_run(
        experiment.experiment_id,
        start_time=int(info["start_time"]),
        run_name=info.get("run_name"),
    )
    run_id = new.info.run_id
    client.log_batch(
        run_id,
        metrics=[
            Metric(m["key"], float(m["value"]), int(m["timestamp"]), int(m.get("step", 0)))
            for history in run["metric_history"].values()
            for m in history
        ],
        params=[Param(p["key"], p["value"]) for p in data.get("params", [])],
        tags=[RunTag(k, v) for k, v in tags.items()],
    )
    if (run_dir / "artifacts").exists():
        client.log_artifacts(run_id, str(run_dir / "artifacts"))
    client.log_artifacts(run_id, str(model_dir), "model")
    client.set_terminated(run_id, info["status"], int(info["end_time"]))

    client.create_registered_model(name)
    version = client.create_model_version(
        name,
        source=f"{new.info.artifact_uri}/model",
        run_id=run_id,
        tags={t["key"]: t["value"] for t in old.get("tags", [])},
    )
    client.set_registered_model_alias(name, CHAMPION, version.version)
    print(f"{name} v{version.version} @{CHAMPION}, run {run_id}")


if __name__ == "__main__":
    main()
