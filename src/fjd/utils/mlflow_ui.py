"""Browse the shared MLflow store in a local UI (`uv run poe mlflow-ui`).

The server gets the database URL, and so its password, through the environment instead of the
command line, where other programs could read it.
"""

import os
import subprocess
import sys

from dotenv import load_dotenv

from fjd.utils.config import PROJECT_ROOT
from fjd.utils.tracking import artifact_location, connect_mlflow


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    uri = connect_mlflow()
    os.environ["MLFLOW_BACKEND_STORE_URI"] = uri
    os.environ["MLFLOW_DEFAULT_ARTIFACT_ROOT"] = artifact_location(uri) or ""
    sys.exit(subprocess.run([sys.executable, "-m", "mlflow", "server", *sys.argv[1:]]).returncode)


if __name__ == "__main__":
    main()
