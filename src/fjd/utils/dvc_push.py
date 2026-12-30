"""Upload DVC data to the public Hugging Face bucket (`uv run poe push`, maintainer only).

Anyone can `dvc pull`: the default remote (`origin`) reads the bucket over plain HTTPS, with no
account. That address is read-only, so pushing goes to the same files through the `upload` remote,
which uses Hugging Face's S3 API and the `HF_S3_*` credentials in `.env`. Needs the `publish`
dependency group. Extra arguments go to `dvc push`.
"""

import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

from fjd.utils.config import PROJECT_ROOT
from fjd.utils.remote import use_hf_s3

REMOTE = "upload"


def run_dvc(args: list[str], cwd: Path) -> int:
    """Run DVC in the project at `cwd` with the Hugging Face credentials; returns its exit code."""
    load_dotenv(PROJECT_ROOT / ".env")
    use_hf_s3()
    # DVC from this interpreter, not `dvc` on PATH.
    return subprocess.run([sys.executable, "-m", "dvc", *args], cwd=cwd, check=False).returncode


def main() -> None:
    sys.exit(run_dvc(["push", "-r", REMOTE, *sys.argv[1:]], cwd=PROJECT_ROOT))


if __name__ == "__main__":
    main()
