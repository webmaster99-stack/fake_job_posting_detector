"""Upload DVC data to the public Hugging Face bucket (`uv run poe push`, maintainer only).

Anyone can `dvc pull`: the default remote (`origin`) reads the bucket over plain HTTPS, with no
account. That address is read-only, so pushing goes to the same files through the `upload` remote,
which uses Hugging Face's S3 API and the `HF_S3_*` credentials in `.env`. Needs the `publish`
dependency group. Extra arguments go to `dvc push`, e.g. `uv run poe push --all-commits`.
"""

import subprocess
import sys

from dotenv import load_dotenv

from fjd.utils.config import PROJECT_ROOT
from fjd.utils.remote import use_hf_s3

REMOTE = "upload"


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    use_hf_s3()
    # DVC from this interpreter, not `dvc` on PATH.
    command = [sys.executable, "-m", "dvc", "push", "-r", REMOTE, *sys.argv[1:]]
    sys.exit(subprocess.run(command, cwd=PROJECT_ROOT, check=False).returncode)


if __name__ == "__main__":
    main()
