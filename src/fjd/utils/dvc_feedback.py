"""Upload or download the private feedback data (`uv run poe feedback-push` / `feedback-pull`).

`feedback/` is its own DVC project, so its remote is a private Hugging Face bucket that the root
project never touches. Both directions need the `HF_S3_*` credentials in `.env` and the `publish`
dependency group. Extra arguments go to DVC.
"""

import sys

from fjd.utils.config import PROJECT_ROOT
from fjd.utils.dvc_push import run_dvc

FEEDBACK = PROJECT_ROOT / "feedback"


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("push", "pull"):
        sys.exit("usage: python -m fjd.utils.dvc_feedback push|pull [dvc arguments]")
    sys.exit(run_dvc(sys.argv[1:], cwd=FEEDBACK))


if __name__ == "__main__":
    main()
