"""Connect to the project's hosted stores: Postgres (Neon) and Hugging Face storage buckets.

Buckets are written through Hugging Face's S3 API, and S3 clients (boto3 in MLflow, s3fs in DVC)
only read `AWS_*` variables. A developer may have real AWS keys in those, so the project's keys
have their own names (`HF_S3_ACCESS_KEY_ID`, `HF_S3_SECRET_ACCESS_KEY`) and `use_hf_s3` replaces
every `AWS_*` variable in this process with them.
"""

import os

HF_NAMESPACE = "ilian-hadzhidimitrov"
S3_ENDPOINT = f"https://{HF_NAMESPACE}.s3.hf.co"
KEY_PREFIX = "HFAK"  # every S3 key id that Hugging Face issues


def sqlalchemy_url(url: str) -> str:
    """SQLAlchemy URL for the psycopg 3 driver. Neon gives `postgresql://` (or `postgres://`)."""
    for scheme in ("postgresql://", "postgres://"):
        if url.startswith(scheme):
            return "postgresql+psycopg://" + url.removeprefix(scheme)
    return url


def use_hf_s3() -> None:
    """Make S3 clients in this process (and its children) use the Hugging Face credentials."""
    key = os.environ.get("HF_S3_ACCESS_KEY_ID", "")
    secret = os.environ.get("HF_S3_SECRET_ACCESS_KEY", "")
    if not key.startswith(KEY_PREFIX) or not secret:
        raise RuntimeError(
            "Set HF_S3_ACCESS_KEY_ID (it starts with HFAK) and HF_S3_SECRET_ACCESS_KEY: "
            "Hugging Face S3 credentials, see .env.example."
        )
    for name in [n for n in os.environ if n.upper().startswith("AWS_")]:
        del os.environ[name]
    os.environ |= {
        "AWS_ACCESS_KEY_ID": key,
        "AWS_SECRET_ACCESS_KEY": secret,
        "AWS_DEFAULT_REGION": "us-east-1",
        # Hugging Face doesn't parse the checksums that recent S3 clients add by default.
        "AWS_REQUEST_CHECKSUM_CALCULATION": "when_required",
        "AWS_RESPONSE_CHECKSUM_VALIDATION": "when_required",
        "MLFLOW_S3_ENDPOINT_URL": S3_ENDPOINT,
        "MLFLOW_BOTO_CLIENT_ADDRESSING_STYLE": "path",
    }
