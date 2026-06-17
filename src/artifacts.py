"""Artifact persistence module — saves processed data and uploads to AWS S3."""

import logging
import os
from pathlib import Path
from typing import Dict, List

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError

logger = logging.getLogger(__name__)


def save_dataframe(df: pd.DataFrame, path: Path) -> Path:
    """Persist a DataFrame as a CSV file.

    Args:
        df: DataFrame to save.
        path: Destination file path.

    Returns:
        Absolute path to the written file.

    Raises:
        OSError: If the file cannot be written.
    """
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        logger.info("Saved dataframe (%d rows) to %s", len(df), path)
    except OSError as exc:
        logger.error("Failed to save dataframe to %s: %s", path, exc)
        raise
    return path


def upload_artifacts(artifacts_dir: Path, config: Dict) -> List[str]:
    """Upload all files in the artifacts directory to an S3 bucket.

    The S3 bucket can be overridden at runtime via the S3_BUCKET environment
    variable without modifying this code or the config file.

    Args:
        artifacts_dir: Local directory containing all generated artifacts.
        config: Configuration dict; expected to contain ``s3.bucket`` and
                ``s3.prefix`` keys.

    Returns:
        List of S3 URIs (``s3://<bucket>/<key>``) for every uploaded file.

    Raises:
        FileNotFoundError: If artifacts_dir does not exist.
        RuntimeError: If any S3 upload fails.
    """
    artifacts_dir = Path(artifacts_dir)
    if not artifacts_dir.exists():
        raise FileNotFoundError(f"Artifacts directory not found: {artifacts_dir}")

    bucket = os.environ.get("S3_BUCKET", config.get("s3", {}).get("bucket", ""))
    prefix = config.get("s3", {}).get("prefix", "")

    if not bucket:
        raise ValueError(
            "S3 bucket not configured. Set the S3_BUCKET environment variable "
            "or provide 's3.bucket' in config.yaml."
        )

    s3_client = boto3.client("s3")
    uris: List[str] = []

    for local_path in sorted(artifacts_dir.rglob("*")):
        if not local_path.is_file():
            continue
        relative = local_path.relative_to(artifacts_dir)
        s3_key = f"{prefix}/{relative}" if prefix else str(relative)

        try:
            s3_client.upload_file(str(local_path), bucket, s3_key)
            uri = f"s3://{bucket}/{s3_key}"
            uris.append(uri)
            logger.info("Uploaded %s → %s", local_path, uri)
        except (BotoCoreError, ClientError) as exc:
            logger.error("Failed to upload %s: %s", local_path, exc)
            raise RuntimeError(f"S3 upload failed for {local_path}") from exc

    logger.info("Uploaded %d artifact(s) to s3://%s/%s", len(uris), bucket, prefix)
    return uris
