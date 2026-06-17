"""End-to-end churn prediction pipeline.

Run with:
    python pipeline.py
or inside Docker:
    docker run --env-file .env churn-pipeline
"""

import logging
import logging.config
import os
import sys
from pathlib import Path

import yaml

from src.artifacts import save_dataframe, upload_artifacts
from src.evaluate import compute_metrics, save_metrics
from src.features import build_features
from src.ingest import load_data
from src.preprocess import preprocess
from src.train import save_model, split_data, train_model


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load the YAML configuration file.

    Args:
        config_path: Path to the config YAML file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def setup_logging(config: dict) -> None:
    """Configure Python logging from the logging YAML file specified in config."""
    log_config_path = Path(config.get("logging", {}).get("config_path", "logging.yaml"))
    if log_config_path.exists():
        with open(log_config_path, encoding="utf-8") as fh:
            log_cfg = yaml.safe_load(fh)
        logging.config.dictConfig(log_cfg)
    else:
        level = config.get("logging", {}).get("level", "INFO")
        logging.basicConfig(
            level=level,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )


def run_pipeline(config: dict) -> None:
    """Execute all pipeline steps end-to-end.

    Args:
        config: Configuration dictionary loaded from config.yaml.
    """
    logger = logging.getLogger(__name__)
    logger.info("Pipeline started")

    # Step 1 — ingest
    raw_path = Path(config["data"]["raw_path"])
    df_raw = load_data(raw_path)

    # Step 2 — preprocess
    df_clean = preprocess(df_raw)

    # Step 3 — feature engineering
    X, y = build_features(df_clean)

    # Save processed dataset
    processed_path = Path(config["data"]["processed_path"])
    save_dataframe(df_clean, processed_path)

    # Step 4 — train/test split + training
    model_cfg = config.get("model", {})
    test_size = float(model_cfg.get("test_size", 0.2))
    random_state = int(model_cfg.get("random_state", 42))

    X_train, X_test, y_train, y_test = split_data(
        X, y, test_size=test_size, random_state=random_state
    )
    model = train_model(X_train, y_train, params=model_cfg)

    # Step 5 — evaluate
    metrics = compute_metrics(model, X_test, y_test)

    # Step 6 — save artifacts
    model_path = Path(config["artifacts"]["model_dir"]) / "model.joblib"
    metrics_path = Path(config["artifacts"]["metrics_dir"]) / "metrics.json"

    save_model(model, model_path)
    save_metrics(metrics, metrics_path)

    logger.info(
        "Pipeline finished. Accuracy: %.4f | ROC-AUC: %.4f",
        metrics["accuracy"],
        metrics["roc_auc"],
    )

    # Step 7 — upload to S3 (skipped if S3_BUCKET is not set and config has no bucket)
    artifacts_dir = Path(config["artifacts"]["dir"])
    bucket = os.environ.get("S3_BUCKET", config.get("s3", {}).get("bucket", ""))
    if bucket:
        try:
            upload_artifacts(artifacts_dir, config)
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("S3 upload skipped: %s", exc)
    else:
        logger.info("S3_BUCKET not configured; skipping upload")


if __name__ == "__main__":
    cfg = load_config()
    setup_logging(cfg)
    try:
        run_pipeline(cfg)
    except Exception as exc:  # pylint: disable=broad-except
        logging.getLogger(__name__).exception("Pipeline failed: %s", exc)
        sys.exit(1)
