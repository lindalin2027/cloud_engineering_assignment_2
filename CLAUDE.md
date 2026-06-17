# Project context

This is a cloud engineering course assignment (Assignment 2). The task is to refactor a Telco customer churn prediction notebook into a production-style ML pipeline packaged in Docker and deployable to AWS ECS Fargate.

## What this repo is

A binary classification pipeline (RandomForest) predicting telecom customer churn. All code was written by the student from the exploratory notebook at `notebooks/telco-customer-churn.ipynb`.

## Assignment requirements being met

- Modular Python package under `src/` with docstrings, typehints, logging, exception handling
- YAML config (`config/config.yaml`) externalises all tunable values; S3 bucket overrideable via `S3_BUCKET` env var
- Unit tests: 35 total, each module has happy-path and unhappy-path tests
- Single-command pipeline via `pipeline.py`
- Dockerfile builds and runs the pipeline; `docker run ... pytest tests/ -v` runs tests
- PEP8 compliance enforced via `.pylintrc`
- Logging configured via `logging.yaml`

## Pipeline steps

1. `src/ingest.py` — load raw Excel
2. `src/preprocess.py` — fix dtypes, encode binary columns (Yes/No/Male/Female/No phone service/No internet service → 0/1), drop identifier columns, drop NaN rows
3. `src/features.py` — engineer `charge_per_month`, `tenure_group`, `service_count`; label-encode Contract/Internet Service/Payment Method
4. `src/train.py` — stratified train/test split + RandomForestClassifier
5. `src/evaluate.py` — accuracy, precision, recall, ROC-AUC; saved as JSON
6. `src/artifacts.py` — save processed CSV; upload all artifacts to S3
7. `pipeline.py` — orchestrates all steps; S3 upload is skipped gracefully when bucket not configured

## Key decisions

- `instructions/` is gitignored — contains the assignment PDF and reference files, must never be committed
- `artifacts/` is gitignored — generated at runtime
- `CLAUDE.md` is gitignored
- Binary columns include "No phone service" and "No internet service" mapped to 0 (they mean the service is inactive)
- S3 upload failure is caught and logged as a warning, not a fatal error, so the pipeline still exits 0 when run without real AWS credentials

## Commands

```bash
# Run pipeline locally
python pipeline.py

# Run tests
pytest tests/ -v

# Build Docker image
docker build -t churn-pipeline .

# Run pipeline in Docker
docker run --env-file .env -v "$(pwd)/artifacts:/app/artifacts" churn-pipeline

# Run tests in Docker
docker run --rm churn-pipeline pytest tests/ -v
```
