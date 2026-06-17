# Telco Customer Churn Prediction Pipeline

A reproducible machine-learning pipeline that refactors an exploratory churn-prediction notebook into modular Python packages, trains a RandomForest classifier, and stores the resulting artifacts to AWS S3.

## Project Overview

The pipeline ingests the IBM Telco Customer Churn dataset, cleans and engineers features, trains a binary classifier, evaluates it, and uploads every artifact to S3. It is packaged as a Docker image that runs end-to-end with a single command.

### Directory structure

```
.
├── config/
│   └── config.yaml          # data paths, model hyperparams, S3 bucket, split ratio
├── src/
│   ├── ingest.py            # step 1 — load raw Excel file
│   ├── preprocess.py        # step 2 — clean and encode data
│   ├── features.py          # step 3 — feature engineering
│   ├── train.py             # step 4 — model training
│   ├── evaluate.py          # step 5 — metrics computation
│   └── artifacts.py         # save processed data and upload to S3
├── tests/
│   ├── test_ingest.py
│   ├── test_preprocess.py
│   ├── test_features.py
│   └── test_train.py
├── data/
│   └── Telco_customer_churn.xlsx
├── notebooks/
│   └── telco-customer-churn.ipynb
├── artifacts/               # generated at runtime (gitignored)
├── pipeline.py              # single entry point
├── Dockerfile
├── logging.yaml
├── requirements.txt
└── .env.example
```

## Environment variables

| Variable | Required | Description |
|---|---|---|
| `AWS_ACCESS_KEY_ID` | Yes (for S3 upload) | AWS access key |
| `AWS_SECRET_ACCESS_KEY` | Yes (for S3 upload) | AWS secret key |
| `AWS_DEFAULT_REGION` | Yes (for S3 upload) | AWS region (e.g. `us-east-1`) |
| `S3_BUCKET` | No | Override `s3.bucket` in `config.yaml` without editing code |

Copy `.env.example` to `.env` and populate the values before running locally.

```bash
cp .env.example .env
# edit .env with your credentials
```

## Running locally (without Docker)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python pipeline.py
```

## Docker

### Build

```bash
docker build -t churn-pipeline .
```

### Run the pipeline

```bash
docker run \
  --env-file .env \
  -v "$(pwd)/artifacts:/app/artifacts" \
  churn-pipeline
```

Artifacts are written to `/app/artifacts` inside the container; the bind mount makes them available locally under `./artifacts/`.

### Run the tests

```bash
docker run --rm churn-pipeline pytest tests/ -v
```

### Override the S3 bucket at runtime

```bash
docker run --env-file .env -e S3_BUCKET=my-other-bucket churn-pipeline
```

## AWS ECS / Fargate

1. Push the image to ECR:

   ```bash
   aws ecr get-login-password --region us-east-1 | \
     docker login --username AWS --password-stdin <account>.dkr.ecr.us-east-1.amazonaws.com
   docker tag churn-pipeline:latest <account>.dkr.ecr.us-east-1.amazonaws.com/churn-pipeline:latest
   docker push <account>.dkr.ecr.us-east-1.amazonaws.com/churn-pipeline:latest
   ```

2. Create a Fargate task definition that points to the ECR image and sets the required environment variables as container environment variables or references an AWS Secrets Manager secret.

3. Run the task:

   ```bash
   aws ecs run-task \
     --cluster my-cluster \
     --task-definition churn-pipeline \
     --launch-type FARGATE \
     --network-configuration "awsvpcConfiguration={subnets=[subnet-xxx],securityGroups=[sg-xxx],assignPublicIp=ENABLED}"
   ```

## Configuration

All configurable values live in `config/config.yaml`. The S3 bucket can also be overridden at runtime via the `S3_BUCKET` environment variable — no code changes required.

```yaml
model:
  n_estimators: 100
  max_depth: 10
  random_state: 42
  test_size: 0.2

s3:
  bucket: my-churn-pipeline-bucket
  prefix: telco-churn
```

## Running tests

```bash
pytest tests/ -v
```

All tests can also be run inside the Docker container (see above).
