FROM python:3.11-slim

WORKDIR /app

# Install dependencies before copying source so layer is cached on re-builds
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source
COPY config/ config/
COPY src/ src/
COPY tests/ tests/
COPY data/ data/
COPY pipeline.py .
COPY logging.yaml .

# Artifacts are written to /app/artifacts; mount a volume to retrieve them
RUN mkdir -p artifacts/data artifacts/models artifacts/metrics

# Run the full pipeline by default; override CMD to run tests instead
CMD ["python", "pipeline.py"]
