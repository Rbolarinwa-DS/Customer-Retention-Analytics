
# Python runtime
FROM python:3.11-slim

# Python environment settings
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Application working directory
WORKDIR /workspace

# Copy dependency definitions first
COPY backend/requirements.txt /workspace/backend/requirements.txt

# Install production dependencies
# BuildKit cache preserves downloaded packages between builds
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install \
    --timeout 1200 \
    --retries 20 \
    --disable-pip-version-check \
    --index-url https://pypi.org/simple \
    -r /workspace/backend/requirements.txt

# Copy FastAPI application
COPY backend/app /workspace/backend/app

# Copy trained ML model and metadata
COPY backend/retainiq_artifacts /workspace/backend/retainiq_artifacts

# Copy datasets required by the analytics endpoint
COPY telecom_demographics.csv /workspace/telecom_demographics.csv
COPY telecom_usage.csv /workspace/telecom_usage.csv

# Set application directory
WORKDIR /workspace/backend

# Expose FastAPI port
EXPOSE 8000

# Start the API
CMD ["sh", "-c", "python -m uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]