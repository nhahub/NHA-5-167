# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/.ultralytics \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgl1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-docker.txt pyproject.toml ./
RUN pip install --upgrade pip && \
    pip install -r requirements-docker.txt && \
    pip uninstall -y opencv-python || true && \
    pip install --no-deps --force-reinstall "opencv-python-headless>=4.10.0"

COPY src/ ./src/
COPY app/ ./app/
COPY configs/ ./configs/
COPY scripts/ ./scripts/
COPY docs/ ./docs/
COPY models/ ./models/
COPY data/samples/ ./data/samples/
COPY outputs/evaluations/ ./outputs/evaluations/
COPY outputs/benchmarks/ ./outputs/benchmarks/
COPY outputs/samples/ ./outputs/samples/
COPY .streamlit/ ./.streamlit/

RUN pip install --no-build-isolation --no-deps -e . && \
    mkdir -p /app/tmp /app/outputs/samples /tmp/.ultralytics && \
    useradd --create-home --shell /bin/bash appuser && \
    chown -R appuser:appuser /app /tmp/.ultralytics

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
