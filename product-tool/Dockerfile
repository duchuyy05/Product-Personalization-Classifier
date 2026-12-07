# Build from repository root:
# docker build --platform linux/amd64 -f product-tool/Dockerfile -t USER/product-personalizer:VERSION .
ARG BASE_IMAGE=pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime
FROM ${BASE_IMAGE}

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    USE_TF=0 USE_FLAX=0 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1 \
    APP_MODE=http WORKER_MODE=real WORKER_MAX_GPUS=1 WORKER_BODY_ENABLED=1 \
    WORKER_DATA_DIR=/data HTTP_HOST=0.0.0.0 PORT=8000

WORKDIR /app
COPY product-tool/backend/requirements.txt /app/requirements.txt
RUN python -m pip install --no-cache-dir -r /app/requirements.txt
COPY multimodel_product_core.py /app/multimodel_product_core.py
COPY product-tool/backend /app/backend
RUN useradd --create-home --uid 10001 worker && mkdir -p /data && chown -R worker:worker /data /app
# RunPod mounted volumes commonly start root-owned. Default runtime ownership is
# compatible with those mounts; operators may use --user 10001 after preparing
# writable volume permissions for that UID.
LABEL org.opencontainers.image.version="0.1.6"
VOLUME ["/data"]
EXPOSE 8000
CMD ["python", "-m", "backend"]
