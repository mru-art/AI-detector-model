# S.C.R.A.M backend: FastAPI + PyTorch (CPU build)
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# 1. PyTorch first (CPU wheels, much smaller than the default CUDA ones). This layer is cached
#    so code changes don't download PyTorch again.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 2. The rest of the dependencies
COPY requirements.txt .
RUN pip install -r requirements.txt

# 3. The app. Runs as a normal user, not root.
COPY . .
RUN useradd --system --uid 10001 --no-create-home scram \
    && mkdir -p /data/uploads \
    && chown -R scram:scram /data \
    && chmod +x /app/docker-entrypoint.sh
USER scram

ENV UPLOAD_DIR=/data/uploads \
    MODEL_PATH=/models/best_model.pth

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

ENTRYPOINT ["/app/docker-entrypoint.sh"]
