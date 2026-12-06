# Single-image build for Azure Web App for Containers (one container, one public port).
#   - Next.js (standalone) listens on $PORT (3000) and proxies /api/* to FastAPI
#   - FastAPI (uvicorn) listens on 127.0.0.1:8000, reachable only from inside the container
# For local development run the two apps directly (see README).

# ---- Stage 1: build the Next.js frontend ----
FROM node:22-slim AS frontend-build
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
# Rewrites are resolved at build time: /api/* -> the FastAPI process in this same container.
ENV BACKEND_URL=http://127.0.0.1:8000 \
    NEXT_PUBLIC_APP_NAME="Interpretation of non-coding genome using deep learning and large language model (LLM)" \
    NEXT_PUBLIC_APP_NAME_SHORT="Non-coding genome LLM"
RUN npm run build

# ---- Stage 2: Python runtime + the built frontend ----
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    NODE_ENV=production \
    PORT=3000 \
    HOSTNAME=0.0.0.0

# Node runtime only (the frontend is already built) — copied from the build stage.
COPY --from=frontend-build /usr/local/bin/node /usr/local/bin/node

WORKDIR /app
COPY backend/requirements.txt backend/requirements.txt
# torch comes from PyPI as the CUDA build, which is several gigabytes and
# useless here: inference is CPU-only by design. The CPU index gives the same
# version at a fraction of the size, so it is installed first and pip then
# treats the requirement as already satisfied.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 \
    && pip install -r backend/requirements.txt

COPY backend/app backend/app
COPY backend/schema.sql backend/schema.sql
# The model architecture, from the training project itself rather than a copy,
# so the served model can never drift from the one that was trained. This is
# the only part of research/ that enters the image (.dockerignore excludes the
# rest: genome data, checkpoints and a venv with the CUDA torch in it).
COPY research/src/logo logo
ENV PYTHONPATH=/app:/app/backend
# Run *metadata* is baked in -- the JSON the dashboard reads, about 0.6 MB, so
# the research pages have something to render on a platform with no volume to
# mount. Checkpoints, genome data and logs are not here: .dockerignore keeps
# them out. To serve a different set of runs, mount them and override
# P8_RUNS_DIR (see DEPLOY.md); the mount wins over what is baked in.
ENV P8_RUNS_DIR=/app/runs
COPY research/runs /app/runs
# The classifier is pulled from Hugging Face at start-up into this cache, which
# must be writable by appuser. No model weights are baked into the image.
ENV HF_HOME=/app/.cache/huggingface
COPY --from=frontend-build /frontend/public frontend/public
COPY --from=frontend-build /frontend/.next/standalone frontend/
COPY --from=frontend-build /frontend/.next/static frontend/.next/static
COPY start.sh /app/start.sh
RUN sed -i 's/\r$//' /app/start.sh && chmod +x /app/start.sh \
    && mkdir -p /app/runs /app/.cache/huggingface \
    && useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 3000
CMD ["/app/start.sh"]
