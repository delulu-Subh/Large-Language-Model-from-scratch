FROM node:20-slim AS frontend-build

WORKDIR /app/frontend
COPY frontend/package.json ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MINIGPT_CHECKPOINT=/app/checkpoint_50mb.pt \
    MINIGPT_TOKENIZER=/app/tokenizer.json \
    MINIGPT_DB_PATH=/data/minigpt.sqlite3 \
    MINIGPT_DEVICE=cpu \
    TORCH_HOME=/data/torch \
    XDG_CACHE_HOME=/data/cache

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-runtime.txt ./
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.0" \
    && python -m pip install --no-cache-dir -r requirements-runtime.txt

COPY . ./
COPY --from=frontend-build /app/frontend/dist /app/frontend/dist

RUN useradd --system --create-home --uid 10001 minigpt \
    && mkdir -p /data/torch /data/cache \
    && chown -R minigpt:minigpt /app /data

USER minigpt

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
