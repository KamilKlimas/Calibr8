# syntax=docker/dockerfile:1

FROM ghcr.io/astral-sh/uv:0.12.5 AS uv

FROM node:24-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci
COPY web ./
RUN npm run build

FROM python:3.13-slim AS builder
COPY --from=uv /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0
WORKDIR /app

RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev --extra api --no-install-project

COPY pyproject.toml uv.lock README.md LICENSE .python-version ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra api --no-editable

FROM python:3.13-slim AS runtime
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/uploads /app/demo /app/models /app/models_valorant \
        /app/data /app/matches \
    && chown -R app:app /app
COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --from=web --chown=app:app /web/dist /app/web/dist
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    WINPROB_ROOT=/app \
    WINPROB_UPLOADS_DIR=/app/uploads
WORKDIR /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/ping', timeout=4)"]
CMD ["uvicorn", "winprob.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
