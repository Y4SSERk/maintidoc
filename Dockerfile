# MaintiDoc API image (core dependencies only: dev profile / external Ollama).
# For the TARGET profile with local models, build with: --build-arg EXTRAS="--extra ml"
FROM python:3.14-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
ARG EXTRAS=""
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project ${EXTRAS}
COPY src ./src
COPY alembic.ini ./
RUN uv sync --frozen --no-dev ${EXTRAS}

FROM python:3.14-slim
RUN useradd --create-home --uid 10001 maintidoc
WORKDIR /app
COPY --from=build --chown=maintidoc:maintidoc /app /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 LOG_JSON=true
USER maintidoc
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"
# Apply pending migrations, then serve.
CMD ["sh", "-c", "alembic upgrade head && uvicorn maintidoc.api.app:app --host 0.0.0.0 --port 8000 --workers 1"]
