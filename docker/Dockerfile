# ProstateDx-MM images. Targets:
#   dev   - everything (also the Modal training image, since PyPI torch wheels bundle CUDA)
#   serve - CPU inference service: slim, non-root, no torch (uv group `serve` only)
# Planned: gc (Grand Challenge format, local only). Always built for linux/amd64 (no torch
# wheels for macOS x86_64).
# TODO(WS6): pin base images by digest (`docker buildx imagetools inspect <image:tag>` on the
# Mac; the cloud sessions cannot reach Docker Hub).

ARG PYTHON_VERSION=3.12
FROM ghcr.io/astral-sh/uv:0.11.32 AS uv

FROM python:${PYTHON_VERSION}-slim-bookworm AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH
COPY --from=uv /uv /uvx /usr/local/bin/
RUN apt-get update \
 && apt-get install -y --no-install-recommends git make ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace

# ------------------------------------------------------------------------------------- serve
FROM python:${PYTHON_VERSION}-slim-bookworm AS serve-build
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_CACHE=1 UV_PROJECT_ENVIRONMENT=/opt/venv
COPY --from=uv /uv /usr/local/bin/
WORKDIR /build
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --only-group serve --no-install-project

FROM python:${PYTHON_VERSION}-slim-bookworm AS serve
ARG GIT_SHA=unknown
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app/src \
    PROSTATEDX_GIT_SHA=${GIT_SHA} \
    PROSTATEDX_MODEL_DIR=/model \
    PROSTATEDX_WORK_DIR=/tmp/work \
    MPLCONFIGDIR=/tmp/mpl \
    HOME=/tmp
RUN groupadd --system --gid 10001 pdx && useradd --system --uid 10001 --gid pdx --no-create-home pdx
COPY --from=serve-build /opt/venv /opt/venv
COPY src /app/src
COPY configs/sequence_maps /app/configs/sequence_maps
WORKDIR /app
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=4).status != 200)"]
CMD ["python", "-m", "prostatedx.serve"]

# --------------------------------------------------------------------------------------- dev
# KEEP THIS STAGE LAST: Modal's Image.from_dockerfile has no `target` option, so it runs jobs in
# the final stage (tests/unit/test_modal_app.py checks this).
FROM base AS dev
# Dependencies first (cached layer), then the project. No BuildKit-only syntax, so Modal's
# image builder (Image.from_dockerfile) can build this same file.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project
COPY . .
RUN uv sync --frozen
RUN git config --global --add safe.directory /workspace
CMD ["bash"]
