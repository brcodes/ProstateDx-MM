# ProstateDx-MM images. Targets: dev (now; also the Modal training image, since PyPI torch
# wheels bundle CUDA). Planned: serve (CPU, slim, non-root, no torch), gc (Grand Challenge). Always built for linux/amd64 (no torch wheels for macOS x86_64).
# TODO(P6): pin base images by digest.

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

FROM base AS dev
# Dependencies first (cached layer), then the project. No BuildKit-only syntax, so Modal's
# image builder (Image.from_dockerfile) can build this same file.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project
COPY . .
RUN uv sync --frozen
RUN git config --global --add safe.directory /workspace
CMD ["bash"]
