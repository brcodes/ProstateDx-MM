"""Run the service: ``python -m prostatedx.serve`` (settings from ``PROSTATEDX_*`` env vars)."""

from __future__ import annotations

import os

import uvicorn

from prostatedx.serve.app import create_app


def main() -> None:
    """Start uvicorn on ``$PROSTATEDX_HOST:$PROSTATEDX_PORT`` (default 0.0.0.0:8000)."""
    uvicorn.run(
        create_app(),
        host=os.environ.get("PROSTATEDX_HOST", "0.0.0.0"),  # noqa: S104 (inside the container)
        port=int(os.environ.get("PROSTATEDX_PORT", "8000")),
        workers=1,
        access_log=False,  # our middleware logs PHI-safe request lines
        server_header=False,
    )


if __name__ == "__main__":
    main()
