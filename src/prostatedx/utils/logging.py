"""PHI-safe structured JSON logging.

Library code logs through :func:`get_logger`; never ``print``. Identifiers that could be
PHI (patient IDs, study IDs, DICOM UIDs, names, dates) must pass through :func:`safe_id`
before they reach a log line.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
from typing import Any

_SALT_ENV = "PROSTATEDX_LOG_SALT"
_CONFIGURED = False


def safe_id(value: object, *, length: int = 12) -> str:
    """Return a short, salted, one-way hash of an identifier for logging.

    The salt comes from ``$PROSTATEDX_LOG_SALT`` (default: a fixed project string), so the
    same ID maps to the same token within a deployment but cannot be reversed from logs.
    """
    salt = os.environ.get(_SALT_ENV, "prostatedx-mm")
    digest = hashlib.sha256(f"{salt}:{value}".encode()).hexdigest()
    return f"id_{digest[:length]}"


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_logger(name: str) -> logging.Logger:
    """Return a logger that writes one JSON object per line to stderr."""
    global _CONFIGURED
    if not _CONFIGURED:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(_JsonFormatter())
        root = logging.getLogger("prostatedx")
        root.addHandler(handler)
        root.setLevel(os.environ.get("PROSTATEDX_LOG_LEVEL", "INFO"))
        root.propagate = False
        _CONFIGURED = True
    return logging.getLogger(name if name.startswith("prostatedx") else f"prostatedx.{name}")


def log_fields(**fields: Any) -> dict[str, Any]:
    """Helper for ``logger.info(msg, extra=log_fields(k=v))``."""
    return {"fields": fields}
