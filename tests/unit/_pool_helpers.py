"""Importable worker functions for spawn-pool tests (spawned children import by module name)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

KILLER = "999993_1999993"


def die_on_killer(key: str, inflight: Path, **_: Any) -> dict[str, Any]:
    """Stand-in for ``process_one``: the worker process dies hard on ``KILLER``."""
    (inflight / key).touch()
    if key == KILLER:
        os._exit(1)  # like an out-of-memory kill: no exception, the process is gone
    (inflight / key).unlink()
    return {"study_key": key, "passed": True, "errors": ""}
