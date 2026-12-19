"""Importable worker functions for spawn-pool tests (spawned children import by module name)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

KILLER = "999993_1999993"


def die_on_killer(key: str, inflight: Path, **_: Any) -> dict[str, Any]:
    """Stand-in for ``process_one``: the worker process dies hard on ``KILLER``."""
    (inflight / key).touch()
    if key == KILLER:
        time.sleep(0.2)  # let neighbours get in flight, so they are suspects too
        os._exit(1)  # like an out-of-memory kill: no exception, the process is gone
    time.sleep(0.5)  # still running when the killer dies
    (inflight / key).unlink()
    return {"study_key": key, "passed": True, "errors": ""}


def report_pid(key: str, inflight: Path, **_: Any) -> dict[str, Any]:
    """Stand-in for ``process_one`` that records which worker process ran the study."""
    return {"study_key": key, "passed": True, "errors": "", "pid": os.getpid()}


def hang_on_killer(key: str, inflight: Path, **_: Any) -> dict[str, Any]:
    """Stand-in for ``process_one`` that hangs forever on ``KILLER`` (like a stuck read)."""
    import json

    (inflight / key).write_text(json.dumps({"pid": os.getpid(), "started": time.monotonic()}))
    if key == KILLER:
        time.sleep(3600)
    time.sleep(0.3)
    (inflight / key).unlink()
    return {"study_key": key, "passed": True, "errors": ""}


def hang_without_marker(key: str, inflight: Path, **_: Any) -> dict[str, Any]:
    """Hangs before writing its in-flight marker (e.g. blocked on a stalled drive); leaves its
    pid next to the marker folder so the test can check it was killed."""
    (inflight.parent / f"{key}.pid").write_text(str(os.getpid()))
    time.sleep(3600)
    return {"study_key": key, "passed": True, "errors": ""}
