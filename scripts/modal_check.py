"""Report which Modal credentials are visible in this environment, without printing secrets.

Modal reads, in order: ``MODAL_TOKEN_ID`` / ``MODAL_TOKEN_SECRET`` env vars, then the active
profile in ``~/.modal.toml`` (written by ``make modal-setup``).
"""

from __future__ import annotations

import os
import sys
import tomllib
from pathlib import Path


def describe(name: str) -> str:
    """Describe an env var's presence and shape, never its value."""
    v = os.environ.get(name)
    if v is None:
        return "not set"
    issues = []
    if not v:
        issues.append("EMPTY")
    if v != v.strip():
        issues.append("leading/trailing whitespace or CR (Windows line ending?)")
    if v[:1] in "\"'":
        issues.append("starts with a quote (docker --env-file keeps quotes literally)")
    prefix = {"MODAL_TOKEN_ID": "ak-", "MODAL_TOKEN_SECRET": "as-"}.get(name, "")
    if v.strip() and prefix and not v.strip().strip("\"'").startswith(prefix):
        issues.append(f"does not start with '{prefix}'")
    return f"set, {len(v)} chars" + (f" — {'; '.join(issues)}" if issues else "")


def main() -> int:
    """Print a credentials summary; exit 1 if nothing usable is found."""
    ok = False
    for name in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_PROFILE"):
        print(f"{name}: {describe(name)}")
    if (
        os.environ.get("MODAL_TOKEN_ID", "").strip()
        and os.environ.get("MODAL_TOKEN_SECRET", "").strip()
    ):
        ok = True
    toml = Path.home() / ".modal.toml"
    if toml.is_file() and toml.stat().st_size:
        profiles = tomllib.loads(toml.read_text())
        active = [k for k, v in profiles.items() if isinstance(v, dict) and v.get("active")]
        print(f"~/.modal.toml: profiles {sorted(profiles)}; active {active or 'none'}")
        ok = ok or bool(profiles)
    else:
        print("~/.modal.toml: missing or empty (run `make modal-setup`)")
    print("OK: Modal credentials found" if ok else "No usable Modal credentials")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
