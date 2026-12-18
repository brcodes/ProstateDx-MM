"""``python -m prostatedx.preprocess``: see :mod:`prostatedx.preprocess.run`."""

from prostatedx.preprocess.run import main, process_one

__all__ = ["main", "process_one"]

if __name__ == "__main__":
    raise SystemExit(main())
