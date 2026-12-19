"""``python -m prostatedx.preprocess``: see :mod:`prostatedx.preprocess.run`."""

import os
import sys

from prostatedx.preprocess.run import EXIT_STOPPED, main, process_one

__all__ = ["main", "process_one"]

if __name__ == "__main__":
    code = main()
    if code == EXIT_STOPPED:
        # a worker survived SIGKILL: a normal exit would join it at interpreter shutdown and
        # hang, so leave without joining (outputs, logs and the run summary are already flushed)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    raise SystemExit(code)
