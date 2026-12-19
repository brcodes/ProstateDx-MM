"""``python -m prostatedx.preprocess``: see :mod:`prostatedx.preprocess.run`."""

import os
import sys

from prostatedx.preprocess.run import EXIT_STOPPED, main, process_one

__all__ = ["main", "process_one"]

if __name__ == "__main__":
    try:
        code = main()
    except KeyboardInterrupt:
        # workers were killed; leave without the interpreter's exit-time join of the worker
        # pool's threads, which could block on a worker stuck in uninterruptible I/O
        sys.stderr.write("interrupted; re-run the same command to resume\n")
        sys.stderr.flush()
        os._exit(130)
    if code == EXIT_STOPPED:
        # a worker survived SIGKILL: a normal exit would join it at interpreter shutdown and
        # hang, so leave without joining (outputs, logs and the run summary are already flushed)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    raise SystemExit(code)
