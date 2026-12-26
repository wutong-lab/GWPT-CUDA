"""Advisory single-writer lock for a run directory on POSIX systems."""
import fcntl
from pathlib import Path


def acquire(out):
    out = Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    stream = out.with_name(out.name + ".lock").open("a")
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        stream.close()
        raise RuntimeError(f"another process owns the run directory {out}") from error
    return stream
