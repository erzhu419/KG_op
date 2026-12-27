"""Atomic, locked JSON checkpoints for source origins and whole replays."""
import fcntl
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_json(path, result):
    """Publish complete shards only, even if a cluster job is interrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".partial-", mode="w",
                            delete=False) as stream:
        try:
            json.dump(result, stream, sort_keys=True, allow_nan=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(stream.name, path)
        finally:
            Path(stream.name).unlink(missing_ok=True)


def checkpoint(path, compute):
    """Only one worker may compute a given item, even on overlapping restarts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            return json.loads(path.read_text())
        result = compute()
        write_json(path, result)
        return result
