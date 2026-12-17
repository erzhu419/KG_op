"""SHA-256 inventories and durable, atomic per-artifact mirrors."""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Iterable

DEFAULT_ARCHIVE = Path("/home/erzhu419/.local/state/kg-op/paper5-archive")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_inventory(paths: Iterable[str | Path] | str | Path) -> dict[str, str]:
    """Keep input paths so artifacts with identical basenames remain distinct."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    return {name: sha256_file(name) for name in sorted(set(map(str, paths)))}


def _sync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def mirror_artifact(path: str | Path, mirror_dir: str | Path = DEFAULT_ARCHIVE,
                    *, relative_name: str | Path | None = None) -> Path:
    """Publish a verified copy via same-directory rename on a POSIX filesystem."""
    source = Path(path)
    root = Path(mirror_dir).resolve()
    name = Path(source.name if relative_name is None else relative_name)
    if name.is_absolute() or ".." in name.parts or not name.name:
        raise ValueError("archive names must be relative paths inside the mirror")
    destination = root / name
    directory = destination.parent.resolve()
    if not directory.is_relative_to(root) or destination.resolve() == source.resolve():
        raise ValueError("invalid mirror destination")
    expected = sha256_file(source)
    missing = []
    ancestor = directory
    while not ancestor.exists():
        missing.append(ancestor)
        ancestor = ancestor.parent
    directory.mkdir(parents=True, exist_ok=True)
    for created in reversed(missing):
        _sync_directory(created.parent)

    with NamedTemporaryFile(dir=directory, delete=False) as staging:
        temporary = Path(staging.name)
        try:
            with source.open("rb") as stream:
                shutil.copyfileobj(stream, staging)
            staging.flush()
            os.fsync(staging.fileno())
            if sha256_file(temporary) != expected:
                raise OSError("artifact changed or mirror failed SHA-256 verification")
            os.replace(temporary, destination)
            _sync_directory(directory)
        finally:
            temporary.unlink(missing_ok=True)
    return destination
