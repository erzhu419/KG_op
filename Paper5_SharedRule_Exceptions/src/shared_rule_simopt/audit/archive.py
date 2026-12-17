"""SHA-256 inventories and durable, atomic per-artifact mirrors."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Iterable

DEFAULT_ARCHIVE = Path("/home/erzhu419/.local/state/kg-op/paper5-archive")
REPO_ROOT = Path(__file__).resolve().parents[3]
PHASE0_ARTIFACTS = (
    "docs/theory_proofs_v1.md",
    "docs/P0_G_LITERATURE_PRIORITY_MATRIX.md",
    "docs/PHASE0_DES_OBSERVABILITY_REPORT.md",
    "docs/phase0_des_pilot_summary.json",
    "workflow/ROADMAP.md",
)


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


def _verify_bundle(bundle: Path, manifest: bytes, hashes: dict[str, str]) -> None:
    if bundle.is_symlink() or not bundle.is_dir():
        raise OSError(f"Invalid archive directory {bundle}")
    for name, expected in {**hashes, "manifest.json": hashlib.sha256(manifest).hexdigest()}.items():
        path = bundle / name
        if path.resolve() != path or sha256_file(path) != expected:
            raise OSError(f"Archive SHA-256 verification failed for {path}")


def publish_phase0_archive(archive_dir: str | Path = DEFAULT_ARCHIVE, *,
                           repo_root: str | Path = REPO_ROOT) -> Path:
    """Snapshot the five Git blobs at one commit, independent of local edits.

    Readers see the entire verified bundle atomically. Re-publication checks
    the old version against Git, preserving any discrepancy for inspection.
    """
    git = ["git", "-C", str(repo_root)]
    commit = subprocess.check_output([*git, "rev-parse", "--verify", "HEAD^{commit}"],
                                     text=True).strip()
    blobs = {name: subprocess.check_output([*git, "cat-file", "blob", f"{commit}:./{name}"])
             for name in PHASE0_ARTIFACTS}
    hashes = {name: hashlib.sha256(blob).hexdigest() for name, blob in blobs.items()}
    inventory = {"schema_version": 1, "commit": commit, "sha256": hashes}
    manifest = (json.dumps(inventory, indent=2, sort_keys=True) + "\n").encode()
    root = Path(archive_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    bundle = root / f"phase0_{commit[:8]}"
    if not bundle.exists():
        with TemporaryDirectory(dir=root, prefix=f".{bundle.name}.") as temporary:
            staging = Path(temporary)
            for name, blob in {**blobs, "manifest.json": manifest}.items():
                path = staging / name
                path.parent.mkdir(exist_ok=True)
                with path.open("xb") as output:
                    output.write(blob)
                    output.flush()
                    os.fsync(output.fileno())
                _sync_directory(path.parent)
            _verify_bundle(staging, manifest, hashes)
            staging.rename(bundle)
            _sync_directory(root)
    _verify_bundle(bundle, manifest, hashes)
    return bundle


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Publish and verify the committed Phase 0 bundle")
    parser.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE)
    args = parser.parse_args(argv)
    bundle = publish_phase0_archive(args.archive_dir)
    print(bundle)
    print((bundle / "manifest.json").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
