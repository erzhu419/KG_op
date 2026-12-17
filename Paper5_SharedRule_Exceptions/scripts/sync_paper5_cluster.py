#!/usr/bin/env python3
"""Stage the Paper 5 package and upload its code through scheduleurm."""

import argparse
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STAGE = Path("/home/erzhu419/.local/state/kg-op/paper5-cluster-stage")
REMOTE_ROOT = "/home/zhengliang01/scheduleurm_work/Paper5_SharedRule_Exceptions"
REMOTE = "zhengliang01@202.197.46.16"
TRANSPORT = Path("/home/erzhu419/mine_code/scheduleurm/skill/transport_exec.py")
SSH = ["ssh", "-o", "ConnectTimeout=30", "-o", "BatchMode=yes", "-J", "jtl110gpu"]
STAMP = Path("DEPLOYED_COMMIT.txt")
DEPLOY_PATHS = ("src", "tests", "docs", "scripts", "pyproject.toml")


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


def _files(*, include_untracked: bool = False) -> list[Path]:
    extra = ("--others", "--exclude-standard") if include_untracked else ()
    names = _git("ls-files", "-z", "--cached", *extra, "--", *DEPLOY_PATHS)
    files = []
    for name in names.split("\0"):
        path = Path(name)
        if not name or name.endswith(".pyc") or {
            "__pycache__", ".pytest_cache", "workflow"
        }.intersection(path.parts):
            continue
        source = ROOT / path
        if source.resolve() != source:
            raise SystemExit(f"Refusing to stage a symbolic link: {path}")
        if source.is_file():
            files.append(path)
    return sorted(files)


def _stage(files: list[Path], stamp: bytes) -> None:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    for path in files:
        target = STAGE / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / path, target)
    (STAGE / STAMP).write_bytes(stamp)


def _upload(files: list[Path]) -> None:
    transport = [sys.executable, str(TRANSPORT)]
    subprocess.run(transport + ["--", *SSH, REMOTE, shlex.join(["mkdir", "-p", REMOTE_ROOT])],
                   stdin=subprocess.DEVNULL, check=True)
    listing = "".join(f"{path}\0" for path in [*files, STAMP])
    subprocess.run(transport + ["--bulk", "--", "rsync", "-a", "--from0", "--files-from=-",
                                "-e", shlex.join(SSH), f"{STAGE}/", f"{REMOTE}:{REMOTE_ROOT}/"],
                   input=listing, text=True, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Preview without staging or uploading")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="Include tracked changes and non-ignored untracked deployment files")
    args = parser.parse_args()
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no", "--", ".")
                 or _git("ls-files", "-z", "--others", "--exclude-standard", "--", *DEPLOY_PATHS))
    if dirty and not args.allow_dirty:
        parser.error("Paper 5 has tracked changes or untracked deployment files. "
                     "Use --allow-dirty to proceed.")
    commit = _git("rev-parse", "HEAD").strip()
    stamp = (commit + "\n").encode("ascii")
    files = _files(include_untracked=dirty)
    size = sum((ROOT / path).stat().st_size for path in files) + len(stamp)
    print(json.dumps({"files": len(files) + 1, "bytes": size, "commit": commit, "dirty": dirty,
                      "local_stage": str(STAGE), "remote_root": REMOTE_ROOT, "download_bytes": 0}),
          flush=True)
    if not args.dry_run:
        _stage(files, stamp)
        _upload(files)


if __name__ == "__main__":
    main()
