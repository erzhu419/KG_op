"""Authenticate both release archives and all raw files before installing any."""
import argparse
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metaprior_mmlib.manifest import DATA_DIR, load_manifest


def check(data, expected, name):
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {name}")
    return data


def install(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        f.write(raw)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def fetch(archive, directory):
    m = load_manifest()
    if archive.exists():
        outer = archive.read_bytes()
    else:
        with urlopen(m["release_url"], timeout=120) as request:
            outer = request.read()
    check(outer, m["outer_zip_sha256"], archive)
    with ZipFile(BytesIO(outer)) as z:
        member, = [n for n in z.namelist() if Path(n).name == "MMLIB100.zip"]
        inner = check(z.read(member), m["inner_mmlib100_zip_sha256"], member)
    # The distribution audit is byte-only. Do not parse or simulate any template.
    files = {}
    with ZipFile(BytesIO(inner)) as z:
        members = {Path(n).name: n for n in z.namelist() if n.endswith(".mm")}
        for row in m["templates"]:
            name = row["filename"]
            files[name] = check(z.read(members[name]), row["sha256"], name)
    if not archive.exists():
        install(archive, outer)
    for name, raw in files.items():
        path = directory / name
        if not path.exists() or path.read_bytes() != raw:
            install(path, raw)
    print(f"Verified both archives and {len(files)} MMLIB100 v2.1 files in {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=DATA_DIR / "MMLIB_v2_1.zip")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    fetch(args.zip, args.data_dir)
