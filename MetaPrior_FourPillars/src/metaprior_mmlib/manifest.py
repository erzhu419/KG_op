"""Pinned metadata and the common boundary for reading and using templates."""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/mmlib100_manifest.json"
DATA_DIR = ROOT / "data/mmlib100"
DEFAULT_OUT = ROOT / "results/mmlib_dev"
MODES = ("fast_gate", "full_45cell")
MANIFEST_SHA256 = "3772db37f0ba7c6a97979af18c964e96ea2638b957fabed54b85683e466a0ffe"


def load_manifest() -> dict:
    """Public metadata only. Verify the committed split, including actual DAG keys."""
    raw = MANIFEST.read_bytes()
    if sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("MMLIB100 v2 manifest checksum mismatch")
    m = json.loads(raw)
    if m["manifest_version"] != 2 or len(m["templates"]) != 540:
        raise ValueError("expected the complete v2 manifest")
    halves = []
    for split, count, components in (("dev", 30, 8), ("confirm", 78, 25)):
        classes = set(m[split + "_classes"])
        rows = [row for row in m["templates"] if row["split"] == split]
        keys = {(row["class_id"], row["sibling_id"]) for row in rows}
        if (len(classes) != count or len(rows) != count * 5
                or keys != {(j, k) for j in classes for k in range(1, 6)}
                or len({r["dag_component_id"] for r in rows}) != components):
            raise ValueError(f"incomplete {split} split")
        halves.append(rows)
    for field in ("class_id", "filename", "sha256", "res_hash", "graph_hash",
                  "wl_graph_hash", "dag_component_id"):
        left, right = ({r[field] for r in half} for half in halves)
        if left & right:
            raise ValueError(f"cross-split collision in {field}")
    return m


def dev_templates() -> list[dict]:
    return [r for r in load_manifest()["templates"] if r["split"] == "dev"]


@lru_cache(maxsize=1)
def _index():
    return {row["filename"]: row for row in load_manifest()["templates"]}


def guard(template, *, allow_confirm=False, confirm_token=None) -> dict:
    """Recheck pinned identity on every use, including cache hits and parsed objects."""
    if isinstance(template, (str, Path)):
        name = Path(template).name
        meta = {}
    elif isinstance(template, dict):
        name, meta = template["filename"], template
    else:
        name = template.filename
        meta = dict(split=template.split, sha256=template.sha256)
    row = _index().get(name)
    if row is None:
        raise PermissionError(f"template absent from pinned manifest: {name}")
    if row["split"] != "dev" and not (
            allow_confirm is True and confirm_token == "CONFIRMATION_AUTHORIZED"):
        raise PermissionError(f"confirmation template is reserved: {name}")
    for key in ("sha256", "split", "class_id", "dag_component_id"):
        if key in meta and meta[key] != row[key]:
            raise PermissionError(f"template identity mismatch for {name} ({key})")
    return row.copy()


def verified_bytes(template, data_dir=DATA_DIR, *, allow_confirm=False, confirm_token=None):
    row = guard(template, allow_confirm=allow_confirm, confirm_token=confirm_token)
    path = Path(data_dir) / row["filename"]
    if isinstance(template, Path) or (isinstance(template, str) and Path(template).parent != Path(".")):
        path = Path(template)
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != row["sha256"]:
        if any(r["split"] == "confirm" and digest == r["sha256"] for r in _index().values()):
            raise PermissionError("unexpected confirmation data")
        raise ValueError(f"raw SHA-256 mismatch for {path}")
    return row, raw
