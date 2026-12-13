"""Create a local Paper 1 review candidate in a NEW directory from the sealed release."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PAPER = Path("SC-OLH-KG/manuscript_v2_or")
REPLICATION = REPO / PAPER / "replication"
BASE = REPO / "OR_Submission_GP_FTA_Final_20261120/upload/code_and_data.zip"
PIN = "3f7993922581f3aab33dd4f612be93be17499880b0ffa65133991deace68da4a"
MANIFEST = "REPLICATION_MANIFEST.json"
ROOT_FILES = {
    "README_REPLICATION.md": "README_REVIEW.md", "U3_REPLAY.md": "U3_REVIEW_REPLAY.md",
    **{s: s for s in ("verify_decision_receipts.py", "verify_plan_b_readouts.py", "test_plan_b_replay.py",
                      "verify_archive_contrasts.py", "test_archive_contrasts.py",
                      "verify_controlled_truth_resolved.py", "test_controlled_truth_resolved.py")},
}
CONTROLLED_TRUTH_FILES = {
    f"SC-OLH-KG/paper_artifacts/v2_or_controlled_ab_v1/truth_resolved/{name}": name
    for name in ("diagnostics_resolved.json", "quarantined_reconciliation.json")
}


NEW_FIGURES = {
    str(PAPER / "figures" / f"{stem}.{fmt}")
    for stem in ("fig0_framework_overview", "fig_ec1_theorem_geometry")
    for fmt in ("pdf", "png")
}
FIGURES = {str(PAPER / "figures" / f"fig1_prospective_eckg.{fmt}") for fmt in ("pdf", "png")} | NEW_FIGURES


def allowed(key):
    return (key in ROOT_FILES or key in CONTROLLED_TRUTH_FILES or key in FIGURES or
            (Path(key).is_relative_to(PAPER) and
             (key.endswith(".tex") or key in {str(PAPER / "build_u4_tables_and_figures.py"),
                                              str(PAPER / "build_decision_comparisons.py"),
                                              str(PAPER / "split_review_pdf.py")})))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def records(root):
    return {p.relative_to(root).as_posix(): {"bytes": p.stat().st_size, "sha256": digest(p)}
            for p in sorted(root.rglob("*")) if p.is_file() and p != root / MANIFEST}


def build(out):
    require(digest(BASE) == PIN, "Base archive changed")
    require(not out.exists(), "Choose a new output directory")
    with TemporaryDirectory() as temp:
        root = Path(temp) / "base"
        with ZipFile(BASE) as original:
            original.extractall(root)
        meta = json.loads((root / MANIFEST).read_bytes())
        before = records(root)
        require(len(before) == len(meta["files"]) == 819 and all(
            {"relpath": r["relpath"], **before[r["relpath"]]} == r for r in meta["files"]
        ), "Base manifest mismatch")
        subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-i", HERE / "article.patch"],
                       cwd=root / PAPER, check=True)
        for dest, name in ROOT_FILES.items():
            shutil.copyfile(REPLICATION / name, root / dest)
        for dest, name in CONTROLLED_TRUTH_FILES.items():
            (root / dest).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(HERE / "controlled_truth_resolved" / name, root / dest)
        for dest in sorted(FIGURES):
            shutil.copyfile(HERE / "figures" / Path(dest).name, root / dest)
        after = records(root)
        require(set(after) == set(before) | set(ROOT_FILES) | set(CONTROLLED_TRUTH_FILES) | set(NEW_FIGURES),
                "Unexpected packaged files")
        changed = sorted(k for k in after if before.get(k) != after[k])
        for key in changed:
            require(allowed(key), f"Unexpected modification {key}")
        meta["files"] = [dict(relpath=k, **r) for k, r in after.items()]
        (root / MANIFEST).write_text(json.dumps(meta, indent=2) + "\n")
        result = Path(temp) / "code_and_data.zip"
        with ZipFile(result, "w") as archive:
            for key in sorted([*after, MANIFEST]):
                info = ZipInfo(key, date_time=(2026, 12, 12, 0, 0, 0))
                info.external_attr = 0o100644 << 16
                archive.writestr(info, (root / key).read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)
        out.mkdir(parents=True)
        shutil.copyfile(result, out / result.name)
        print(json.dumps(dict(archive=digest(result), manifest_files=len(after), changed=changed), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output.resolve())
