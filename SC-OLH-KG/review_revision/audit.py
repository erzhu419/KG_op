"""Audit a fresh verify.sh extraction, including both halves of the typeset article."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import fitz

import layout_env

from build import (BASE, PIN, PAPER, REPO, MANIFEST, ROOT_FILES, CONTROLLED_TRUTH_FILES,
                   NEW_FIGURES, allowed, digest, require)

sys.path.insert(0, str(REPO / PAPER))
from export_review_supplement import STRICT_LEAK_RE


def check_zip(path):
    require(digest(BASE) == PIN, "Original release changed")
    with ZipFile(BASE) as base, ZipFile(path) as z:
        names = z.namelist()
        require(len(names) == len(set(names)) == 832, "Duplicate or missing files")
        meta = json.loads(z.read(MANIFEST))
        require({row["relpath"] for row in meta["files"]} == set(names) - {MANIFEST}, "Manifest keys")
        require(set(names) == set(base.namelist()) | set(ROOT_FILES) | set(CONTROLLED_TRUTH_FILES) | set(NEW_FIGURES),
                "Unexpected membership")
        for field in ("experiment_execution_sha256", "review_supplement_python_sha256"):
            require(meta[field] == json.loads(base.read(MANIFEST))[field], field)
        changed = []
        for key in names:
            if key == MANIFEST:
                continue
            if key not in base.namelist() or z.read(key) != base.read(key):
                require(allowed(key), key)
                changed.append(key)
            if key.endswith((".py", ".json", ".md", ".tex", ".csv", ".txt", ".lean", ".bib")):
                require(not STRICT_LEAK_RE.search(z.read(key).decode("utf-8")), f"Review identifier in {key}")
        return dict(manifest_files=len(names)-1, added=sorted(set(names)-set(base.namelist())),
                    modified_or_added=changed, removed=[], scientific_files_changed=0)


def delta(a, b, path=""):
    if isinstance(a, dict):
        require(isinstance(b, dict) and a.keys() == b.keys(), path)
        for k in a:
            yield from delta(a[k], b[k], path + "/" + k)
    elif isinstance(a, list):
        for i, pair in enumerate(zip(a, b, strict=True)):
            yield from delta(*pair, path + "/" + str(i))
    elif a != b:
        require(isinstance(a, float) and isinstance(b, float) and abs(a-b) <= 2e-12, path)
        require(path.endswith(("/p50", "/p75", "/mean_voi_refine", "/mean_query_l2_from_sq")), path)
        yield dict(path=path, supplied=a, reconstructed=b, absolute_error=abs(a-b))


def check_numbers(run):
    results = json.loads((run / "replay.json").read_bytes())
    archive = json.loads((run / "archive.json").read_bytes())
    decisions = json.loads((run / "decisions.json").read_bytes())
    controlled_truth = json.loads((run / "controlled_truth.json").read_bytes())
    require(controlled_truth.get("status") == "PASS", "Controlled truth verification")
    require(decisions.get("status") == "PASS", "Decision receipts")
    require(results.get("status") == archive.get("status") == "PASS", "Offline replay status")
    require(archive["n_tasks"] == 86 and archive["streams_per_arm"] == 172, "Archive panel")
    orig = run / "extracted/SC-OLH-KG/paper_artifacts"
    b1 = Path("v2_or_plan_b_fair_single_slot_v1/summary.json")
    b2 = Path("v2_or_plan_b_facsize_diagnostics_v1/summary.json")
    for path in (b1, b2.with_name("step_telemetry_by_arm.csv")):
        require(digest(orig / path) == digest(run / "plan_b" / path), str(path))
    diffs = list(delta(json.loads((orig / b2).read_bytes()),
                       json.loads((run / "plan_b" / b2).read_bytes())))
    require(len(diffs) <= 5, "More than five rounded fields")
    return dict(**results, decisions=decisions, controlled_truth=controlled_truth, b2_rounding=diffs,
                archive_tasks=archive["n_tasks"], archive_streams_per_arm=archive["streams_per_arm"])


def check_assets(run):
    def asset_hashes(root):
        return {str(p.relative_to(root)): digest(p) for sub in ("tables", "figures")
                for p in (root / sub).rglob("*") if p.is_file()}

    root = run / "report"
    rebuilt = {str(p.relative_to(root)): digest(p) for p in root.rglob("*") if p.is_file()}
    require(rebuilt == asset_hashes(run / "extracted" / PAPER), "Changed table or figure bytes")
    files = Counter(Path(p).suffix for p in rebuilt)
    require(files == {".tex": 29, ".pdf": 5, ".png": 5}, "Unexpected figure/table count")
    return files


def check_pins():
    candidate = REPO / "OR_Submission_GP_FTA_Candidate_20261212"
    files = ("code_and_data.zip", "manuscript.pdf", "electronic_companion.pdf")
    checks = (candidate / "SHA256SUMS").read_text().splitlines()
    require(checks == [f"{digest(candidate / 'upload' / name)}  {name}" for name in files],
            "Candidate checksums")
    return checks


def remote_destination(doc, link):
    # get_links() can return (0, 0) for GoToR even when /D has explicit coordinates.
    obj = doc.xref_object(link["xref"])
    match = re.search(r"/D\s*\[\s*(\d+)\s*/XYZ\s+(\S+)\s+(\S+)\s+\S+\s*\]", obj)
    require(match and int(match[1]) == link["page"], ("Invalid remote /D", link))
    return fitz.Point(float(match[2]), float(match[3]))


def links(page):
    result = []
    for link in page.get_links():
        if link["kind"] == fitz.LINK_GOTOR:
            link["to"] = remote_destination(page.parent, link)
        result.append({k: v for k, v in link.items() if k not in ("xref", "id")})
    return result


def pdf_differences(ref_file, rebuilt_file):
    with fitz.open(ref_file) as ref, fitz.open(rebuilt_file) as new:
        count = min(len(ref), len(new))
        differences = dict(page_count=len(ref) != len(new), bookmarks=ref.get_toc() != new.get_toc(),
                           size=[], text=[], render=[], links=[])
        for i in range(count):
            a, b = ref[i], new[i]
            if a.rect != b.rect:
                differences["size"].append(i + 1)
            if a.get_text() != b.get_text():
                differences["text"].append(i + 1)
            if a.get_pixmap().digest != b.get_pixmap().digest:
                differences["render"].append(i + 1)
            if links(a) != links(b):
                differences["links"].append(i + 1)
        return dict(reference_pages=len(ref), rebuilt_pages=len(new), pages_compared=count,
                    exact=not any(differences.values()), differences=differences)


def check_candidate(run):
    published = REPO / "OR_Submission_GP_FTA_Candidate_20261212/upload"
    rebuilt = run / "upload"
    documents = {name: pdf_differences(published / name, rebuilt / name)
                 for name in ("manuscript.pdf", "electronic_companion.pdf")}
    return dict(documents=documents, exact=all(d["exact"] for d in documents.values()),
                pages_compared=sum(d["pages_compared"] for d in documents.values()))


def check_archive_identity(run):
    ref = REPO / "OR_Submission_GP_FTA_Candidate_20261212/upload/code_and_data.zip"
    actual = digest(run / "upload/code_and_data.zip")
    require(digest(ref) == actual, "Candidate archive mismatch")
    return actual


def check_pdf(run):
    source = run / "extracted" / PAPER
    log = (source / "main_or.log").read_text(errors="replace")
    require(not re.search("Overfull|undefined|multiply defined|Rerun to get|Fatal error", log), "TeX log")
    require("Warning--" not in (run / "bib.log").read_text(), "BibTeX")
    names = ("manuscript.pdf", "electronic_companion.pdf")
    results = {}
    with fitz.open(source / "main_or.pdf") as full:
        starts = [p.number for p in full if "Electronic Companion: Notation" in p.get_text()]
        require(len(starts) == 1 and starts[0] > 0, "Unexpected companion boundary")
        lengths = (starts[0], len(full) - starts[0])
        for i, name in enumerate(names):
            counts = Counter()
            with fitz.open(run / "upload" / name) as doc:
                require(len(doc) == lengths[i] and not doc.metadata["author"], name)
                for page in doc:
                    text = page.get_text()
                    source_page = full[i * starts[0] + page.number]
                    require(text == source_page.get_text() and "??" not in text, (name, page.number))
                    require(not STRICT_LEAK_RE.search(text), (name, page.number, "review identifiers"))
                    for link, original in zip(page.get_links(), source_page.get_links(), strict=True):
                        require(link["from"] == original["from"], ("Link rectangle", name, page.number, link))
                        kind = link["kind"]
                        if kind == fitz.LINK_URI:
                            counts["uri"] += 1
                            require(original["kind"] == kind and link["uri"] == original["uri"]
                                    and link["uri"].startswith("https://"), link)
                        else:
                            target = 1 - i if kind == fitz.LINK_GOTOR else i
                            require(kind in (fitz.LINK_GOTO, fitz.LINK_GOTOR) and
                                    0 <= link["page"] < lengths[target], link)
                            dest = link["page"] + target * starts[0]
                            require(original["kind"] in (fitz.LINK_NAMED, fitz.LINK_GOTO)
                                    and original["page"] == dest, ("Wrong target page", name, link, original))
                            expected = original.get("to", fitz.Point(0, 0))
                            if original["kind"] == fitz.LINK_GOTO:
                                expected = expected * ~full[dest].transformation_matrix
                            if kind == fitz.LINK_GOTOR:
                                require(link["file"] == names[1-i], link)
                                actual = remote_destination(doc, link)
                                counts["companion_file"] += 1
                            else:
                                actual = link["to"] * ~doc[link["page"]].transformation_matrix
                                counts["internal"] += 1
                            tolerance = 0.01 if kind == fitz.LINK_GOTOR else 0.1
                            require(all(abs(a - b) <= tolerance for a, b in zip(actual, expected)),
                                    ("Wrong /XYZ", name, page.number + 1, link["xref"], actual, expected))
                require(all(1 <= page <= lengths[i] for _, _, page in doc.get_toc()), name)
                results[name] = dict(pages=len(doc), links=counts, bookmarks=len(doc.get_toc()))
    return results


def run_checks(root, portable):
    results, stages = {}, {}

    def check(name, fn):
        try:
            value = fn()
        except Exception as exc:
            stages[name] = {"status": "FAIL", "reason": str(exc)}
            return None
        stages[name] = {"status": "PASS"}
        return value

    results["candidate_checksums"] = check("candidate_checksums", check_pins)
    results["archive"] = check("manifest_and_scope", lambda: check_zip(root / "upload/code_and_data.zip"))
    archive_sha = check("zip_identity", lambda: check_archive_identity(root))
    results["numbers"] = check("offline_statistics", lambda: check_numbers(root))
    assets = check("table_and_figure_bytes", lambda: check_assets(root))
    if results["numbers"] is not None:
        results["numbers"]["byte_compared"] = assets
    results["pdf"] = check("split_integrity", lambda: check_pdf(root))
    results["candidate"] = check("original_pdf_identity", lambda: check_candidate(root))
    if results["candidate"]:
        results["candidate"]["zip_sha256"] = archive_sha
        if not results["candidate"]["exact"]:
            stages["original_pdf_identity"]["status"] = "FAIL"
    # Generated format images and font maps can differ even when every page matches.
    # Record the differences without using environment similarity as proof of PDF identity.
    def environment():
        snapshot = layout_env.snapshot(root / "extracted" / PAPER)
        (root / "layout-current.json").write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n")
        return layout_env.compare(snapshot)

    results["environment"] = check("layout_inventory", environment)
    results["stages"] = stages
    failures = {name for name, state in stages.items() if state["status"] == "FAIL"}
    code = 0
    if failures:
        only_layout = failures == {"original_pdf_identity"} and results["candidate"] is not None
        code = 2 if portable and only_layout else 1
    results["mode"] = "portable" if portable else "strict"
    results["status"] = ("PASS", "FAIL", "PDF_DIFFERENCES")[code]
    print(json.dumps(results, indent=2))
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--portable", action="store_true",
                        help="Exit 2 when only the original PDF comparison differs")
    args = parser.parse_args()
    sys.exit(run_checks(args.run.resolve(), args.portable))
