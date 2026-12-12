"""Audit a fresh verify.sh extraction, including both halves of the typeset article."""
from collections import Counter
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import fitz

from build import BASE, PIN, PAPER, REPO, MANIFEST, ROOT_FILES, digest, require

sys.path.insert(0, str(REPO / PAPER))
from export_review_supplement import STRICT_LEAK_RE


def check_zip(path):
    require(digest(BASE) == PIN, "Original release changed")
    with ZipFile(BASE) as base, ZipFile(path) as z:
        names = z.namelist()
        require(len(names) == len(set(names)) == 823, "Duplicate or missing files")
        meta = json.loads(z.read(MANIFEST))
        require({row["relpath"] for row in meta["files"]} == set(names) - {MANIFEST}, "Manifest keys")
        require(set(names) == set(base.namelist()) | set(ROOT_FILES), "Unexpected membership")
        for field in ("experiment_execution_sha256", "review_supplement_python_sha256"):
            require(meta[field] == json.loads(base.read(MANIFEST))[field], field)
        changed = []
        for key in names:
            if key == MANIFEST:
                continue
            if key not in base.namelist() or z.read(key) != base.read(key):
                require(key in ROOT_FILES or Path(key).is_relative_to(PAPER), key)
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
    orig = run / "extracted/SC-OLH-KG/paper_artifacts"
    b1 = Path("v2_or_plan_b_fair_single_slot_v1/summary.json")
    b2 = Path("v2_or_plan_b_facsize_diagnostics_v1/summary.json")
    for path in (b1, b2.with_name("step_telemetry_by_arm.csv")):
        require(digest(orig / path) == digest(run / "plan_b" / path), str(path))
    diffs = list(delta(json.loads((orig / b2).read_bytes()),
                       json.loads((run / "plan_b" / b2).read_bytes())))
    require(len(diffs) <= 5, "More than five rounded fields")
    files = Counter(p.suffix for p in (run / "report").rglob("*") if p.is_file())
    require(files == {".tex": 29, ".pdf": 3, ".png": 3}, "Unexpected figure/table count")
    return dict(**results, b2_rounding=diffs, byte_compared=files)


def check_candidate(run):
    """Compare the rebuild to the three pinned files, allowing PDF ID changes."""
    candidate = REPO / "OR_Submission_GP_FTA_Candidate_20261212"
    published = candidate / "upload"
    rebuilt = run / "upload"
    files = ("code_and_data.zip", "manuscript.pdf", "electronic_companion.pdf")
    checks = (candidate / "SHA256SUMS").read_text().splitlines()
    require(checks == [f"{digest(published / name)}  {name}" for name in files],
            "Candidate checksums")
    require(digest(published / files[0]) == digest(rebuilt / files[0]), "Candidate archive mismatch")
    pages = 0
    for name in files[1:]:
        with fitz.open(published / name) as ref, fitz.open(rebuilt / name) as new:
            require(ref.get_toc() == new.get_toc(), (name, "bookmarks"))
            for a, b in zip(ref, new, strict=True):
                require(a.rect == b.rect and a.get_text() == b.get_text(), (name, a.number, "text"))
                require(a.get_pixmap().digest == b.get_pixmap().digest, (name, a.number, "render"))
                normalize = lambda page: [{k:v for k,v in x.items() if k not in ("xref", "id")}
                                          for x in page.get_links()]
                require(normalize(a) == normalize(b), (name, a.number, "links"))
                pages += 1
    return dict(zip_sha256=digest(rebuilt / files[0]), pages_compared=pages)


def check_pdf(run):
    source = run / "extracted" / PAPER
    log = (source / "main_or.log").read_text(errors="replace")
    require(not re.search("Overfull|undefined|multiply defined|Rerun to get|Fatal error", log), "TeX log")
    require("Warning--" not in (run / "bib.log").read_text(), "BibTeX")
    names = ("manuscript.pdf", "electronic_companion.pdf")
    results = {}
    with fitz.open(source / "main_or.pdf") as full:
        require(len(full) == 66, "Unexpected page count")
        for i, name in enumerate(names):
            counts = Counter()
            with fitz.open(run / "upload" / name) as doc:
                require(len(doc) == 33 and not doc.metadata["author"], name)
                for page in doc:
                    text = page.get_text()
                    source_page = full[i * 33 + page.number]
                    require(text == source_page.get_text() and "??" not in text, (name, page.number))
                    require(not STRICT_LEAK_RE.search(text), (name, page.number, "review identifiers"))
                    links = page.get_links()
                    require(len(links) == len(source_page.get_links()), "Missing links")
                    for link in links:
                        kind = link["kind"]
                        if kind == fitz.LINK_URI:
                            counts["uri"] += 1
                            require(link["uri"].startswith("https://"), link)
                        else:
                            require(kind in (fitz.LINK_GOTO, fitz.LINK_GOTOR) and 0 <= link["page"] < 33, link)
                            if kind == fitz.LINK_GOTOR:
                                require(link["file"] == names[1-i], link)
                                counts["companion_file"] += 1
                            else:
                                counts["internal"] += 1
                require(all(1 <= page <= 33 for _, _, page in doc.get_toc()), name)
                results[name] = dict(pages=len(doc), links=counts, bookmarks=len(doc.get_toc()))
    return results


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    print(json.dumps(dict(archive=check_zip(root / "upload/code_and_data.zip"),
                          numbers=check_numbers(root), pdf=check_pdf(root), candidate=check_candidate(root)), indent=2))
