#!/usr/bin/env python3
"""Build the frozen OR uploads. Use --verify-in NEW_DIR to audit a prior build.

Run from any directory in the frozen worktree. The verification directory must
not exist. Only that fresh extraction is used for regeneration and tests.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import platform
import re
import shlex
import subprocess
import sys
import tempfile
import tokenize
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import fitz

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
REV = "62310b4ba4e88292cceeeedd88841d703304b42c"
STAMP = (2026, 12, 14, 0, 0, 0)
TITLE = ("When Is a Simulation Archive Worth Acquiring? Replication Design "
         "under Sign and Scale Uncertainty")
SUBJECT = "Operations Research double-anonymous review"
PARTS = {
    "manuscript.pdf": (0, 33, TITLE),
    "electronic_companion.pdf": (33, 55, "Electronic Companion to " + TITLE),
}
PAPER = "paper/main.pdf"
GENERATOR = "paper/scripts/generate_figures_and_tables.py"
CERTIFICATES = "paper/scripts/verify_prop4_certificates.py"
SYNTHESIS = "paper/tables/tab5_cross_study_synthesis.tex"
DATA = "data/mmlib100_manifest.json"
ARCHIVE = "code_and_data.zip"
MANIFEST = "MANIFEST.sha256"
GUIDES = ("README_REVIEW.md", "LICENSES.md")
LEDGERS = {
    "phase05_summary.json": "9d2de0f9ececd633dbc1b88fddf01ae65eabf06737b1a5dc086ffd8710aa517d",
    "mmlib_dev_summary.json": "85b70477288ae894fb11e8365909dbeaf3c68bf98df5be9075421dc967ee47fc",
    "study3_summary.json": "428d581df44d2998df1d4687249e06e2c250ba575a17a524d862fca11916ad53",
    "locked_dev_config.json": "cd24d772ba3a25241e3ebdf4cb3efa53bd167e987e4f68e94c824a86862b528a",
    "code_check.json": "62f67b76f51e26557fe9548dff2c80183f66cda501bbbd33a051c4c91d2c70ae",
}
SCRIPTS = """
fetch_mmlib100 reconcile_phase0_solver run_mmlib_dev_gate run_phase05_study
run_phase0_pilot run_study3 summarize_mmlib_dev summarize_phase0 summarize_phase05
summarize_study3
""".split()
FIXED = {
    DATA, "docs/theory_proofs_v1.md", "docs/study3_preregistration.md",
    "paper/main.tex", "paper/references.bib", "paper/informs4.cls",
    "paper/informs2014.bst", "paper/informs_Logo.pdf", GENERATOR, CERTIFICATES,
    *(f"scripts/{s}.py" for s in SCRIPTS),
}
GROUPS = {
    r"src/metaprior_var/.*\.py": 12,
    r"src/metaprior_mmlib/.*\.(?:py|c)": 10,
    r"src/metaprior_study3/.*\.py": 5,
    r"tests/[^/]+\.py": 18,
    r"paper/sections/[^/]+\.tex": 9,
    r"paper/tables/[^/]+\.tex": 8,
    r"paper/figures/[^/]+\.pdf": 4,
}
THREADS = dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"), "1")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(*command, cwd=ROOT, env=None, data=None):
    result = subprocess.run(command, cwd=cwd, input=data, capture_output=True,
                            env={**os.environ, **(env or {})})
    if result.returncode:
        log = (result.stdout[-3500:] + result.stderr[-1500:]).decode(errors="replace")
        raise RuntimeError(f"{shlex.join(map(str, command))} exited {result.returncode}\n{log}")
    return result.stdout


def git(*args):
    return run("git", "--no-optional-locks", *args, cwd=REPO)


def custody():
    head = git("rev-parse", "HEAD").decode().strip()
    diff = git("diff", REV)
    require(head == REV and not diff, "Frozen worktree or revision changed")
    status = git("status", "--short", "--untracked-files=all").decode().splitlines()
    new = [Path(__file__).resolve(), *(ROOT / "paper/replication" / g for g in GUIDES)]
    require(sorted(status) == sorted("?? " + str(p.relative_to(REPO)) for p in new),
            f"Unexpected worktree status {status}")
    return dict(revision=head, branch=git("branch", "--show-current").decode().strip(),
                diff_bytes=len(diff), status_short_all=status,
                status_short=git("status", "--short").decode().splitlines())


def frozen_files():
    # Enumerate blobs from the specified commit only. Ignore local, ignored and
    # untracked material regardless of names, including compiler output.
    listing = run("git", "ls-tree", "-r", "--name-only", REV, "--",
                  "src", "tests", "paper", "scripts", "docs", "data")
    names = set(listing.decode().splitlines())
    chosen = FIXED | {PAPER}
    for pattern, count in GROUPS.items():
        matches = {n for n in names if re.fullmatch(pattern, n)}
        require(len(matches) == count, f"Unexpected membership for {pattern}")
        chosen.update(matches)
    require(chosen <= names and "src/metaprior_mmlib/scheduler_c.c" in chosen,
            "Missing required frozen inputs")
    files = {n: git("cat-file", "blob", f"{REV}:{ROOT.name}/{n}") for n in sorted(chosen)}
    require(sha(files[PAPER]) == "14913f529b32edf10fc2142c1fe3859d1b406c353d5e96b25ed6e51c8f2e6b06",
            "Unexpected frozen PDF")
    return files


def portable_generator(source):
    lines = source.splitlines(keepends=True)
    for i, ledger in enumerate(list(LEDGERS)[:3], 1):
        prefix = f"S{i}_PATH = ROOT / ".encode()
        index, = [j for j, line in enumerate(lines) if line.startswith(prefix)]
        require(lines[index].endswith(f'/{ledger}"\n'.encode()), "Unexpected ledger assignment")
        lines[index] = prefix + f'"artifacts/{ledger}"\n'.encode()
    patched = b"".join(lines)
    require(b"batch_00" not in patched and b"workflow/" not in patched, "Internal generator path")
    return patched


def members(frozen, ledgers):
    files = {n: data for n, data in frozen.items() if n != PAPER}
    files[GENERATOR] = portable_generator(files[GENERATOR])
    for guide in GUIDES:
        files[guide] = (ROOT / "paper/replication" / guide).read_bytes()
    for name, expected in LEDGERS.items():
        raw = (ledgers / name).read_bytes()
        require(sha(raw) == expected, f"Unverified ledger {name}")
        json.loads(raw)
        files["artifacts/" + name] = raw
    files[MANIFEST] = "".join(f"{sha(files[n])}  {n}\n" for n in sorted(files)).encode()
    return files


def archive(files):
    stream = io.BytesIO()
    with ZipFile(stream, "w") as z:
        for name, raw in sorted(files.items()):
            info = ZipInfo(name, STAMP)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, raw, compress_type=ZIP_DEFLATED, compresslevel=9)
    return stream.getvalue()


def pdf(raw):
    return fitz.open(stream=raw, filetype="pdf")


def split(raw, start, stop, title):
    with pdf(raw) as doc:
        require(len(doc) == 55, "Unexpected page count")
        # select remaps named GoTo destinations and drops links across the cut.
        # Inserting pages into a blank PDF would discard named targets.
        doc.select(range(start, stop))
        doc.set_page_labels([dict(startpage=0, prefix="ec" if start else "",
                                  style="D", firstpagenum=1)])
        doc.set_metadata({})
        doc.xref_set_key(-1, "ID", "null")
        doc.set_metadata(dict(title=title, subject=SUBJECT))
        doc.del_xml_metadata()
        # pdfTeX embeds additional Info dictionaries and XMP for imported art.
        for x in range(1, doc.xref_length()):
            for key in set(doc.xref_get_keys(x)) & {
                    "Metadata", "PTEX.FileName", "PTEX.PageNumber", "PTEX.InfoDict"}:
                doc.xref_set_key(x, key, "null")
        return doc.tobytes(garbage=4, deflate=True, clean=True, no_new_id=True)


def page_text(raw):
    pages = run("pdftotext", "-", "-", data=raw).split(b"\f")
    require(pages.pop() == b"" and all(pages), "Unexpected pdftotext separators")
    return pages


def links(doc, start, stop):
    retained = Counter()
    removed = 0
    for i in range(start, stop):
        for link in doc[i].get_links():
            key = (i - start, tuple(link["from"]))
            if link["kind"] == fitz.LINK_URI:
                retained[key + ("uri", link["uri"])] += 1
                continue
            require(link["kind"] in (fitz.LINK_GOTO, fitz.LINK_NAMED)
                    and 0 <= link["page"] < len(doc), "Unresolved link")
            if start <= link["page"] < stop:
                retained[key + ("internal", link["page"] - start, link.get("nameddest"),
                                tuple(link["to"]), link["zoom"])] += 1
            else:
                removed += 1
    return retained, removed


def check_parts(source, parts):
    pages = page_text(source)
    require(len(pages) == 55, "Expected a complete 55-page source")
    report = {}
    with pdf(source) as original:
        for name, (start, stop, title) in PARTS.items():
            raw = parts[name]
            with pdf(raw) as doc:
                require(len(doc) == stop - start and page_text(raw) == pages[start:stop],
                        f"Text changed in {name}")
                require(doc.metadata["title"] == title and doc.metadata["subject"] == SUBJECT
                        and not doc.xref_xml_metadata() and not doc.embfile_count()
                        and set(doc.xref_get_keys(int(doc.xref_get_key(-1, "Info")[1].split()[0])))
                        == {"Title", "Subject"}, f"Unexpected metadata in {name}")
                for x in range(1, doc.xref_length()):
                    keys = set(doc.xref_get_keys(x)) & {"Author", "Creator", "Producer",
                            "CreationDate", "ModDate", "Metadata", "PTEX.InfoDict", "PTEX.FileName"}
                    require(all(doc.xref_get_key(x, k)[0] == "null" for k in keys),
                            f"Residual embedded metadata in {name}")
                expected, removed = links(original, start, stop)
                actual, broken = links(doc, 0, len(doc))
                require(actual == expected and not broken, f"Link mismatch in {name}")
                require(all(1 <= item[2] <= len(doc) for item in doc.get_toc())
                        and all(0 <= d["page"] < len(doc) for d in doc.resolve_names().values()),
                        f"Invalid bookmark or destination in {name}")
                uri = sum(n for k, n in actual.items() if k[2] == "uri")
                report[name] = dict(pages=len(doc), text_matches=len(doc), internal=actual.total()-uri,
                                    uri=uri, removed_cross_document=removed, broken=broken,
                                    metadata=doc.metadata, bookmarks=len(doc.get_toc()),
                                    named_destinations=len(doc.resolve_names()))
    return report


# Scan the extracted logical files, never the compressed ZIP stream. A filename
# mentioned in text is reported separately from an actual data file.
IDENTIFIERS = (
    "erzhu419", "zhengliang", "Yifan", "Haoming", "Qifan", "Central South",
    "Shanghai Jiao", "Monash", "FATHERSUCKER", "202.197.46", "jtl110",
    "scheduleurm", "/home/", "/Users/", "/mnt/",
)
TOKENS = (*IDENTIFIERS, "batch_00", ".git", ".mm")
LEAK = re.compile("|".join(map(re.escape, TOKENS)), re.I)
EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
HOST = re.compile(r"\bnode\d{3}(?:\.cluster)?\b", re.I)


def pdf_surfaces(raw):
    with pdf(raw) as doc:
        yield json.dumps(doc.metadata)
        yield doc.get_xml_metadata()
        yield str(doc.get_toc(simple=False))
        for page in doc:
            yield page.get_text()
            yield str(page.get_links())
            for annotation in page.annots():
                yield str(annotation.info)
        for i in range(1, doc.xref_length()):
            yield doc.xref_object(i)
            if doc.xref_is_stream(i):
                yield doc.xref_stream(i).decode("latin1")
        yield run("pdftotext", "-", "-", data=raw).decode("utf-8")


def audit(files, parts):
    matches, allowed, labels = {}, {}, {}
    counts = Counter()
    manifest = json.loads(files[DATA])
    dev = {row["filename"] for row in manifest["templates"] if row["split"] == "dev"}
    require(len(dev) == 150 and len(manifest["templates"]) == 540, "Unexpected benchmark split")
    for name, raw in {**files, **parts}.items():
        require(not LEAK.search(name) and not EMAIL.search(name), f"Unexpected member {name}")
        content = ("\n".join(pdf_surfaces(raw)) if name.endswith(".pdf")
                   else raw.decode("utf-8"))
        hits = Counter(m.group().lower() for m in LEAK.finditer(content))
        # In Python an unquoted @ can be a matrix multiplication operator.
        address_text = content
        if name.endswith(".py"):
            address_text = "\n".join(t.string for t in tokenize.tokenize(io.BytesIO(raw).readline)
                                     if t.type in {tokenize.STRING, tokenize.COMMENT})
        if EMAIL.search(address_text):
            hits["email"] = len(EMAIL.findall(address_text))
        if hosts := HOST.findall(content):
            labels[name] = hosts
        counts.update(hits)
        if hits[".mm"] and (name in {DATA, "scripts/fetch_mmlib100.py", "README_REVIEW.md"}
                            or name.startswith("tests/")):
            allowed[name] = hits.pop(".mm")
        if name in {"artifacts/locked_dev_config.json", "artifacts/mmlib_dev_summary.json"}:
            names = re.findall(r"J100\d+_\d+\.mm", content)
            require(Counter(names) == Counter({n: 2 for n in dev}), "Unexpected template list")
        if hits:
            matches[name] = dict(hits)
    require(b"Liu, Haitao and Liang, Jinpeng" in files["paper/references.bib"]
            and b"Liu H, Liang J, Lee LH, Chew EP (2022)" in
            b"".join(page_text(parts["manuscript.pdf"])[30:]), "Missing bibliography entry")
    with pdf(files["paper/informs_Logo.pdf"]) as logo:
        logo_creator = logo.metadata["author"]
    return dict(strict_status="FAIL" if matches or labels else "PASS",
                archive_members_scanned=len(files), upload_pdfs_scanned=len(parts),
                pdf_surfaces="text, metadata, XMP, bookmarks, links, annotations, objects and streams",
                literal_counts={t: counts[t.lower()] for t in TOKENS}, emails=counts["email"],
                identity_and_local_path_hits=sum(counts[s.lower()] for s in IDENTIFIERS),
                permitted_mm_mentions=allowed, non_allowlisted_literals=matches,
                non_allowlisted_count=sum(sum(h.values()) for h in matches.values()),
                generic_host_labels=labels, third_party_logo_author=logo_creator,
                external_liu_liang_citation_verified=True,
                actual_mm_files=sum(n.lower().endswith(".mm") for n in files),
                dev_filenames_per_ledger=len(dev), sealed_filenames_in_ledgers=0,
                notes=["The preregistration is part of the Study 3 protocol digest.",
                       "Git strings are source provenance checks and test fixtures.",
                       "Both Study 2 ledgers list the 150 development filenames twice each.",
                       "The development runner uses one example filename in option help."])


def extract(raw, files, room):
    room.mkdir(parents=True, exist_ok=False)
    with ZipFile(io.BytesIO(raw)) as z:
        require(z.namelist() == sorted(files) and not z.comment, "Archive membership or order")
        for info in z.infolist():
            require(info.date_time == STAMP and info.external_attr >> 16 == 0o100644
                    and not info.extra and not info.comment, f"ZIP metadata on {info.filename}")
            require(z.read(info) == files[info.filename], f"Unexpected bytes in {info.filename}")
        z.extractall(room)
    results = run("sha256sum", "-c", MANIFEST, cwd=room).decode().splitlines()
    require(results == [f"{n}: OK" for n in sorted(files) if n != MANIFEST], "Manifest coverage")
    return dict(members=len(files), normalized_timestamps=len(files), timestamp=STAMP,
                sha256_ok=len(results), failures=0, manifest_sha256=sha(files[MANIFEST]),
                frozen_verbatim=len(files)-len(GUIDES)-len(LEDGERS)-2,
                generator_changed_lines=[i for i, (a, b) in enumerate(zip(
                    (ROOT / GENERATOR).read_bytes().splitlines(), files[GENERATOR].splitlines(),
                    strict=True), 1) if a != b],
                member_sha256={name: sha(data) for name, data in sorted(files.items())})


def rebuild_art(room, frozen, env):
    tables = sorted(n for n in frozen if n.startswith("paper/tables/") and n != SYNTHESIS)
    figures = sorted(n for n in frozen if n.startswith("paper/figures/"))
    require(len(tables) == 7 and len(figures) == 4, "Unexpected generated files")
    for name in tables + figures:
        (room / name).unlink()
    run(sys.executable, GENERATOR, cwd=room, env=env)
    for name in tables + [SYNTHESIS]:
        require((room / name).read_bytes() == frozen[name], f"Table differs {name}")
    images = {}
    for name in figures:
        raw = (room / name).read_bytes()
        with pdf(raw) as doc, pdf(frozen[name]) as old:
            require(len(doc) == 1 and doc[0].rect == old[0].rect, f"Size mismatch {name}")
            pix = doc[0].get_pixmap()
            ink = sum(v != 255 for v in doc[0].get_pixmap(colorspace=fitz.csGRAY).samples)
            require(0 < ink < pix.width * pix.height, f"Blank image {name}")
            images[name] = dict(pages=1, size_pt=list(doc[0].rect)[2:], nonwhite_pixels=ink,
                                render_sha256=sha(pix.samples), regenerated_sha256=sha(raw),
                                frozen_sha256=sha(frozen[name]),
                                identical_render=pix.samples == old[0].get_pixmap().samples)
    return dict(regenerated_tables={n: sha(frozen[n]) for n in tables}, table_diff_bytes=0,
                synthesis_preserved=sha(frozen[SYNTHESIS]), figures=images)


def rebuild_paper(room, source, parts):
    directory = room / "paper"
    for tool in ("pdflatex", "bibtex", "pdflatex", "pdflatex"):
        run(tool, "main", cwd=directory, data=b"")
    log = (directory / "main.log").read_text(errors="replace")
    blg = (directory / "main.blg").read_text(errors="replace")
    warnings = {key: len(re.findall(pattern, log, re.I)) for key, pattern in {
        "undefined_references": r"reference [^\n]*undefined|undefined references",
        "undefined_citations": r"citation [^\n]*undefined|undefined citations",
        "multiply_defined": "multiply defined|multiply-defined",
    }.items()}
    warnings["bibtex_warnings"] = len(re.findall(r"Warning--|error message", blg, re.I))
    require(not any(warnings.values()), f"Unresolved TeX or bibliography issues {warnings}")
    raw = (room / PAPER).read_bytes()
    pages = page_text(raw)
    uploaded = [p for data in parts.values() for p in page_text(data)]
    require(len(pages) == 55 and pages == page_text(source) == uploaded, "Page text mismatch")
    with pdf(raw) as rebuilt, pdf(source) as original:
        require(len(rebuilt) == len(original) == 55, "Wrong rebuilt page count")
        pixel_matches = sum(page.get_pixmap().samples == original[i].get_pixmap().samples
                            for i, page in enumerate(rebuilt))
    return dict(**warnings, pages=len(pages), frozen_text_matches=len(pages),
                manuscript_text_matches=len(pages[:33]), companion_text_matches=len(pages[33:]),
                frozen_render_matches=pixel_matches, rebuilt_sha256=sha(raw),
                pdftotext_sha256=sha(b"".join(p + b"\f" for p in pages)),
                page_text_sha256=list(map(sha, pages)),
                overfull_hboxes=len(re.findall(r"Overfull \\hbox", log)))


def smoke_cli(room, env):
    guide = (room / GUIDES[0]).read_text()
    blocks = re.findall(r"```bash\n(.*?)```", guide, re.S)
    for script in blocks:
        run("bash", "-n", cwd=room, data=script.encode())
    calls = re.findall(r"python3 ((?:paper/)?scripts/\w+\.py)(.*)", guide.replace("\\\n", " "))
    checked = {}
    for name in [*(f"scripts/{s}.py" for s in SCRIPTS), CERTIFICATES, GENERATOR]:
        help_text = run(sys.executable, name, "--help", cwd=room, env=env).decode()
        flags = sorted({s.split("=")[0] for n, args in calls if name == n
                        for s in shlex.split(args) if s.startswith("-")})
        if name.startswith("paper/"):
            require(not flags, f"Unsupported paper script flags {flags}")
        else:
            require("usage:" in help_text and set(flags) <= set(re.findall(r"--[\w-]+", help_text)),
                    f"Documented options missing from {name}")
        checked[name] = dict(exit=0, documented_flags=flags, has_help=name.startswith("scripts/"))
    require({n for n, _ in calls} <= checked.keys(), "Unknown README script")
    pytest_help = run(sys.executable, "-m", "pytest", "--help", cwd=room,
                      env={"PYTHONPATH": "src"}).decode()
    require("-q," in pytest_help and "--ignore=" in pytest_help, "Unsupported pytest flags")
    return dict(help_checks=checked, documented_invocations=len(calls), bash_blocks=len(blocks),
                pytest_help_exit=0, referenced_scripts=len({n for n, _ in calls}),
                paper_scripts_ignore_help=True)


def offline_tests(room):
    require(not list(room.rglob("*.mm")), "Benchmark data in clean room")
    result = run(sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q",
                 "--ignore=tests/test_mmlib_dev.py", env={"PYTHONPATH": "src"}, cwd=room)
    summary = result.decode().strip().splitlines()[-1]
    match = re.fullmatch(r"(\d+) passed in .+", summary)
    require(match is not None, f"Unexpected pytest outcome {summary}")
    return dict(passed=int(match[1]), failed=0, skipped=0, summary=summary,
                excluded=["tests/test_mmlib_dev.py"], mm_files=0)


def check_certificates(room):
    from math import factorial
    from mpmath import iv
    output = run(sys.executable, CERTIFICATES, cwd=room)
    last = "ALL 85-DIGIT INTERVAL CERTIFICATES PASSED."
    require(output.decode().strip().endswith(last), "Certificate verifier did not complete")
    iv.dps = 85
    I = iv.mpf
    intervals = {k: I([lo, hi]) for k, lo, hi in
                 re.findall(r"^(.+): \[([\d.]+), ([\d.]+)\]$", output.decode(), re.M)}
    require(len(intervals) == 13, "Unexpected interval output")

    def bound(label):
        value, = [v for k, v in intervals.items() if k.startswith(label)]
        return value

    # Nine report rows from the frozen CLI. The two Jensen estimates form one row.
    checks = {
        "four_bin": bound("Paley four-bin") < I(".054589"),
        "redraw": bound("Independent-redraw") > I(".35944306"),
        "inherited_support": bound("Inherited-support") > I(".04385090"),
        "archive_lower": bound("Optimal archive-assisted") > I(".07541011"),
        "separation": bound("Guaranteed optimal-class") > I(".02082"),
        "conditional_jensen": all(bound("Conditional Jensen KL upper (s=" + sign) < I(".037")
                                  for sign in ("+1", "-1")),
        "fano_slack": bound("Fano slack (C=80, cap=.037") > 0,
        "eight_group": bound("EC.2 8-group") < I(".473545"),
        "pooled_direct": bound("EC.2 pooled") < I(".016369"),
    }
    require(all(checks.values()), "A reported interval missed its bound")

    # Seven additional checks from the acquisition threshold and EC.2 formulas.
    # F_15,15(exp(-2b)) is a ratio of integrals of sin(theta)^14.
    b = I(2) / 5
    s = 2 / (iv.exp(b) + iv.exp(-b))
    c = (iv.exp(b) - iv.exp(-b)) * s / 2
    num, den = iv.atan2(s, c), iv.pi
    for k in range(2, 15, 2):
        num = ((k - 1) * num - c * s**(k - 1)) / k
        den = den * (k - 1) / k
    e = num / den
    q = (I(".5") - e) * 126 / 127

    def error(r, tasks):
        a, n = I(r - 1) / 2, 256 // r
        factor = 2 * iv.exp(I(1)/8) * (1 + 2*b*iv.sqrt(n*a))
        return 127 * (factor * ((1 + s**a)/2)**n)**tasks

    def tail(x):
        return iv.exp(-x) * sum(x**k / factorial(k) for k in range(16))

    t = 32*b / (iv.exp(b) - iv.exp(-b))
    advantages = [I(".135") - e - q*(I(127)/1280 + I(".9")*error(8, m)) for m in (12, 48)]
    require(all(error(r, 48) < I("7.29e-12") for r in (4, 8, 16)), "Depth error")
    derived = {
        "menu_tolerance": ((I(".33089997")-e)*10/(9*q)-I(127)/1152, ".57307669", ".57307670"),
        "cube_tolerance": ((I(".054589")-e)*10/(9*q)-I(127)/1152, "-.14034749", "-.14034748"),
        "depth_sensitivity": (q*I("7.29e-12"), "0", "3.13716e-12"),
        "unrestricted_advantage": (min(advantages), ".025761", ".025762"),
        "depth16_tasks12": (error(16, 12), ".002402352924", ".002402352925"),
        "single_row": (e + q*127/128, ".493222633165", ".493222633166"),
        "single_group_lr": ((1-tail(t*iv.exp(-b))+tail(t*iv.exp(b)))/2, ".056513131035", ".056513131036"),
    }
    for name, (value, lower, upper) in derived.items():
        require(I(lower) < value < I(upper), f"Derived interval mismatch {name}")
    return dict(status="PASS", digits=iv.dps, passed=len(checks)+len(derived), failed=0,
                conclusion=last, stdout_sha256=sha(output), verifier_intervals=len(intervals),
                verifier_checks=list(checks), additional_checks={k: str(v[0]) for k, v in derived.items()})


def verify(room, out, frozen, files, built, report):
    # Recompute the entire build and compare it with the three files on disk
    # before opening any archive member in the clean room.
    actual = {n: (out / n).read_bytes() for n in built}
    require(actual == built, "Non-reproducible or modified uploads")
    report["byte_identical_repeat_builds"] = len(actual)
    report["archive"] = extract(actual[ARCHIVE], files, room)
    print("Fresh extraction and manifest passed", flush=True)
    report["certificates"] = check_certificates(room)
    print("Interval checks passed", flush=True)
    with tempfile.TemporaryDirectory(prefix="or-previews-") as temp:
        env = {"SOURCE_DATE_EPOCH": "0", "PAPER4_PREVIEW_DIR": temp}
        report["artwork"] = rebuild_art(room, frozen, env)
        print("Regenerated seven tables and four figures", flush=True)
        parts = {n: actual[n] for n in PARTS}
        report["latex"] = rebuild_paper(room, frozen[PAPER], parts)
        print("LaTeX and page comparisons passed", flush=True)
        report["offline_tests"] = offline_tests(room)
        print(report["offline_tests"]["summary"], flush=True)
        report["cli"] = smoke_cli(room, env)
        # The paper scripts have no option parser. The second generation via
        # --help also gives a byte-for-byte determinism check at the same epoch.
        art = report["artwork"]
        for name, info in art["figures"].items():
            require(sha((room / name).read_bytes()) == info["regenerated_sha256"], name)
        for name in [*art["regenerated_tables"], SYNTHESIS]:
            require((room / name).read_bytes() == frozen[name], name)
        art["repeat_build_identical"] = True
    with ZipFile(io.BytesIO(actual[ARCHIVE])) as z:
        report["anonymity"] = audit({n: z.read(n) for n in z.namelist()}, parts)
    report["custody"] = custody()
    report["environment"] = dict(python=platform.python_version(), threads=THREADS,
        packages={p: version(p) for p in ("numpy", "scipy", "matplotlib", "fonttools",
                                          "mpmath", "pytest", "PyMuPDF")})
    report["status"] = report["anonymity"]["strict_status"]
    report["cleanroom"] = str(room)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledgers-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify-in", type=Path, metavar="NEW_DIR",
                        help="verify already staged uploads in a fresh directory and write the receipt")
    args = parser.parse_args()
    os.environ.update(THREADS, PYTHONDONTWRITEBYTECODE="1")
    out = args.output_dir.resolve()
    ledgers = args.ledgers_dir.resolve()
    for path in [out, *([args.verify_in.resolve()] if args.verify_in else [])]:
        require(not path.is_relative_to(REPO) and not path.is_relative_to(ledgers),
                "Keep generated output outside the worktree and input directory")
    custody()
    frozen = frozen_files()
    files = members(frozen, ledgers)
    parts = {n: split(frozen[PAPER], *spec) for n, spec in PARTS.items()}
    report = dict(source_sha256=sha(frozen[PAPER]), splits=check_parts(frozen[PAPER], parts))
    built = {**parts, ARCHIVE: archive(files)}
    report["uploads"] = {n: dict(bytes=len(v), sha256=sha(v)) for n, v in built.items()}
    print(json.dumps(report["uploads"], indent=2), flush=True)
    if args.verify_in:
        verify(args.verify_in.resolve(), out, frozen, files, built, report)
        receipt = out / "verification_receipt.json"
        receipt.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print("Verification", report["status"], receipt)
        if report["status"] != "PASS":
            raise SystemExit("Strict anonymity check failed. See the receipt for exact matches.")
    else:
        findings = audit(files, parts)
        require(not findings["identity_and_local_path_hits"] and not findings["emails"],
                "Identity, address or local path in upload")
        if findings["strict_status"] != "PASS":
            print("WARNING: exact copies contain non-allowlisted references:",
                  findings["non_allowlisted_literals"], findings["generic_host_labels"])
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            for name, raw in built.items():
                path = Path(tmp) / name
                path.write_bytes(raw)
                path.replace(out / name)


if __name__ == "__main__":
    main()
