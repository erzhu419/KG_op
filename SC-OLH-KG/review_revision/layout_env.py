"""Inventory the final pdfLaTeX pass. Never store user-specific TeX search paths."""
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys


LOCK = Path(__file__).with_name("layout-lock.json")
DEBS = ("libkpathsea6", "tex-common", "tex-gyre", "texlive-base", "texlive-binaries",
        "texlive-fonts-extra", "texlive-fonts-recommended", "texlive-latex-base",
        "texlive-latex-extra", "texlive-latex-recommended", "texlive-plain-generic")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def tex_key(path):
    # Preserve the distribution-relative name, including any duplicates across trees.
    for prefix in ("/etc/texmf", "/var/lib/texmf"):
        if path.is_relative_to(prefix):
            return str(path).lstrip("/")
    for tree in ("texmf-dist", "texmf", "texmf-var"):
        if tree in path.parts:
            return "/".join(path.parts[path.parts.index(tree):])
    return "external/" + path.name


def snapshot(source):
    external = {}
    for line in (source / "main_or.fls").read_text().splitlines():
        if not line.startswith("INPUT "):
            continue
        path = Path(line[6:])
        if not path.is_absolute() or path.is_relative_to(source):
            continue
        key, value = tex_key(path), digest(path)
        if external.setdefault(key, value) != value:
            raise ValueError(f"Conflicting TeX input: {key}")
    if not external:
        raise ValueError("Use pdflatex -recorder to capture the layout inputs")
    log = (source / "main_or.log").read_text(errors="replace")
    versions = re.findall(r"^(?:LaTeX2e <.*|Package: newtx(?:text|math) [\d/]+ v[\d.]+)", log, re.M)
    packages = {}
    if shutil.which("dpkg-query"):
        info = subprocess.run(["dpkg-query", "-W", "-f=${Package}=${Version}\\n", *DEBS],
                              capture_output=True, text=True)
        packages = dict(line.split("=", 1) for line in info.stdout.splitlines() if "=" in line)
    return {
        "system": platform.freedesktop_os_release().get("PRETTY_NAME") if Path("/etc/os-release").exists() else sys.platform,
        "architecture": platform.machine(),
        "distribution_packages": packages,
        "python": platform.python_version(),
        "PyMuPDF": version("PyMuPDF"),
        "engine": log.splitlines()[0].split(" (preloaded")[0],
        "versions": versions,
        "SOURCE_DATE_EPOCH": os.environ.get("SOURCE_DATE_EPOCH"),
        "FORCE_SOURCE_DATE": os.environ.get("FORCE_SOURCE_DATE"),
        "tools_sha256": {tool: digest(Path(shutil.which(tool))) for tool in ("pdflatex", "bibtex")},
        "templates_sha256": {name: digest(source / name) for name in
                             ("informs4.cls", "informs_Logo.pdf", "informs2014.bst")},
        "inputs_sha256": external,
    }


def compare(actual):
    expected = json.loads(LOCK.read_text())
    changes = []
    for key in sorted(actual.keys() | expected.keys()):
        a, b = actual.get(key), expected.get(key)
        if a == b:
            continue
        if isinstance(a, dict) and isinstance(b, dict):
            changes.extend(f"{key}/{k}" for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k))
        else:
            changes.append(key)
    return {"matches_reference": not changes, "differences": changes}


if __name__ == "__main__":
    print(json.dumps(snapshot(Path(sys.argv[1]).resolve()), sort_keys=True, indent=2))
