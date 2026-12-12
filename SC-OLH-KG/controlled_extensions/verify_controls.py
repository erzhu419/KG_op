"""Run both source versions sequentially, with isolated deterministic wiring tests only."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from . import contract as c
from .check_sealed_wiring import extract_python, PROSPECTIVE, REFEREE

# Inputs omitted from the review branch. Verify raw hashes only. No pickle or NPZ decoding.
PRIVATE = {"data/external/opsd_time_series_extended_v2.npz",
           "paper_artifacts/v2_or_rev10_or_complete_v1/facsize_prior_default.pkl"}
MODULES = ("wiring", "stages", "worker", "execution", "parity", "historical", "earlier",
           "legacy", "analysis", "pipeline", "cost_scope")
RUN = """
import os, sys, unittest
sys.path.insert(0, os.getcwd())
from controlled_extensions import contract as c
if c.source_digest() != sys.argv[1]:
    raise ValueError("Unexpected source version")
print("SOURCE", c.source_digest(), flush=True)
modules = ["controlled_extensions.test_" + n for n in sys.argv[2:]]
suite = unittest.defaultTestLoader.loadTestsFromNames(modules)
result = unittest.TextTestRunner(verbosity=2).run(suite)
sys.exit(0 if result.wasSuccessful() and result.testsRun >= 114 and not result.skipped else 1)
"""


def check(inputs):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1")
    for digest in (c.WIRING, c.SEALED):
        with tempfile.TemporaryDirectory(prefix="p1-control-test-") as tmp:
            root = Path(tmp) / "SC-OLH-KG"
            if digest == c.SEALED:
                extract_python(root, PROSPECTIVE, "*.py")
                extract_python(root, REFEREE, "dispatch/run_v2_lean_cluster.py", "dispatch/sync_v2_cluster.py")
            else:
                for src in (c.ROOT / "v2_or").rglob("*.py"):
                    dest = root / src.relative_to(c.ROOT)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dest)
            paths = {
                f"v2_or/manifests/{c.META}.json",
                f"paper_artifacts/{c.META}/sealed_manifest.json",
                "paper_artifacts/v2_or_u3_confirm_v1/compact_summary.json",
                *(f"paper_artifacts/{name}/per_run_ledger.csv" for name in c.LEDGER),
                *(p for files in c.EXTERNAL.values() for p in files),
                *(str(p.relative_to(c.ROOT)) for p in (c.ROOT / "controlled_extensions").glob("*.py")),
                *PRIVATE,
            }
            for name in sorted(paths):
                dest = root / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile((inputs if name in PRIVATE else c.ROOT) / name, dest)
            subprocess.run([sys.executable, "-I", "-B", "-c", RUN, digest, *MODULES],
                           cwd=root, env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=c.ROOT)
    check(parser.parse_args().input_root.resolve(strict=True))
