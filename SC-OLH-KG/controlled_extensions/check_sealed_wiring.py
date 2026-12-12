"""Rebuild only the sealed Python snapshot in a temporary tree and run wiring checks."""

import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

if __package__:
    from . import contract as c
else:
    import contract as c


PROSPECTIVE = "5454c63a56bd8310730c4d425b5a7eaefd1f2f96"
REFEREE = "fa22a8f970b81ce54c58cafcbfc7f812aff130f5"


def extract_python(root, commit, *patterns):
    packed = subprocess.check_output(
        ["git", "archive", "--format=tar", commit, *("SC-OLH-KG/v2_or/" + p for p in patterns)],
        cwd=c.ROOT.parent,
    )
    with tarfile.open(fileobj=io.BytesIO(packed), mode="r:") as archive:
        for item in archive:
            if not item.isfile():
                continue
            relative = Path(item.name).relative_to("SC-OLH-KG/v2_or")
            if ".." in relative.parts or relative.suffix != ".py":
                raise ValueError(item.name)
            output = root / "v2_or" / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(archive.extractfile(item).read())


def check():
    with tempfile.TemporaryDirectory(prefix="sealed-wiring-") as tmp:
        root = Path(tmp) / "SC-OLH-KG"
        extract_python(root, PROSPECTIVE, "*.py")
        extract_python(root, REFEREE, "dispatch/run_v2_lean_cluster.py", "dispatch/sync_v2_cluster.py")
        inputs = [
            f"v2_or/manifests/{c.META}.json",
            "paper_artifacts/v2_or_u3_confirm_v1/compact_summary.json",
            "paper_artifacts/v2_or_rev10_or_complete_v1/facsize_prior_default.pkl",
            *(f"paper_artifacts/{name}/per_run_ledger.csv" for name in c.LEDGER),
            *(p for group in c.EXTERNAL.values() for p in group),
            *(f"controlled_extensions/{name}.py" for name in ("__init__", "contract", "adapters", "test_wiring", "stages", "test_stages")),
        ]
        for relative in inputs:
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(c.ROOT / relative, path)
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        # -I excludes the calling checkout and PYTHONPATH. Only explicitly load this suite.
        subprocess.run([sys.executable, "-I", "-B", "-c", """
import os, sys, unittest
sys.path.insert(0, os.getcwd())
from controlled_extensions import contract as c
c.require_seal()
print("SEALED", c.source_digest(), flush=True)
from controlled_extensions import test_stages, test_wiring
suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in (test_wiring, test_stages))
result = unittest.TextTestRunner(verbosity=2).run(suite)
sys.exit(0 if result.wasSuccessful() and result.testsRun == 12 and not result.skipped else 1)
"""], cwd=root, env=env, check=True)


if __name__ == "__main__":
    check()
