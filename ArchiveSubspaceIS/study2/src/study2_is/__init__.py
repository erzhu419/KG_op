"""Prospective Study 2. Only the frozen computational kernels are imported."""
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT.parent
V22_SHA = "1b7fd67c690b9f9c161508efeff1f22d8c8d340c1c4891cbde00aa4dae0ac360"
STUDY1_SHA = "ba6e4ccf1d2d2663f28964502cab05622fc3417438b71a7938732644e49d9480"
MANIFEST_SHA = "00266f3398565816b0c8082fd8df1923fd167eb510a70b1b1db5743e5833ddb3"


def _digest(paths, base):
    sources = {}
    for path in sorted(paths):
        if path.resolve() != path or not path.is_file():
            raise PermissionError(f"Missing or redirected source {path}")
        sources[str(path.relative_to(base))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest(), sources


def study2_source_provenance():
    """Recompute both historical enumerations without invoking either data loader."""
    src, scripts = PROJECT / "src", PROJECT / "scripts"
    package = src / "archive_subspace_is"
    v22 = [scripts / "run_phase2_v22_study.py"]
    v22.extend(package / f"{n}.py" for n in
               ("__init__", "baselines", "gates_and_estimators", "subspace", "safety_certificates"))
    v22.extend(package / "benchmarks" / f"{n}.py" for n in
               ("__init__", "ieee_corrective_opf", "kf49_nonlinear", "supply_recourse"))
    confirm = [scripts / "run_sealed_confirmation.py", scripts / "run_phase2_dev_study.py"]
    confirm.extend(p for p in src.rglob("*.py") if p.name != "supply_recourse.py")
    dev_sha, _ = _digest(v22, PROJECT)
    confirm_sha, _ = _digest(confirm, PROJECT)
    if (dev_sha, confirm_sha) != (V22_SHA, STUDY1_SHA):
        raise PermissionError("Frozen source digest mismatch")
    code, sources = _digest((p for name in ("src", "scripts")
                             for p in (ROOT / name).rglob("*.py")), ROOT)
    return dict(study2_code_sha=code, source_sha256=sources, source_code_sha=dev_sha,
                confirm_code_sha=confirm_sha)


def _load_kernel(name):
    """Load an authenticated source under study2_is, bypassing the legacy initializer."""
    if name not in ("subspace", "gates_and_estimators", "baselines"):
        raise ImportError("Unregistered Study 2 kernel")
    path = PROJECT / "src" / "archive_subspace_is" / f"{name}.py"
    spec = spec_from_file_location(f"{__name__}.{name}", path)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[spec.name]
        raise
    return module


# baselines imports its two dependencies by relative name. Register both first
# so that all three resolve inside Study 2 without importing benchmark loaders.
study2_source_provenance()
_previous = sys.dont_write_bytecode
sys.dont_write_bytecode = True
try:
    subspace = _load_kernel("subspace")
    gates_and_estimators = _load_kernel("gates_and_estimators")
    baselines = _load_kernel("baselines")
finally:
    sys.dont_write_bytecode = _previous
