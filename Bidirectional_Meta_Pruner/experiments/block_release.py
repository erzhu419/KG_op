"""Prepare an exact local deployment and scheduleurm arguments. Never submits jobs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex
import subprocess

from block_shard import LIMITS, PILOT, check

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "src", "experiments/postseal_shard.py", "experiments/postseal_external.py",
    "experiments/prospective_cal.py", "experiments/prospective_direct.py",
    "experiments/prospective_data.py", "experiments/block_shard.py",
    "experiments/block_contract.py", "experiments/block_primal.py",
    "experiments/block_data.py", "experiments/block_cal.py",
    "experiments/BLOCK_PROTOCOL.md",
]


def make_release(dest):
    dest.mkdir()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    subprocess.run(["git", "diff", "--quiet", head, "--", *FILES], cwd=ROOT, check=True)
    raw = subprocess.check_output(["git", "archive", head, *FILES], cwd=ROOT)
    subprocess.run(["tar", "xf", "-", "-C", str(dest)], input=raw, check=True)
    files = {str(p.relative_to(dest)): sha256(p.read_bytes()).hexdigest()
             for p in dest.rglob("*") if p.is_file()}
    check(all(name in files for name in FILES[1:]) and "src/__init__.py" in files, "deployment")
    packet = json.dumps(dict(commit=head, files=files), sort_keys=True).encode()
    (dest/"release.json").write_bytes(packet)
    return sha256(packet).hexdigest()


def arguments(stage, pin, cutoff=None):
    check(bool(re.fullmatch("[a-f0-9]{64}", pin)), "pin")
    check((stage != "ref") == bool(cutoff), "barrier")
    n, _ = LIMITS[stage]
    envs = PILOT.parent.parent / "conda_envs"
    cmd = ["env", "CUDA_VISIBLE_DEVICES=", "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1",
           "OPENBLAS_NUM_THREADS=1", "NUMEXPR_NUM_THREADS=1", "VECLIB_MAXIMUM_THREADS=1",
           "PYTHONPATH=.:src:experiments", "PYTHONDONTWRITEBYTECODE=1",
           f"LD_LIBRARY_PATH={envs}/scomp-py310/lib", f"{envs}/bmp-py310-20261129/bin/python",
           "-B", "experiments/block_shard.py", stage,
           "--start", "{start}", "--end", "{end}", "--workers", "{workers}", "--pin", pin]
    if cutoff:
        check(bool(re.fullmatch("[a-f0-9]{64}", cutoff)), "cutoff pin")
        cmd += ["--cutoff-pin", cutoff]
    return ["submit-cpu-batch", "--items", str(n), "--cmd-template", shlex.join(cmd),
            "--cwd", str(PILOT/"code"), "--nodes", ",".join(f"node00{i}" for i in range(1,7)),
            "--signature", "KG_op/BMP/01a26a7a/blocks/"+stage+"/{start}-{end}",
            "--description", "Paper 2 eight blocks "+stage+" CPU {start}-{end}",
            "--ram-mb", "65536", "--project", "KG_op", "--no-auto-requeue",
            "--skip-launch-staging", "--env-spec", "none", "--json"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", type=Path)
    parser.add_argument("--stage", choices=LIMITS)
    parser.add_argument("--pin")
    parser.add_argument("--cutoff-pin")
    args = parser.parse_args()
    if args.prepare:
        print(make_release(args.prepare))
    else:
        print(json.dumps(arguments(args.stage, args.pin, args.cutoff_pin)))
