"""One exploratory, archive-only table for the completed confirm_v1.1b run.

Usage: python -B ArchiveSubspaceIS_R5_geometry.py /path/to/completed/run
Requires Python 3.10+ and NumPy. Reads the original prepared.json and the two
NPZ archives. Both NPZ files are streamed for SHA-256 authentication. Only U,
tail and k_axis are decoded from each NPZ. No project imports, model fitting,
new random draws, simulation, target scores, output files or registry access.
The full table is printed to stdout only after both archives validate.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

# From the finished.prepare field in the pinned GitHub receipt with SHA-256
# 5487ed5cc7c92892970412a2e4fc8fe97cbd6d6d60ef79b7a2a07e6e30f25c1d.
PREPARE = "c045b801198ebe9d484f2795fd5cbad501bec5612c06098a4c24061968a3809f"
CODE = "ba6e4ccf1d2d2663f28964502cab05622fc3417438b71a7938732644e49d9480"
DOMAINS = ("ieee300", "kf49_2018_2025")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def geometry(U, tail, k_axis):
    """Calculate descriptive statistics of the two already fitted representations."""
    U = np.asarray(U, dtype=np.float64)
    tail = np.asarray(tail, dtype=np.float64)
    d, k = U.shape
    require(0 < k <= k_axis <= d, "Unexpected frozen ranks")
    require(tail.ndim == 2 and tail.shape[1] == d and tail.shape[0] > 0,
            "Invalid tail shape")
    require(np.isfinite(U).all() and np.isfinite(tail).all(), "Nonfinite archive")
    require(np.allclose(U.T @ U, np.eye(k), atol=1e-9, rtol=0), "Basis not orthonormal")

    # Same score, variance convention and stable ordering as frozen
    # src/archive_subspace_is/subspace.py, fit_axis_aligned_subspace.
    scores = tail.mean(axis=0)**2 + 0.5 * (tail.var(axis=0) - 1.0)**2
    require(scores.sum() > 0, "All coordinate scores vanish")
    order = np.argsort(-scores, kind="stable")
    lev = (U * U).sum(axis=1)
    eff = k**2 / (lev @ lev)
    best = np.argsort(-lev, kind="stable")
    rows = []
    for m in dict.fromkeys((k, k_axis)):
        axes = order[:m]
        overlap = lev[axes].sum() / k
        ceiling = lev[best[:m]].sum() / k
        mass = scores[axes].sum() / scores.sum()
        rows.append((d, k, m, eff, eff/d, m/d, overlap, ceiling, mass))
    return rows


def read_bank(folder, domain, metadata):
    path = folder / (domain + ".npz")
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024**2), b""):
            digest.update(block)
        require(digest.hexdigest() == metadata["sha256"], f"Bank mismatch for {domain}")
        handle.seek(0)
        with np.load(handle, allow_pickle=False) as bank:
            U, tail, k_axis = bank["U"], bank["tail"], bank["k_axis"]
    require(U.shape == (metadata["d"], metadata["k_wishart"]), "Basis metadata mismatch")
    require(tail.shape == (metadata["n_tail"], metadata["d"]), "Tail metadata mismatch")
    require(k_axis.shape == () and k_axis.dtype.kind in "iu"
            and int(k_axis) == metadata["k_axis_tuned"], "Axis metadata mismatch")
    return geometry(U, tail, int(k_axis))


def report(folder):
    raw = (folder / "prepared.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PREPARE, "Wrong prepared.json digest")
    meta = json.loads(raw)
    require(meta["config"]["code_sha"] == CODE and meta["config"]["dry_run_dev"] is False,
            "Unexpected release or rehearsal data")
    rows = {name: read_bank(folder, name, meta["domains"][name]) for name in DOMAINS}
    lines = [
        "Exploratory archive geometry in standardized Gaussian input coordinates",
        "",
        "| Domain | d | k | m | Effective count | Effective / d | m/d | C_m | C_max | Score share |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, values in rows.items():
        for d, k, m, eff, frac, base, overlap, cap, share in values:
            lines.append(f"| {name} | {d} | {k} | {m} | {eff:.2f} | {frac:.4f} | "
                         f"{base:.4f} | {overlap:.4f} | {cap:.4f} | {share:.4f} |")
    lines += [
        "",
        "k is the frozen rotated rank. m is the matched or archive-selected axis rank.",
        "C_m is the share of rank-k leverage on the selected m axes. C_max is the",
        "largest possible share on m axes. m/d is the uniform-subset reference.",
        "Score share is the fraction of the frozen marginal ranking score on these axes.",
        "A small effective count means concentrated leverage. These are diagnostics of",
        "latent innovations and cannot identify physical bottlenecks or causal effects.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", type=Path)
    args = parser.parse_args()
    try:
        print(report(args.run_folder))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"Table withheld. {exc}")
