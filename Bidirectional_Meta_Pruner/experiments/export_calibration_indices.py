"""Project just the small EB calibration records from the pre-existing local seal."""
import argparse
import hashlib
import io
import json
import math
import pickle
import pickletools
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments/study2_confirmation_v2p1_SHA256SUMS.txt"


class Primitives(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("Non-primitive calibration record")


def witness_summary(raw):
    """Read only scalar metadata. Never unpickle a model or run a predictor."""
    fields = {"q_hat", "order_statistic_k", "n_cal", "n_finite", "n_infinite"}
    marked = False
    pending = None
    values = {}
    for op, x, _ in pickletools.genops(raw):
        if x == "spec_witness_eb":
            marked = True
        if not marked or op.name == "MEMOIZE":
            continue
        if pending:
            if op.name not in ("BINFLOAT", "BININT1") or pending in values:
                raise ValueError("Unexpected calibration metadata")
            values[pending] = x
            pending = None
            if values.keys() == fields:
                return values
        elif isinstance(x, str) and x in fields:
            pending = x
    raise ValueError("Incomplete calibration summary")


def project(seal, witness_padding=False):
    raw = MANIFEST.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "089fdfd675217f1a7109d6ff363179aa24c923bdc0bc978b1c768bbd6e5759b6":
        raise ValueError("Wrong source manifest")
    hashes = dict(s.split("  ", 1)[::-1] for s in raw.decode().splitlines())
    rows = []
    for family in ("mmcn_p1", "mcnf_b"):
        for archive in range(3):
            if witness_padding:
                name = f"study2_confirm_v2p1_{family}/stage2/archive_{archive}_loc.pkl"
                raw = (seal/name).read_bytes()
                if hashlib.sha256(raw).hexdigest() != hashes[name]:
                    raise ValueError(name)
                rows.append(dict(family=family, archive=archive, sha256=hashes[name], **witness_summary(raw)))
                continue
            for ordinal in range(60):
                idx = 120 * archive + 60 + ordinal
                name = f"study2_confirm_v2p1_{family}/stage2c/cal_{idx:04}.pkl"
                b = (seal / name).read_bytes()
                if hashlib.sha256(b).hexdigest() != hashes[name]:
                    raise ValueError(name)
                record = Primitives(io.BytesIO(b)).load()
                item, d = record["item"], record["optset_eb_diag"]
                if (record["family"], item["archive_id"], item["item_index"], item["split"],
                    item["local_idx"]) != (family, archive, idx, "cal", ordinal):
                    raise ValueError("Calibration identity")
                if not (0 < record["l_ref"] < math.inf and record["idx_eb"] == d["best_idx"]):
                    raise ValueError("Reference or index")
                probes = []
                for p in d["probes"]:
                    hit = p["u_best"] is not None and p["u_best"] <= 1.01 * record["l_ref"]
                    if hit != p["feasible"] or hit != (p["probe_status"] == "found"):
                        raise ValueError("Not a verified upper bound")
                    probes.append([p["grid_idx"], p["probe_status"]])
                rows.append([family, archive, ordinal, hashes[name], d["idx_wit"], d["best_idx"],
                             d["wall_sec"], probes])
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("seal", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--witness-padding", action="store_true", help="Export six archived witness order statistics")
    args = cli.parse_args()
    rows = project(args.seal, args.witness_padding)
    with args.destination.open("x", encoding="utf-8") as f:
        json.dump(rows, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
