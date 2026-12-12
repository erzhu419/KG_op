"""Project just the small EB calibration records from the pre-existing local seal."""
import argparse
import hashlib
import io
import json
import math
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments/study2_confirmation_v2p1_SHA256SUMS.txt"


class Primitives(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("Non-primitive calibration record")


def project(seal):
    raw = MANIFEST.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "089fdfd675217f1a7109d6ff363179aa24c923bdc0bc978b1c768bbd6e5759b6":
        raise ValueError("Wrong source manifest")
    hashes = dict(s.split("  ", 1)[::-1] for s in raw.decode().splitlines())
    rows = []
    for family in ("mmcn_p1", "mcnf_b"):
        for archive in range(3):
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
    args = cli.parse_args()
    rows = project(args.seal)
    with args.destination.open("x", encoding="utf-8") as f:
        json.dump(rows, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
