"""Extract timing evidence only. Never deserialize executables, fitted models or full traces."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import io
import json
from export_calibration_indices import Primitives, MANIFEST


def export(seal):
    raw = MANIFEST.read_bytes()
    if sha256(raw).hexdigest() != "089fdfd675217f1a7109d6ff363179aa24c923bdc0bc978b1c768bbd6e5759b6":
        raise ValueError("Unexpected manifest")
    hashes = {p:h for h,p in (line.split() for line in raw.decode().splitlines())}
    rows = []
    for family in ("mmcn_p1", "mcnf_b"):
        for archive in range(3):
            for ordinal in range(60):
                i = 120*archive+60+ordinal
                name = f"study2_confirm_v2p1_{family}/stage2c/cal_{i:04}.pkl"
                b = (seal/name).read_bytes()
                if sha256(b).hexdigest() != hashes[name]:
                    raise ValueError(name)
                r = Primitives(io.BytesIO(b)).load()
                row = [hashes[name],r["l_ref"]]
                for key in ("eb","equiv","lp"):
                    d = r["optset_"+key+"_diag"]
                    probes = [[p[field] for field in ("grid_idx","wall_sec","probe_status","u_best","l_best")]
                              for p in d["probes"]]
                    row.append([d["idx_wit"], d["best_idx"], probes])
                rows.append(row)
    return rows


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("seal", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    with args.destination.open("x") as f:
        json.dump(export(args.seal), f, allow_nan=False, separators=(",",":"))
        f.write("\n")
