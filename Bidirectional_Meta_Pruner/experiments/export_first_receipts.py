"""Export the locked Study 2 first receipts from a locally available seal.

Run with a sealed directory argument. The default compares without writing.
Only the explicit --write option emits the deidentified reviewer projection.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

PACKAGE = Path(__file__).resolve().parents[1] / "replication_package"
sys.path.insert(0, str(PACKAGE))
import verify_first_receipts as replay  # noqa: E402


def export(seal):
    manifest = (seal / "SHA256SUMS.txt").read_bytes()
    replay.require(hashlib.sha256(manifest).hexdigest() ==
                   "089fdfd675217f1a7109d6ff363179aa24c923bdc0bc978b1c768bbd6e5759b6",
                   "Unexpected source seal")
    digests = {name: sha for sha, name in (s.split() for s in manifest.decode().splitlines())}
    gate = json.loads((replay.DATA / "optionc_study2_confirmation_gate.json").read_bytes())
    rows = []
    for family in replay.FAMILIES:
        folder = seal / f"study2_confirm_v2p1_{family}" / "stage3"
        files = sorted(folder.glob("block_*.json"))
        replay.require(len(files) == 144, f"Unexpected block count for {family}")
        for idx, path in enumerate(files):
            name = replay.source_name(family, idx)
            replay.require(path == seal / name, f"Unexpected block index {idx}")
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            replay.require(digests[name] == digest, f"Source digest mismatch for {name}")
            d = json.loads(raw)
            item = d["item"]
            replay.require(d["manifest_schema"] == gate["manifest_schema"]
                           and d["gate_id"] == gate["gate_id"] and d["family"] == family
                           and d["block_index"] == idx and item["role"] == "target"
                           and sorted(d["arm_order"]) == sorted(gate["arms"]) == sorted(d["arms"]),
                           f"Unexpected source binding for {name}")
            arms = {}
            for arm, metric in d["arms"].items():
                receipt = metric["primary_receipt"]
                replay.require((metric["receipts"] or [None])[0] == receipt,
                               f"First receipt mismatch at {name} {arm}")
                first = [receipt[field] for field in replay.RECEIPT_FIELDS] if receipt else None
                arms[arm] = [metric["wall_sec"], metric.get("stop_reason"), first,
                             metric["primary_quality_label"], metric["y_primary"],
                             metric.get("n_fixed_binaries"), metric.get("witness_retained")]
            rows.append(dict(network=family, block=idx, sha256=digest, archive=d["archive_id"],
                             target=item["item_index"], seed=item["seed"], split=item["split"],
                             l_ref=d["l_ref"], u_ref=d["u_ref"], arms=arms))
    header = {"arm_fields": replay.ARM_FIELDS, "receipt_fields": replay.RECEIPT_FIELDS}
    # One block per line. No machine IDs, receipt IDs, paths, solver traces or models.
    return (json.dumps(header)[:-1] +
            ', "blocks": [\n' +
            ',\n'.join(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
                        for row in rows) + '\n]}\n').encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seal", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    projection = export(args.seal)
    result = replay.check_packet(json.loads(projection), replay.DATA)
    dest = replay.DATA / "first_receipts.json"
    if args.write:
        dest.write_bytes(projection)
    else:
        replay.require(dest.read_bytes() == projection, "Projection differs from exported bytes")
    print(result["n_blocks"], result["n_runs"], hashlib.sha256(projection).hexdigest())
