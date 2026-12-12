"""Export discovery times and B0 trigger flags from the sealed Study 2 blocks."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replication_package"))
import verify_first_receipts as first  # noqa: E402


def export(seal):
    first.verify()
    source = json.loads(first.pinned(first.DATA / "first_receipts.json", first.PROJECTION_SHA))
    fields = ["t_disc_lref", "t_disc_uref"]
    arms = sorted(source["blocks"][0]["arms"])
    header = dict(first_receipts_sha256=first.PROJECTION_SHA, arm_order=arms, fields=fields,
                  trigger_arm=first.EB + "+B0")
    rows = []
    for b in source["blocks"]:
        path = seal / first.source_name(b["network"], b["block"])
        raw = json.loads(first.pinned(path, b["sha256"]))
        first.require((raw["family"], raw["block_index"], sorted(raw["arms"])) ==
                      (b["network"], b["block"], arms), "Unexpected source identity")
        times = [[raw["arms"][a][k] for k in fields] for a in arms]
        row = dict(sha256=b["sha256"], times=times,
                   ood_triggered=raw["arms"][header["trigger_arm"]]["ood_triggered"])
        rows.append(json.dumps(row, separators=(",", ":"), allow_nan=False))
    return (json.dumps(header)[:-1] + ', "blocks": [\n' + ',\n'.join(rows) + '\n]}\n').encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seal", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    packet = export(args.seal)
    path = first.DATA / "discovery.json"
    if args.write:
        path.write_bytes(packet)
    else:
        first.require(path.read_bytes() == packet, "Projection mismatch")
    print(sha256(packet).hexdigest())
