"""Recover blinded scientific excerpts from historical internal plans, without writing by default."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "replication_package/data"
OUT = DATA / "protocols.json"


def historical(revision, filename, *, current=True):
    def git(*args):
        return check_output(["git", *args], cwd=BASE)
    path = "Bidirectional_Meta_Pruner/" + filename
    raw = git("show", revision + ":" + path)
    if current and raw != (BASE / filename).read_bytes():
        raise ValueError("Historical document has changed since freeze")
    stamp = git("show", "-s", "--format=%cI", revision).decode().strip()
    time = datetime.fromisoformat(stamp).astimezone(timezone.utc).isoformat()
    return raw, dict(recorded_utc=time, document_sha256=sha256(raw).hexdigest())


def export():
    raw, one = historical("96535679", "experiments/phase1b_tracka_frozen_manifest.json")
    manifest = json.loads(raw)
    plan = manifest["statistical_inference_plan"].copy()
    del plan["stopping_rule_on_dynamic_failure"]  # Internal correspondence reference.
    one.update(manifest_content_sha256=manifest["provenance"]["manifest_content_sha256"],
               inference=plan, shift=manifest["active_ood_protocol"])
    raw, method = historical("e6fb8610", "experiments/phase1b_tracka_launch_binding.json")
    binding = json.loads(raw)
    if binding["historic_manifest_binding"]["manifest_file_sha256"] != one["document_sha256"]:
        raise ValueError("Study 1 manifest changed")
    method.update(test=binding["frozen_primary_hypothesis_test_spec"])
    raw, before = historical("0819d090", "experiments/phase1b_tracka_launch_binding.json", current=False)
    before.update(test=json.loads(raw)["frozen_primary_hypothesis_test_spec"])
    if before["test"] != method["test"]:
        raise ValueError("Changed Study 1 tests after interruption")
    raw, abort = historical("23d74a80", "experiments/phase1b_tracka_v1_attempt1_aborted_ledger.json")
    receipt = json.loads(raw)["settled_receipts"][-1]
    if "10/478" not in receipt["notes"]:
        raise ValueError("Missing reservation failure count")
    abort.update(settled_utc=receipt["settled_utc"], protected_attempts=478,
                 failures=receipt["n_budget_contract_failures"], charged_h=receipt["actual_spent_core_hours"])
    for revision, expected in (("0819d090", "0.50"), ("e6fb8610", "2.00")):
        raw, _ = historical(revision, "src/rendezvous/tracka_dynamic_protocol.py", current=expected=="2.00")
        if "LEARNING_TEARDOWN_BUFFER_SEC: float = " + expected not in raw.decode().splitlines():
            raise ValueError("Unexpected timing constant")
    abort.update(initial_buffer_s=.5, final_buffer_s=2.)
    raw, two = historical("3cd31bd8", "workflow/optionc_study2_preregistration.md")
    two["scientific_excerpt"] = raw.decode().splitlines()[78:106]
    raw, code = historical("3cd31bd8", "experiments/run_optionc_study2_confirmation.py")
    code["secondary_tests"] = raw.decode().splitlines()[2470:2475]
    return (json.dumps(dict(study1=one, study1_initial=before, study1_interruption=abort,
                           study1_launch=method, study2=two, study2_analysis=code),
                       ensure_ascii=False, indent=2) + "\n").encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    body = export()
    if args.write:
        OUT.write_bytes(body)
    if OUT.read_bytes() != body:
        raise ValueError("Protocol extraction changed")
    print(sha256(body).hexdigest())
