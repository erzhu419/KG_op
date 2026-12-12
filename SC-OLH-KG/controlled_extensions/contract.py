"""Read-only source and roster checks. No simulator, fitting or scheduler imports."""

import csv
import hashlib
import io
import json
from dataclasses import astuple, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEALED = "fe8df9098424907147128161afda75d752cc0a8ab47e4357251f05da6206462b"
WIRING = "278f6f6669ae44feccf35a6a12a815e1bd976f8c5cf80b614b500de4237e09e3"
MANIFEST = "5e08ec244f983164b822eeb0d879dfe22e92f8f52822f8e673f43c11abba3496"
SEALED_MANIFEST = "5783fbf16ab7153e565d338fc246af8bbfda2f34a1cda704058d6d44ac23bb33"
META = "v2_or_metaprior_opsd_confirm_v1"
FAC = "v2_or_plan_b_facsize_diagnostics_v1"
LEDGER = {
    META: "a3b93f6e8cfea3550ab12375802b550e8d0f0beca313134ed41e65a764c459eb",
    FAC: "e8d343b5f2ec33355d90b7ee2aebfb83bd9674c3492b0f11d2647b7957f26110",
}
ROSTER = {
    META: "deab8c0f343161adcf0f15ef09f61ffd8961d269b2364046d576c4ce23a83a3e",
    FAC: "e88046556136b9a9f296b18392e3854082ec31a9b8ef4f9e4b54bb6439ef66ae",
}
# Pinned U3 source digests keep historical outcome files out of search workers.
ARCHIVES = {
    "Inventory_CrossHorizon": "e6a3a20bfa551eae01f387ad5bb151df199e1a4f7e7aa2caf8457d57e6388091",
    "Queueing_CrossHorizon": "a6af428f1cbcc8e061f265e047360ad5c81777d0ef3e69b1bba5c992a901efb7",
    "Traffic_Ingolstadt": "0bec9901da3af7b1861f152b914ac38a62b304d30f41a2427f32b12455119d49",
    "OPSD_EuroGrid": "9cb5021741c77f7b59dd172d99546c1c6d95cf933b93811e14eece07ab525e8a",
}
EXTERNAL = {
    "Traffic_Ingolstadt": {
        "data/ingolstadt21/decision_space.json":
            "86bdb6504ce9f1fd31388ad4d30b37312e7f136d67aad181cdc34362aa4659a0",
    },
    "OPSD_EuroGrid": {
        "data/opsd.py": "0f1528a0ac86905567e1fffff1da2f6792e0768feac1190beed02ee7d8df4767",
        "data/external/opsd_time_series_extended_v2.npz":
            "b4c35b0c2ddf8e4fc1902bcc6b513d70524a1a5b1f346db90d60866316ad5fa6",
    },
}
FAC_PRIOR = "e38318f81b2fb3fb7a677bac5bf09fbf0befa920b7a816f9c7701978b87a88cb"
STRUCTURE = ("Unary36", "NoWhitening", "NoPruning", "NoLowpass")
OPTIONAL = "Triple52"
FALLBACK = ("SingleSharedFallback-Trace", "SingleSharedFallback-ColdTarget")
REFERENCES = ("ColdInit-MetaPrior-SURE-ECKG", "ColdInit-SourceBasisWeak-ECKG", "ColdPsi-TargetGP-ECKG")
FAC_REFERENCES = tuple(f"{m}KG-{s}" for m in ("SingleSlot", "Cascade") for s in ("Trace", "ColdTarget"))


def checked(path, digest):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return raw


def source_digest():
    h = hashlib.sha256()
    for p in sorted((ROOT / "v2_or").rglob("*.py")):
        h.update(p.relative_to(ROOT).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def require_seal():
    if source_digest() != SEALED:
        raise RuntimeError("Production requires the sealed v2_or snapshot")


def manifest_identity():
    """Return the exact pre-run contract and the observed file identity."""
    raw = (ROOT / "v2_or/manifests" / f"{META}.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest == MANIFEST:
        return json.loads(raw), digest
    if digest != SEALED_MANIFEST:
        raise ValueError("Unknown META manifest bytes")
    # campaign_runner appends these fields after the historical audit.
    doc = json.loads(raw)
    if (doc.pop("sealed_complete") is not True
            or doc.pop("sealed_utc") != "2026-11-20T12:09:42.527042+00:00"
            or doc.pop("sealed_execution_code_sha256") != SEALED):
        raise ValueError("Wrong META seal")
    original = (json.dumps(doc, indent=2) + "\n").encode()
    if hashlib.sha256(original).hexdigest() != MANIFEST:
        raise ValueError("Sealed META does not reconstruct the historical contract")
    return doc, digest


def manifest():
    return manifest_identity()[0]


def archive_digest(family):
    if family not in {f["name"] for f in manifest()["families"]}:
        raise ValueError("Unknown source family")
    u3 = json.loads(checked(
        ROOT / "paper_artifacts/v2_or_u3_confirm_v1/compact_summary.json",
        "5b08b74d97e763aba9f678a22c11de6bb7d323f2524fd50b24b12b0e14b906b9"))
    if u3["execution_code_sha256"] != manifest()["reuse_source_execution_code_sha256"]:
        raise ValueError("Mismatched source receipt")
    return u3["prior_diagnostics"][family]["archive_sha256"]


@dataclass(frozen=True)
class Cell:
    family: str
    index: int
    task_id: str
    rep_seed: int
    seed: int
    audit_seed: int
    fingerprint: str = ""


def check_roster(campaign, roster):
    raw = json.dumps([astuple(r) for r in roster], separators=(",", ":")).encode()
    if hashlib.sha256(raw).hexdigest() != ROSTER[campaign]:
        raise ValueError("Unsealed pairing metadata")


def cells(campaign):
    """Preflight only. Route only this projection to the search worker."""
    refs = REFERENCES if campaign == META else FAC_REFERENCES
    raw = checked(ROOT / "paper_artifacts" / campaign / "per_run_ledger.csv", LEDGER[campaign])
    grouped = {}
    for row in csv.DictReader(io.StringIO(raw.decode())):
        method = row["method_name"]
        if method not in refs:
            continue
        cell = Cell(row.get("family", "FACSIZE-Ext"), int(row["target_task_idx"]), row["task_id"],
                    int(row["rep_seed"]), int(row["seed" if campaign == META else "cell_seed"]),
                    int(row["audit_seed"]), row.get("task_fingerprint", ""))
        if cell.seed != cell.rep_seed + 10_007 * cell.index or method in grouped.setdefault(cell, set()):
            raise ValueError(f"Invalid stream {cell}")
        grouped[cell].add(method)
    if len(grouped) != (172 if campaign == META else 48) or any(v != set(refs) for v in grouped.values()):
        raise ValueError("Incomplete paired roster")
    roster = tuple(grouped)
    check_roster(campaign, roster)
    return roster
