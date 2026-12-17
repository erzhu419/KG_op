#!/usr/bin/env python3
"""Read-only enriched reporting layer for Study 2 confirmation outputs.

Preserves frozen commit 17f64152's source_sha256 intact while surfacing:
- explicit target, protection_scope, statistical_status, and alpha_j per arm (P1-1),
- separated within_crossing_batch_overshoot vs mandatory_fit_tail for SimultaneousReuse (P2-2),
- distinct (network, intervention) site counts alongside oriented site counts (P2-3).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def _enrich_arm_metadata(arm_name: str, decision_sample: dict | None, m_eligible: int) -> dict:
    if arm_name.startswith("DirectLocal-Betting"):
        return dict(
            target="raw_D_positive",
            protection_scope="local_per_site_family_over_m_e",
            statistical_status="finite_sample_anytime_valid",
            formal_fwer_guarantee=True,
            alpha_j=0.05 / m_eligible if m_eligible > 0 else None,
        )
    if arm_name == "SimultaneousReuse-Certified":
        return dict(
            target="materiality_Z_s_positive",
            protection_scope="unconditional_over_fit_and_inspection",
            statistical_status="finite_sample_anytime_valid",
            formal_fwer_guarantee=True,
            alpha_j=0.05 / (2 * m_eligible) if m_eligible > 0 else None,
        )
    if "Certified" in arm_name:
        return dict(
            target="materiality_Z_s_positive",
            protection_scope="conditional_on_locked_fit_or_transfer",
            statistical_status="finite_sample_anytime_valid",
            formal_fwer_guarantee=True,
            alpha_j=0.05 / m_eligible if m_eligible > 0 else None,
        )
    if "EB-CS" in arm_name:
        return dict(
            target="materiality_Z_s_positive",
            protection_scope="conditional_on_locked_fit_or_transfer",
            statistical_status="finite_sample_anytime_valid_support_dependent",
            formal_fwer_guarantee=True,
            alpha_j=0.05 / m_eligible if m_eligible > 0 else None,
        )
    if any(tok in arm_name for tok in ("VA", "PooledPlusLocalOverride", "ContextualRS")):
        return dict(
            target="economic_heuristic_no_fwer",
            protection_scope="none",
            statistical_status="practical_heuristic_no_fwer_guarantee",
            formal_fwer_guarantee=False,
            alpha_j=None,
        )
    return dict(
        target="non_inspecting_rule_or_fit",
        protection_scope="none",
        statistical_status="deterministic_or_fit_only",
        formal_fwer_guarantee=False,
        alpha_j=None,
    )


def enrich_confirmation_report(run_dir: Path, report_json: Path, out_json: Path, out_md: Path) -> dict:
    report = json.loads(report_json.read_bytes())
    decisions_dir = run_dir / "decisions"

    # Gather exact decision-level overshoot decomposition and distinct site patch counts
    # keyed by scenario_key -> arm -> metrics
    reuse_overshoot = defaultdict(lambda: dict(crossings=0, total_reported_overshoot=0,
                                               within_batch_overshoot=0, mandatory_fit_tail=0))
    distinct_patched_sites = defaultdict(lambda: defaultdict(set))
    oriented_patched_sites = defaultdict(lambda: defaultdict(set))

    if decisions_dir.is_dir():
        for dec_path in sorted(decisions_dir.glob("*.json")):
            dec = json.loads(dec_path.read_bytes())
            code = dec.get("intervention") or dec.get("code")
            scenarios = dec.get("scenarios", {})
            for skey, sdata in scenarios.items():
                batch_size = int(skey.split("-b")[1].split("-")[0]) if "-b" in skey else 1
                arms = sdata.get("arms", sdata)
                if not isinstance(arms, dict):
                    continue
                for arm_name, ares in arms.items():
                    if not isinstance(ares, dict):
                        continue
                    sites = ares.get("sites", {})
                    if not isinstance(sites, dict):
                        continue
                    for net_id, srec in sites.items():
                        if not isinstance(srec, dict):
                            continue
                        if srec.get("patched"):
                            distinct_patched_sites[skey][arm_name].add((net_id, code))
                            sign = srec.get("sign", srec.get("base_sign"))
                            oriented_patched_sites[skey][arm_name].add((net_id, code, sign))
                        if arm_name == "SimultaneousReuse-Certified" and srec.get("first_crossing"):
                            fc = int(srec["first_crossing"])
                            paid = int(srec.get("paid_blocks", 0))
                            within = (-fc) % batch_size
                            total_ov = max(0, paid - fc)
                            fit_tail = max(0, total_ov - within)
                            bucket = reuse_overshoot[skey]
                            bucket["crossings"] += 1
                            bucket["total_reported_overshoot"] += total_ov
                            bucket["within_batch_overshoot"] += within
                            bucket["mandatory_fit_tail"] += fit_tail

    m_by_code = {"B": 32, "E": 32, "P": 16}
    enriched_cells = {}
    cells = report.get("cells", {})
    for skey, cdata in cells.items():
        code = skey.split("-")[0]
        m_e = m_by_code.get(code, 32)
        arms_meta = {}
        arm_dict = cdata.get("arms", {})
        for arm_name in sorted(arm_dict):
            meta = _enrich_arm_metadata(arm_name, None, m_e)
            meta["distinct_patched_sites"] = len(distinct_patched_sites[skey].get(arm_name, set()))
            meta["oriented_patched_sites"] = len(oriented_patched_sites[skey].get(arm_name, set()))
            arms_meta[arm_name] = meta
        enriched_cells[skey] = dict(
            arm_statistical_scopes=arms_meta,
            simultaneous_reuse_overshoot=reuse_overshoot.get(skey, dict(
                crossings=0, total_reported_overshoot=0,
                within_batch_overshoot=0, mandatory_fit_tail=0,
            )),
        )

    out = dict(
        schema_version=1,
        source_report_sha256=hashlib.sha256(report_json.read_bytes()).hexdigest(),
        commit_sha=report.get("commit_sha"),
        dev_freeze_digest=report.get("dev_freeze_digest"),
        decision_digest=report.get("decision_digest"),
        cells_enriched=len(enriched_cells),
        cells=enriched_cells,
    )
    out_bytes = json.dumps(out, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    out_json.write_bytes(out_bytes)

    lines = [
        "# Study 2 Enriched Statistical Scope & Audit Supplement",
        "",
        f"- Source report SHA-256: `{out['source_report_sha256']}`",
        f"- Commit SHA: `{out['commit_sha']}`",
        f"- Dev freeze digest: `{out['dev_freeze_digest']}`",
        f"- Decision digest: `{out['decision_digest']}`",
        "",
        "## Primary Cell (`B-dev-b4-H3650`) Arm Statistical Scope & Distinct Site Counts",
        "",
        "| Arm | Target | Protection scope | Statistical status | alpha_j | Distinct sites | Oriented sites |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    prim = enriched_cells.get("B-dev-b4-H3650", {}).get("arm_statistical_scopes", {})
    for arm_name, m in prim.items():
        aj = f"{m['alpha_j']:.6f}" if m["alpha_j"] is not None else "—"
        lines.append(
            f"| {arm_name} | `{m['target']}` | `{m['protection_scope']}` | `{m['statistical_status']}` "
            f"| {aj} | {m['distinct_patched_sites']} | {m['oriented_patched_sites']} |"
        )
    ov = enriched_cells.get("B-dev-b4-H3650", {}).get("simultaneous_reuse_overshoot", {})
    lines.extend([
        "",
        "## SimultaneousReuse-Certified Overshoot Decomposition (`B-dev-b4-H3650`)",
        "",
        f"- Crossings: `{ov.get('crossings', 0)}`",
        f"- Within-crossing-batch overshoot: `{ov.get('within_batch_overshoot', 0)}`",
        f"- Mandatory fitting tail: `{ov.get('mandatory_fit_tail', 0)}`",
        f"- Total reported overshoot: `{ov.get('total_reported_overshoot', 0)}`",
        "",
    ])
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()
    enrich_confirmation_report(args.run_dir, args.report_json, args.out_json, args.out_md)
    print(json.dumps({"ok": True, "out_json": str(args.out_json), "out_md": str(args.out_md)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
