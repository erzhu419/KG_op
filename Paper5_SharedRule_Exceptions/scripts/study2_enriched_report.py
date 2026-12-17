#!/usr/bin/env python3
"""Read-only enriched reporting layer for Study 2 confirmation outputs (schema v3).

Preserves frozen commit 17f64152's source_sha256 intact while surfacing:
- P1-3: separate operational_target, fallback_orientation, protection_scope,
  statistical_guarantee, and patch_accounting_applicable per arm across all 54 cells,
- P1-4: SHA-256-verified decision-row scan over all 3,456 sealed decision rows separating
  within_batch_overshoot vs mandatory_fit_tail for SimultaneousReuse-Certified,
- P2-3: distinct (network, intervention) site counts alongside oriented site counts
  (marking patch accounting inapplicable for ContextualRS-DES and deterministic/fit arms).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def _enrich_arm_metadata(arm_name: str, m_eligible: int) -> dict:
    if arm_name == "DirectLocal-Betting":
        return dict(
            operational_target="raw_switching_gain_D_positive",
            fallback_orientation="incumbent_keep_action_0",
            protection_scope="local_per_site_family_over_m_e",
            statistical_guarantee="finite_sample_anytime_valid",
            formal_fwer_guarantee=True,
            alpha_j=0.05 / m_eligible if m_eligible > 0 else None,
            patch_accounting_applicable=True,
        )
    if arm_name == "DirectLocal-Betting-DevFallback":
        return dict(
            operational_target="oriented_raw_switching_gain_minus_sD_positive",
            fallback_orientation="best_dev_rule_action_s",
            protection_scope="local_per_site_family_over_m_e",
            statistical_guarantee="finite_sample_anytime_valid",
            formal_fwer_guarantee=True,
            alpha_j=0.05 / m_eligible if m_eligible > 0 else None,
            patch_accounting_applicable=True,
        )
    if arm_name == "SimultaneousReuse-Certified":
        return dict(
            operational_target="materiality_Z_s_both_orientations",
            fallback_orientation="fitted_shared_rule_s_hat_with_preopened_both_signs",
            protection_scope="unconditional_over_fit_and_inspection",
            statistical_guarantee="finite_sample_anytime_valid",
            formal_fwer_guarantee=True,
            alpha_j=0.05 / (2 * m_eligible) if m_eligible > 0 else None,
            patch_accounting_applicable=True,
        )
    if "Certified" in arm_name:
        fb = "best_dev_rule_action_s" if arm_name.startswith("BestDevRule") else "fitted_shared_rule_s_hat"
        return dict(
            operational_target="materiality_Z_s_positive",
            fallback_orientation=fb,
            protection_scope="conditional_on_locked_fit_or_transfer",
            statistical_guarantee="finite_sample_anytime_valid",
            formal_fwer_guarantee=True,
            alpha_j=0.05 / m_eligible if m_eligible > 0 else None,
            patch_accounting_applicable=True,
        )
    if "EB-CS" in arm_name:
        fb = "best_dev_rule_action_s" if arm_name.startswith("BestDevRule") else "fitted_shared_rule_s_hat"
        return dict(
            operational_target="materiality_Z_s_positive",
            fallback_orientation=fb,
            protection_scope="conditional_on_locked_fit_or_transfer",
            statistical_guarantee="finite_sample_anytime_valid_support_dependent",
            formal_fwer_guarantee=True,
            alpha_j=0.05 / m_eligible if m_eligible > 0 else None,
            patch_accounting_applicable=True,
        )
    if arm_name in ("SharedRule-Inspect-VA", "BestDevRule-Inspect-VA"):
        fb = "best_dev_rule_action_s" if arm_name.startswith("BestDevRule") else "fitted_shared_rule_s_hat"
        return dict(
            operational_target="materiality_Z_s_positive",
            fallback_orientation=fb,
            protection_scope="none",
            statistical_guarantee="none_practical_regularized_studentized_heuristic",
            formal_fwer_guarantee=False,
            alpha_j=None,
            patch_accounting_applicable=True,
        )
    if arm_name == "DirectLocal-VA":
        return dict(
            operational_target="raw_switching_gain_D_positive",
            fallback_orientation="incumbent_keep_action_0",
            protection_scope="none",
            statistical_guarantee="none_practical_regularized_studentized_heuristic",
            formal_fwer_guarantee=False,
            alpha_j=None,
            patch_accounting_applicable=True,
        )
    if arm_name == "DirectLocal-VA-DevFallback":
        return dict(
            operational_target="oriented_raw_switching_gain_minus_sD_positive",
            fallback_orientation="best_dev_rule_action_s",
            protection_scope="none",
            statistical_guarantee="none_practical_regularized_studentized_heuristic",
            formal_fwer_guarantee=False,
            alpha_j=None,
            patch_accounting_applicable=True,
        )
    if arm_name == "PooledPlusLocalOverride-DES":
        return dict(
            operational_target="unhurdled_raw_switching_gain_minus_sD",
            fallback_orientation="pooled_fit_or_dev_rule_action_s",
            protection_scope="none",
            statistical_guarantee="none_practical_pooled_override_heuristic",
            formal_fwer_guarantee=False,
            alpha_j=None,
            patch_accounting_applicable=True,
        )
    if arm_name == "ContextualRS-DES":
        return dict(
            operational_target="posterior_expected_raw_operating_savings_D",
            fallback_orientation="direct_bayesian_posterior_decision_no_patch_op",
            protection_scope="none",
            statistical_guarantee="none_practical_contextual_evsi_heuristic",
            formal_fwer_guarantee=False,
            alpha_j=None,
            patch_accounting_applicable=False,
        )
    return dict(
        operational_target="none_non_inspecting_rule_or_fit",
        fallback_orientation="deterministic_rule_or_fit_only",
        protection_scope="none",
        statistical_guarantee="deterministic_or_fit_only",
        formal_fwer_guarantee=False,
        alpha_j=None,
        patch_accounting_applicable=False,
    )


def _site_counts_from_patch_accounting(patch_accounting: dict) -> tuple[int, int, int]:
    """Compute (distinct_sites, oriented_sites, total_root_patches) from patches_by_root."""
    pbr = patch_accounting.get("patches_by_root", {})
    distinct: set[tuple[str, str]] = set()
    oriented: set[tuple[str, str, str]] = set()
    total_patches = 0
    for plist in pbr.values():
        for entry in plist:
            total_patches += 1
            parts = str(entry).split("|")
            if len(parts) >= 3:
                distinct.add((parts[0], parts[1]))
                oriented.add((parts[0], parts[1], parts[2]))
            elif len(parts) == 2:
                distinct.add((parts[0], parts[1]))
                oriented.add((parts[0], parts[1], ""))
    return len(distinct), len(oriented), total_patches


def _scan_verified_decision_rows(
    run_dir: Path, decision_manifest_path: Path
) -> tuple[int, dict[str, dict]]:
    """Verify SHA-256 of every sealed decision row and decompose SimultaneousReuse overshoot."""
    dm = json.loads(decision_manifest_path.read_bytes())
    row_hashes: dict[str, list[str]] = dm["row_sha256"]
    expected_total = sum(len(v) for v in row_hashes.values())

    reuse_row_ov = defaultdict(lambda: dict(
        crossings=0,
        fit_crossing_events=0,
        total_reported_overshoot=0,
        within_batch_overshoot=0,
        mandatory_fit_tail=0,
        source="verified_decision_rows",
    ))

    verified_rows = 0
    for skey, expected_list in sorted(row_hashes.items()):
        for root_id, expected_sha in enumerate(expected_list):
            row_path = run_dir / "decisions" / skey / f"r{root_id}.json"
            if not row_path.is_file():
                raise FileNotFoundError(f"Missing sealed decision row: {row_path}")
            raw = row_path.read_bytes()
            actual_sha = hashlib.sha256(raw).hexdigest()
            if actual_sha != expected_sha:
                raise ValueError(
                    f"SHA-256 mismatch for {row_path}: got {actual_sha}, expected {expected_sha}"
                )
            verified_rows += 1
            row = json.loads(raw)
            batch_size = int(row["scenario"]["batch_size"])
            sr = row["methods"]["SimultaneousReuse-Certified"]
            ovs = sr["batch_overshoot"]
            fcvs = sr["first_crossing_visit"]
            fits = sr["fit_blocks"]
            paids = sr["paid_blocks"]
            fcs_list = sr.get("fit_crossings", [None] * len(ovs))
            for ov, fcv, fb, paid, fcs in zip(ovs, fcvs, fits, paids, fcs_list, strict=True):
                if fcs is not None and any(x is not None for x in fcs):
                    reuse_row_ov[skey]["fit_crossing_events"] += 1
                if fcv is not None:
                    fcv_i = int(fcv)
                    ov_i = int(ov)
                    fb_i = int(fb)
                    paid_i = int(paid)
                    within = (-fcv_i) % batch_size
                    # Exact decomposition: paid_i - fcv_i == ov_i == within + mandatory_fit_tail
                    if paid_i - fcv_i != ov_i:
                        raise ValueError(
                            f"Overshoot mismatch on {skey} r{root_id}: paid={paid_i}, fcv={fcv_i}, ov={ov_i}"
                        )
                    fit_tail = ov_i - within
                    if fit_tail < 0:
                        raise ValueError(
                            f"Negative mandatory_fit_tail on {skey} r{root_id}: ov={ov_i}, within={within}"
                        )
                    if fcv_i > fb_i and fit_tail != 0:
                        raise ValueError(
                            f"Post-fit crossing had nonzero fit_tail on {skey} r{root_id}: fcv={fcv_i}, fb={fb_i}, fit_tail={fit_tail}"
                        )
                    bkt = reuse_row_ov[skey]
                    bkt["crossings"] += 1
                    bkt["total_reported_overshoot"] += ov_i
                    bkt["within_batch_overshoot"] += within
                    bkt["mandatory_fit_tail"] += fit_tail

    if verified_rows != expected_total:
        raise ValueError(f"Expected {expected_total} verified rows, got {verified_rows}")
    return verified_rows, dict(reuse_row_ov)


def enrich_confirmation_report(
    run_dir: Path | None,
    report_json: Path,
    out_json: Path,
    out_md: Path,
    *,
    require_complete_rows: bool = False,
) -> dict:
    report = json.loads(report_json.read_bytes())

    scanned_rows = 0
    reuse_row_ov: dict[str, dict] = {}
    if run_dir is not None and (run_dir / "decision_manifest.json").is_file() and (run_dir / "decisions").is_dir():
        scanned_rows, reuse_row_ov = _scan_verified_decision_rows(
            run_dir, run_dir / "decision_manifest.json"
        )
    elif require_complete_rows:
        raise FileNotFoundError(
            f"--require-complete-rows specified but sealed decision rows not found under {run_dir}"
        )

    m_by_code = {"B": 32, "E": 32, "P": 16}
    enriched_cells = {}
    cells = report.get("cells", {})
    for skey, cdata in sorted(cells.items()):
        code = skey.split("-")[0]
        m_e = m_by_code.get(code, 32)
        roots = int(cdata.get("roots", 64))
        arms_meta = {}
        arm_dict = cdata.get("methods", cdata.get("arms", {}))
        for arm_name in sorted(arm_dict):
            mrec = arm_dict[arm_name]
            meta = _enrich_arm_metadata(arm_name, m_e)
            if meta["patch_accounting_applicable"]:
                dist_n, orient_n, tot_p = _site_counts_from_patch_accounting(
                    mrec.get("patch_accounting", {})
                )
                meta["distinct_patched_sites"] = dist_n
                meta["oriented_patched_sites"] = orient_n
                meta["total_root_patches"] = tot_p
            else:
                meta["distinct_patched_sites"] = None
                meta["oriented_patched_sites"] = None
                meta["total_root_patches"] = None
            meta["mean_paid_blocks"] = float(mrec.get("mean_paid_blocks", 0.0))
            meta["mean_batch_overshoot"] = float(mrec.get("mean_batch_overshoot", 0.0))
            arms_meta[arm_name] = meta

        sr_rec = arm_dict.get("SimultaneousReuse-Certified", {})
        sr_patches = sum(
            sr_rec.get("patch_accounting", {}).get("root_patch_counts", {}).values()
        )
        mean_ov = float(sr_rec.get("mean_batch_overshoot", 0.0))
        if scanned_rows > 0:
            ov_info = reuse_row_ov.get(
                skey,
                dict(
                    crossings=0,
                    fit_crossing_events=0,
                    total_reported_overshoot=0,
                    within_batch_overshoot=0,
                    mandatory_fit_tail=0,
                    source="verified_decision_rows",
                ),
            )
            if ov_info["crossings"] != int(sr_patches):
                raise ValueError(
                    f"Crossing mismatch on {skey}: row scan {ov_info['crossings']} != report {sr_patches}"
                )
            if abs(ov_info["total_reported_overshoot"] / roots - mean_ov) > 1e-9:
                raise ValueError(
                    f"Mean overshoot mismatch on {skey}: row scan {ov_info['total_reported_overshoot'] / roots} != report {mean_ov}"
                )
            ov_info = dict(ov_info, mean_batch_overshoot_per_root=mean_ov)
        else:
            ov_info = dict(
                crossings=int(sr_patches),
                fit_crossing_events=None,
                mean_batch_overshoot_per_root=mean_ov,
                total_reported_overshoot=int(round(mean_ov * roots)),
                within_batch_overshoot=None,
                mandatory_fit_tail=None,
                source="confirm_report_summary_only",
            )
        enriched_cells[skey] = dict(
            arm_statistical_scopes=arms_meta,
            simultaneous_reuse_overshoot=ov_info,
        )

    out = dict(
        schema_version=3,
        reporter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_report_sha256=hashlib.sha256(report_json.read_bytes()).hexdigest(),
        commit_sha=report.get("commit_sha"),
        dev_freeze_digest=report.get("dev_freeze_digest"),
        decision_digest=report.get("decision_digest"),
        verified_decision_rows=scanned_rows,
        cells_enriched=len(enriched_cells),
        cells=enriched_cells,
    )
    out_bytes = json.dumps(out, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    out_json.write_bytes(out_bytes)

    lines = [
        "# Study 2 Enriched Statistical Scope & Audit Supplement (Schema v3)",
        "",
        f"- Source report SHA-256: `{out['source_report_sha256']}`",
        f"- Reporter script SHA-256: `{out['reporter_sha256']}`",
        f"- Commit SHA: `{out['commit_sha']}`",
        f"- Dev freeze digest: `{out['dev_freeze_digest']}`",
        f"- Decision digest: `{out['decision_digest']}`",
        f"- Verified sealed decision rows scanned: `{out['verified_decision_rows']}`",
        "",
        "## Primary Cell (`B-dev-b4-H3650`) Arm Targets, Protection Scopes & Site Counts",
        "",
        "| Arm | Operational target | Fallback orientation | Protection scope | Statistical guarantee | alpha_j | Distinct sites | Oriented sites | Root patches |",
        "|---|---|---|---|---|---:|---:|---:|---:|",
    ]
    prim = enriched_cells.get("B-dev-b4-H3650", {}).get("arm_statistical_scopes", {})
    for arm_name, m in prim.items():
        aj = f"{m['alpha_j']:.6f}" if m["alpha_j"] is not None else "—"
        ds = str(m["distinct_patched_sites"]) if m["patch_accounting_applicable"] else "N/A"
        os_ = str(m["oriented_patched_sites"]) if m["patch_accounting_applicable"] else "N/A"
        rp = str(m["total_root_patches"]) if m["patch_accounting_applicable"] else "N/A"
        lines.append(
            f"| {arm_name} | `{m['operational_target']}` | `{m['fallback_orientation']}` "
            f"| `{m['protection_scope']}` | `{m['statistical_guarantee']}` | {aj} | {ds} | {os_} | {rp} |"
        )

    lines.extend([
        "",
        "## SimultaneousReuse-Certified Row-Verified Overshoot Decomposition (All Non-Zero Cells)",
        "",
        "| Cell | Crossings (64 roots) | Fit crossings | Within-batch overshoot | Mandatory fit tail | Total overshoot | Mean / root | Source |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for skey, ec in sorted(enriched_cells.items()):
        ov = ec["simultaneous_reuse_overshoot"]
        if ov.get("crossings", 0) > 0:
            fc = "—" if ov["fit_crossing_events"] is None else str(ov["fit_crossing_events"])
            wb = "—" if ov["within_batch_overshoot"] is None else str(ov["within_batch_overshoot"])
            ft = "—" if ov["mandatory_fit_tail"] is None else str(ov["mandatory_fit_tail"])
            lines.append(
                f"| {skey} | {ov['crossings']} | {fc} | {wb} | {ft} "
                f"| {ov['total_reported_overshoot']} | {ov['mean_batch_overshoot_per_root']:.3f} | `{ov['source']}` |"
            )
    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--require-complete-rows", action="store_true")
    args = parser.parse_args()
    out = enrich_confirmation_report(
        args.run_dir,
        args.report_json,
        args.out_json,
        args.out_md,
        require_complete_rows=args.require_complete_rows,
    )
    print(json.dumps({
        "ok": True,
        "schema_version": out["schema_version"],
        "verified_decision_rows": out["verified_decision_rows"],
        "out_json": str(args.out_json),
        "out_md": str(args.out_md),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
