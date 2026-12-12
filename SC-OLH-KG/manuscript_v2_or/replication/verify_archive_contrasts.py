"""Verify and tabulate paired archive comparisons from the two frozen ledgers.

Run in the extracted supplement with `python verify_archive_contrasts.py`.
Add `--output archive_contrasts.json` for the complete deterministic readout.
Uses only the packaged campaign manifests, CSV ledgers and SciPy. No simulation,
posterior reconstruction, target fitting, or access to historical job folders.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import statistics as stats
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import t as student_t


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] if HERE.parts[-2:] == ("manuscript_v2_or", "replication") else HERE
CODE_SHA = "fe8df9098424907147128161afda75d752cc0a8ab47e4357251f05da6206462b"
# Original campaign manifest and per-run ledger SHA-256, respectively.
INPUTS = {
    "v2_or_eckg_sure_confirm_v1": (
        "249842acb4e0a34a1c671123dc83d02e526c409e5f4bda3bd27d625a97a5037b",
        "6a15ba9ed6fd2f684ce46ad662c3a919c06bf266249a9acbe6396a821b934596",
    ),
    "v2_or_metaprior_opsd_confirm_v1": (
        "5e08ec244f983164b822eeb0d879dfe22e92f8f52822f8e673f43c11abba3496",
        "a3b93f6e8cfea3550ab12375802b550e8d0f0beca313134ed41e65a764c459eb",
    ),
}
DOMAINS = {
    "Inventory_CrossHorizon": "Inventory",
    "Queueing_CrossHorizon": "Staffing",
    "OPSD_EuroGrid": "Grid",
    "Traffic_Ingolstadt": "Traffic",
}
ARMS = {
    "warm": "GP-FTA-ECKG",
    "cold": "ColdInit-MetaPrior-SURE-ECKG",
    "weak": "ColdInit-SourceBasisWeak-ECKG",
    "target": "ColdPsi-TargetGP-ECKG",
    "marginal": "GP-FTA-FeasibleKG",
    "single_slot": "GP-FTA-SingleSlotKG",
    "loo": "GP-FTA-LOO-ECKG",
    "ca_ts": "PublicPsi-TargetGP-TS",
}
TRANSFER = [("target", "warm"), ("target", "cold"), ("weak", "cold"), ("cold", "warm")]
MAIN = [(arm, "warm") for arm in ("marginal", "single_slot", "loo", "ca_ts")]


def checked_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return data


def load_inputs(root=ROOT):
    sc = root / "SC-OLH-KG"
    for name, (manifest_sha, ledger_sha) in INPUTS.items():
        manifest = sc / "v2_or" / "manifests" / (name + ".json")
        ledger = sc / "paper_artifacts" / name / "per_run_ledger.csv"
        spec = json.loads(checked_bytes(manifest, manifest_sha))
        rows = csv.DictReader(io.StringIO(checked_bytes(ledger, ledger_sha).decode("utf-8")))
        yield spec, list(rows)


def task_identity(family, index):
    config = family["target_config"]
    if family["kind"] in ("inventory", "queueing"):
        horizon = config["horizons"][index % len(config["horizons"])]
        prefix = "inv" if family["kind"] == "inventory" else "queue"
        return f"{prefix}_H{horizon}_{index:03d}", 2 * horizon
    if family["name"] == "Traffic_Ingolstadt":
        return f"traffic_tls21_d44_{index:03d}", 44
    return f"opsd_{config['markets'][index]}_d336", 336


def expected_rows(spec):
    """Campaign roster keyed by domain, task index, base seed and method."""
    for family in spec["families"]:
        name = family["name"]
        config = family["target_config"]
        count = len(config["markets"]) if "markets" in config else config["n_tasks"]
        for idx in range(count):
            task, dim = task_identity(family, idx)
            for rep in family["target_eval_seeds"]:
                seed = rep + 10007 * idx
                for arm in family["arms"]:
                    method = arm["name"]
                    yield (name, idx, rep, method), {
                        "task_id": task, "policy_dim": dim, "seed": seed,
                        "search_seed": seed + 100003, "verif_seed": seed + 200007,
                        "audit_seed": family["audit_seed_base"] + 997 * idx,
                        "job_id": f"sv_{name}_N60_t{idx:02d}_s{rep}_{method}",
                        "n_online_steps": 60, "search_calls_used": 136, "target_call_cap": 516,
                        "manifest_sha256": INPUTS[spec["campaign_name"]][0],
                        "execution_code_sha256": CODE_SHA,
                    }


def check_outcome(row):
    job = row["job_id"]
    slot, calls = row["selected_slot"], int(row["verification_calls_used"])
    if calls not in {"0": (112, 240), "1": (240,), "2": (380,), "": (380,)}.get(slot, ()):
        raise ValueError(f"{job}: invalid slot or verification calls")
    if int(row["total_target_calls"]) != 136 + calls:
        raise ValueError(f"{job}: invalid total calls")
    certified = slot != ""
    if row["certified"] != str(certified) or row["decision_state"] != (
        "certified_deployment" if certified else "abstention"
    ):
        raise ValueError(f"{job}: inconsistent certification")
    anchor = float(row["anchor_mc_obj"])
    loss = float(row["status_quo_loss"])
    if not math.isfinite(anchor) or not math.isfinite(loss):
        raise ValueError(f"{job}: nonfinite cost")
    deployed = row["certified_deployed_mc_obj"]
    if (certified and loss != float(deployed)) or (not certified and (deployed or loss != anchor)):
        raise ValueError(f"{job}: inconsistent operating cost")
    return anchor, loss, certified


def paired_panel(inputs):
    panel, anchors = defaultdict(dict), {}
    for spec, rows in inputs:
        roster = dict(expected_rows(spec))
        for row in rows:
            key = (row["family"], int(row["target_task_idx"]), int(row["rep_seed"]), row["method_name"])
            if key not in roster or key[-1] in panel[key[:3]]:
                raise ValueError(f"Duplicate or unexpected row {key}")
            for field, expected in roster.pop(key).items():
                if row[field] != str(expected):
                    raise ValueError(f"{key}: inconsistent {field}")
            anchor, loss, certified = check_outcome(row)
            if anchors.setdefault(key[:2], anchor) != anchor:
                raise ValueError(f"{key}: inconsistent task anchor across arms or seeds")
            panel[key[:3]][key[-1]] = (loss, certified, int(row["total_target_calls"]))
        if roster:
            raise ValueError(f"Missing campaign row {next(iter(roster))}")
    if len(panel) != 172 or any(set(cell) != set(ARMS.values()) for cell in panel.values()):
        raise ValueError("Incomplete eight-arm stream pairing")
    counts = Counter(key[:2] for key in panel)
    if len(counts) != 86 or set(counts.values()) != {2}:
        raise ValueError("Expected two distinct streams per task")
    scales = {}
    for family, label in DOMAINS.items():
        values = [v for (f, _), v in anchors.items() if f == family]
        if len(values) != (14 if label == "Grid" else 24):
            raise ValueError(f"Invalid {label} task count")
        scales[family] = stats.stdev(values)
        if not math.isfinite(scales[family]) or scales[family] <= 0:
            raise ValueError(f"Invalid {label} anchor scale")
    return panel, scales


def describe(values):
    """Two-sided task-paired Student interval with a fixed absolute W/L/T tolerance."""
    n = len(values)
    mean, se = stats.mean(values), stats.stdev(values) / math.sqrt(n)
    half = float(student_t.ppf(.975, n - 1)) * se
    p = float(2 * student_t.sf(abs(mean) / se, n - 1)) if se else float(mean == 0)
    wins, losses = sum(x > 1e-12 for x in values), sum(x < -1e-12 for x in values)
    return dict(n_tasks=n, mean=mean, median=stats.median(values), se=se,
                ci95=[mean - half, mean + half], p_raw=p, wlt=[wins, losses, n - wins - losses])


def contrast(panel, scales, left, right):
    diffs = defaultdict(list)
    events = {event: [] for event in ("both", "left_only", "right_only", "neither")}
    for (family, idx, _), cell in sorted(panel.items()):
        loss_a, a, _ = cell[ARMS[left]]
        loss_b, b, _ = cell[ARMS[right]]
        value = loss_a - loss_b
        diffs[family, idx].append(value)
        event = ("both" if b else "left_only") if a else ("right_only" if b else "neither")
        events[event].append(value / scales[family])
    tasks = {key: stats.mean(vals) for key, vals in diffs.items()}
    standardized = {key: x / scales[key[0]] for key, x in tasks.items()}
    pooled = describe(list(standardized.values()))
    by_domain, leave_out = {}, {}
    for family, label in DOMAINS.items():
        native = [x for (f, _), x in tasks.items() if f == family]
        by_domain[label] = {
            "native": describe(native),
            "contribution_sd": math.fsum(native) / scales[family] / len(tasks),
        }
        leave_out[label] = describe([x for (f, _), x in standardized.items() if f != family])
    by_event = {k: {"streams": len(v), "contribution_sd": math.fsum(v) / len(panel)}
                for k, v in events.items()}
    for components in (by_domain, by_event):
        if not math.isclose(math.fsum(c["contribution_sd"] for c in components.values()),
                            pooled["mean"], rel_tol=1e-12, abs_tol=1e-14):
            raise ValueError("Decomposition does not recover the pooled contrast")
    return dict(pooled_sd=pooled, domains=by_domain, leave_out_sd=leave_out, certification=by_event)


def add_holm(contrasts, pairs, field):
    block = [contrasts[f"{a}_minus_{b}"]["pooled_sd"] for a, b in pairs]
    running = 0.0
    for i, item in enumerate(sorted(block, key=lambda x: x["p_raw"])):
        running = max(running, min(1.0, item["p_raw"] * (len(block) - i)))
        item[field] = running


def verify(root=ROOT):
    panel, scales = paired_panel(load_inputs(root))
    contrasts = {f"{a}_minus_{b}": contrast(panel, scales, a, b)
                 for a, b in TRANSFER + MAIN + [("ca_ts", "target")]}
    add_holm(contrasts, MAIN, "p_holm_main_4")
    add_holm(contrasts, TRANSFER, "p_holm_exploratory_4")
    arms = {}
    for label, method in ARMS.items():
        cells = [c[method] for c in panel.values()]
        arms[label] = dict(method=method, certified=sum(c[1] for c in cells),
                           mean_calls=stats.mean(c[2] for c in cells),
                           total_call_counts=dict(sorted(Counter(c[2] for c in cells).items())))
    return {
        "status": "PASS", "n_tasks": 86, "streams_per_arm": len(panel),
        "input_sha256": {k: dict(manifest=m, ledger=l) for k, (m, l) in INPUTS.items()},
        "execution_code_sha256": CODE_SHA,
        "anchor_sd": {DOMAINS[f]: sd for f, sd in scales.items()},
        "notes": [
            "Left minus right operating cost. Positive favors right. W/L/T counts right wins, losses, ties (1e-12).",
            "Average both seeds per task. Pool tasks equally after division by domain sample SD of task anchors.",
            "95% t intervals are pointwise. Holm corrections apply separately to the two named pooled blocks.",
            "Transfer contrasts, domain omissions and certification decompositions are exploratory.",
            "Certification entries are additive contributions over all streams, without causal interpretation.",
            "Warm vs cold also changes initialization, proposals and variance priors. Weak vs cold changes residual modeling.",
            "Pairing uses task and base seed. Adaptive searches can consume random draws differently.",
        ],
        "arms": arms, "contrasts": contrasts,
    }


def write_report(path, report):
    data = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as handle:
        handle.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write complete results as JSON")
    args = parser.parse_args()
    report = verify()
    if args.output is not None:
        write_report(args.output, report)
    print("PASS: 86 tasks, 172 paired streams, eight arms. Pooled differences in status-quo SD:")
    for label, result in report["contrasts"].items():
        pooled = result["pooled_sd"]
        lo, hi = pooled["ci95"]
        print(f"{label:27s} {pooled['mean']:+.6f} [{lo:+.6f}, {hi:+.6f}]  p={pooled['p_raw']:.6g}")


if __name__ == "__main__":
    main()
