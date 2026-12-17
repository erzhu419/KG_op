"""Single-process development pilot. Run from the package root with PYTHONPATH=src."""

import argparse
import hashlib
import json
import operator
import platform
import resource
from dataclasses import asdict
from itertools import combinations
from math import sqrt
from pathlib import Path
from statistics import correlation, fmean, median, stdev
from time import perf_counter, process_time

import numpy as np

from ..audit.archive import DEFAULT_ARCHIVE, mirror_artifact, publish_phase0_archive, sha256_file
from ..simulation.inventory_contexts import (
    INTERVENTIONS,
    LAW_VERSION,
    development_contexts,
    fast_control,
    intervention,
)
from ..simulation.perishable_inventory_des import PILOT_ROOT_SEED, paired_block

ROOT_SEED = PILOT_ROOT_SEED
DEV_NETWORK_IDS = tuple(f"dev_network_{i:02d}" for i in range(1, 33))
DEV_DESIGN_SHA256 = "69e7d24d0915319908800262c340460ea176aee9255a4ec709f5a6ee57636553"
MATERIAL_SHARE = 0.01
RULES = {
    "raise_safety_buffer": "Mean penalty ≥ 2 × (holding + spoilage) and shelf life ≥ 6",
    "priority_allocation": "Unequal store penalties and expected daily demand above DC capacity",
    "disruption_expediting": "Daily disruption onset ≥ 5% and mean penalty above the rush fee",
}


def _predict(context, name):
    """Fixed observable guards, evaluated before the first block."""
    f = context.features
    if name == "raise_safety_buffer":
        return f["penalty_ratio"] >= 2 and f["shelf_life"] >= 6
    if name == "priority_allocation":
        return f["penalty_asymmetry"] > 1 and f["dc_load"] > 1
    if name == "disruption_expediting":
        net = context.network
        return f["disruption_risk"] >= 0.05 and fmean(net.penalties) > net.expedite_cost
    raise ValueError(name)


def _patterns(contexts, name):
    patterns = {
        "guard": "".join("+" if _predict(c, name) else "-" for c in contexts),
        "keep": "-" * len(contexts),
        "change": "+" * len(contexts),
    }
    distances = {
        f"{a}/{b}": sum(x != y for x, y in zip(patterns[a], patterns[b]))
        for a, b in combinations(patterns, 2)
    }
    return {"patterns": patterns, "hamming": distances,
            "duplicates": [pair for pair, d in distances.items() if not d]}


def _estimate(context, pairs):
    keep = [b.keep.cost for b in pairs]
    change = [b.change.cost for b in pairs]
    contrasts = [b.contrast for b in pairs]
    gap = fmean(contrasts)
    se = stdev(contrasts) / sqrt(len(pairs))
    rho = correlation(keep, change) if len(set(keep)) > 1 and len(set(change)) > 1 else None
    return {
        "id": context.instance_id,
        "keep_cost": fmean(keep), "D": gap, "SE": se, "rho_CRN": rho,
        "resolved": abs(gap) > 2 * se, "material": abs(gap) >= MATERIAL_SHARE * fmean(keep),
        "nonzero_pairs": sum(x != 0 for x in contrasts),
        **{field: [fmean(getattr(getattr(b, arm), field) for b in pairs)
                   for arm in ("keep", "change")]
           for field in ("fill_rate", "spoilage_rate", "expedite_rate")},
    }


def _score(rows, family):
    resolved = [i for i, row in enumerate(rows) if row["resolved"]]
    signs = [("+" if row["D"] > 0 else "-") if row["resolved"] else "?" for row in rows]
    errors = {
        key: [rows[i] for i in resolved if pattern[i] != signs[i]]
        for key, pattern in family["patterns"].items()
    }
    gaps = {key: {r["id"]: abs(r["D"]) for r in misses if r["material"]}
            for key, misses in errors.items()}
    correlations = [r["rho_CRN"] for r in rows if r["rho_CRN"] is not None]
    return {
        **family, "signs": "".join(signs), "resolved": len(resolved),
        "resolved_fraction": len(resolved) / len(rows),
        "all_zero": sum(r["nonzero_pairs"] == 0 for r in rows),
        "correct_resolved": {k: len(resolved) - len(v) for k, v in errors.items()},
        "guard_misses": len(errors["guard"]), "r": len(gaps["guard"]),
        "material_gaps_by_rule": gaps,
        "median_rho": median(correlations) if correlations else None,
    }


def _timing(records):
    cpu, wall, events = zip(*records)
    return {
        "blocks": len(records), "events": sum(events),
        "cpu_sec": sum(cpu), "wall_sec": sum(wall),
        "mean_block_cpu_ms": 1000 * fmean(cpu), "mean_block_wall_ms": 1000 * fmean(wall),
        "median_block_wall_ms": 1000 * median(wall), "mean_block_events": fmean(events),
    }


def run_phase0_des_pilot(*, sizes=(16, 32), blocks=16):
    """Return a JSON-ready summary. Smaller prefix sizes support smoke tests.

    One seed per context, intervention and block index. Context zero is a
    separate short control. Prefix analysis reuses observations exactly once.
    """
    start_cpu, start = process_time(), perf_counter()
    catalog = development_contexts()
    blocks = operator.index(blocks)
    sizes = tuple(map(operator.index, sizes))
    if blocks < 2 or not sizes or any(m < 1 or m > len(catalog) for m in sizes):
        raise ValueError("Require at least two pairs and valid development sizes")
    control = fast_control()
    if (control.instance_id != "dev_fast_control"
            or tuple(c.instance_id for c in catalog) != DEV_NETWORK_IDS):
        raise ValueError("Only the frozen development catalog is eligible for Phase 0")
    # A borrowed development ID cannot authorize a different physical network.
    designs = [asdict(c) for c in (control, *catalog)]
    if hashlib.sha256(json.dumps(designs, sort_keys=True).encode()).hexdigest() != DEV_DESIGN_SHA256:
        raise ValueError("Changed development network, policy or fast control")
    contexts = catalog[:max(sizes)]
    design = json.dumps(designs[:len(contexts) + 1], sort_keys=True)
    rule_start = perf_counter()
    families = {str(m): {name: _patterns(contexts[:m], name) for name in INTERVENTIONS}
                for m in sizes}
    rule_wall = perf_counter() - rule_start
    observations = {name: [] for name in INTERVENTIONS}
    timings = {}
    trajectories = max_error = 0
    summary_wall = 0.0
    for index, context in enumerate((control, *contexts)):
        records = timings.setdefault(context.scale, [])
        # The control measures the cost of one real buffer pair only.
        for arm, name in enumerate(INTERVENTIONS if index else INTERVENTIONS[:1]):
            keep, change = intervention(context, name)
            pairs = []
            for draw in range(blocks):
                seed = (ROOT_SEED, index, arm, draw)
                pair = paired_block(context.network, keep, change, seed)
                records.append((pair.cpu_sec, pair.wall_sec, pair.events_processed))
                trajectories += pair.trajectories
                max_error = max(max_error, pair.keep.conservation_error, pair.change.conservation_error)
                pairs.append(pair)
            if index:
                then = perf_counter()
                observations[name].append(_estimate(context, pairs))
                summary_wall += perf_counter() - then

    then = perf_counter()
    results = {str(m): {name: _score(rows[:m], families[str(m)][name])
                        for name, rows in observations.items()} for m in sizes}
    summary_wall += perf_counter() - then
    timing = {scale: _timing(records) for scale, records in timings.items()}
    total = _timing([record for records in timings.values() for record in records])
    elapsed = perf_counter() - start
    return {
        "law": LAW_VERSION, "development_sha256": hashlib.sha256(design.encode()).hexdigest(),
        "python": platform.python_version(), "numpy": np.__version__,
        "seed": ROOT_SEED, "blocks_per_pair": blocks, "interventions": INTERVENTIONS,
        "rules": RULES, "material_share": MATERIAL_SHARE,
        "contexts": {c.instance_id: c.features for c in contexts},
        "timing": timing, "total": total, "trajectories": trajectories,
        "max_conservation_error": max_error,
        "process_cpu_sec": process_time() - start_cpu, "elapsed_sec": elapsed,
        "rule_wall_sec": rule_wall, "analysis_wall_sec": summary_wall,
        "other_wall_sec": elapsed - rule_wall - summary_wall - total["wall_sec"],
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "estimates": observations, "results": results,
    }


def _diagnostics(data):
    """Score the predeclared guard without fitting or selecting the best rule."""
    rows = []
    for m, results in data["results"].items():
        for name, score in results.items():
            matches = score["correct_resolved"]
            rho = score["median_rho"]
            corr = f"{rho:.4f}" if rho is not None else "n/a"
            rows.append(
                f"| {name} | {m} | {score['resolved']}/{m} ({score['resolved_fraction']:.1%}) "
                f"| {score['all_zero']} | {matches['keep']} | {matches['change']} "
                f"| {matches['guard']} | {score['guard_misses']} | {score['r']}/{m} | {corr} |"
            )
    return "\n".join(rows)


def _interpret(data):
    scores = data["results"][max(data["results"], key=int)]
    lines = []
    for name, score in scores.items():
        hits = score["correct_resolved"]
        margin = hits["guard"] - max(hits["keep"], hits["change"])
        if margin:
            noun = "call" if abs(margin) == 1 else "calls"
            comparison = f"made {abs(margin)} {'more' if margin > 0 else 'fewer'} correct {noun} than"
        else:
            comparison = "tied"
        lines.append(f"- The **{name}** guard {comparison} the better constant.")
    return "\n".join(lines)


def _follow_up(data):
    """Post hoc descriptions stay outside the pre-sampling rule family."""
    scores = data["results"][max(data["results"], key=int)]
    losses = scores["raise_safety_buffer"]["material_gaps_by_rule"]["change"]
    priority = [r for r in data["estimates"]["priority_allocation"] if r["resolved"]]
    longer = [r for r in priority if data["contexts"][r["id"]]["shelf_life"] >= 6]
    shorter = [r for r in priority if data["contexts"][r["id"]]["shelf_life"] < 6]
    rush = [r for r in data["estimates"]["disruption_expediting"] if r["resolved"]]
    # All networks use a 7-unit rush fee and 3 units of holding plus spoilage.
    fee_hits = sum((data["contexts"][r["id"]]["penalty_ratio"] > 7 / 3) == (r["D"] > 0)
                   for r in rush)
    negative = [r for r in data["estimates"]["disruption_expediting"]
                if r["rho_CRN"] is not None and r["rho_CRN"] < 0]
    lines = [
        f"- Always raising the buffer led to {len(losses)} material "
        f"{'miss' if len(losses) == 1 else 'misses'}. The buffer guard had "
        f"{scores['raise_safety_buffer']['r']}.",
        f"- Priority helped in {sum(r['D'] > 0 for r in longer)} of {len(longer)} resolved "
        f"longer-life cases and {sum(r['D'] > 0 for r in shorter)} of {len(shorter)} "
        "resolved cases below six days.",
        f"- Comparing the mean penalty with the rush fee alone matched {fee_hits} of "
        f"{len(rush)} resolved expediting signs. The onset threshold can exclude profitable "
        "responses to rare disruptions.",
    ]
    for row in negative:
        lines.append(f"- Expediting had negative CRN correlation on network {row['id'][-2:]} "
                     f"({row['rho_CRN']:.3f}). Pairing can increase variance.")
    if losses:
        example = max(losses, key=losses.get)
        row = next(r for r in data["estimates"]["raise_safety_buffer"] if r["id"] == example)
        lines.append(
            f"- The largest material loss from always raising the buffer was on network "
            f"{example[-2:]} ({abs(row['D']):.2f} cost units). Its mean fill rate moved from "
            f"{row['fill_rate'][0]:.1%} to {row['fill_rate'][1]:.1%} and spoilage from "
            f"{row['spoilage_rate'][0]:.1%} to {row['spoilage_rate'][1]:.1%}."
        )
    return "\n".join(lines)


def _exceptions(data):
    rows = []
    largest = max(data["results"], key=int)
    for name, score in data["results"][largest].items():
        for row in data["estimates"][name]:
            if row["id"] in score["material_gaps_by_rule"]["guard"]:
                features = data["contexts"][row["id"]]
                rows.append(
                    f"| {name} | {row['id'][-2:]} | {row['D']:+.2f} | {row['SE']:.2f} "
                    f"| {abs(row['D']) / row['keep_cost']:.1%} | {features['shelf_life']} "
                    f"| {features['penalty_ratio']:.1f} | {features['dc_load']:.2f} "
                    f"| {features['disruption_risk']:.1%} |"
                )
    if not rows:
        return "No resolved guard disagreement reached the materiality threshold."
    return """| Intervention | Dev ID | Signed D | SE | Gap / keep | Life | Penalty ratio | DC load | Onset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
""" + "\n".join(rows)


def render_report(data):
    total = data["total"]
    times = "\n".join(
        f"| {key} | {row['blocks']} | {row['mean_block_cpu_ms']:.3f} "
        f"| {row['mean_block_wall_ms']:.3f} | {row['median_block_wall_ms']:.3f} "
        f"| {row['mean_block_events']:.1f} | {row['events']:,} |"
        for key, row in sorted(data["timing"].items(), key=lambda item: item[1]["mean_block_events"])
    )
    guards = "\n".join(f"| {key} | {rule} |" for key, rule in data["rules"].items())
    symmetry = sum(f["penalty_asymmetry"] == 1 for f in data["contexts"].values())
    return f"""# Phase 0 inventory DES observability

This development screen measures which policy decisions can be distinguished. Positive D favors change.
Each estimate uses {data['blocks_per_pair']} independent paired blocks on one network. The smaller panel
is a prefix of the larger one. Each context has equal weight. No confirmation outcome was sampled.

## What the signs support

| Intervention | M | Resolved | All zero | Keep | Change | Guard | Misses | Material r/M | Median ρ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{_diagnostics(data)}

Keep, Change and Guard count correct calls among resolved signs only. All zero counts contexts with
zero contrast in every sampled block. These stay unresolved. Median ρ includes all nonconstant arm pairs.
In the full panel the {symmetry} equal-penalty networks give identical allocations under both rules.
Such ties provide no evidence for a benefit from prioritization.

{_interpret(data)}

### Patterns noticed after measurement

These full-panel comparisons are exploratory. They did not change the guards or the exception counts.

{_follow_up(data)}

## Fixed rules and local departures

| Intervention | Predict change when this condition holds |
|---|---|
{guards}

D is the mean paired difference in total 56-day network cost (keep minus change). SE is the sample
standard deviation of paired differences divided by the square root of the block count. A sign resolves
when |D| > 2 SE. A miss is a resolved sign opposite the specified guard. We count it in r when its
estimated gap Δ = |D| reaches {data['material_share']:.0%} of mean incumbent cost. This explicit economic screen uses point
estimates. Rows appear once across nested panels. The ID gives the suffix of the development network.
DC load is expected daily demand divided by outbound capacity. The penalty ratio divides mean store
penalty by unit holding plus spoilage cost.

{_exceptions(data)}

The signs are exploratory. No multiple-testing adjustment, independent decision evaluation or
certification was performed. Unresolved contexts could hide additional misses. These counts depend
on the guard and threshold. They cannot establish a true sparse exception class, attribute a cause
to one covariate, or establish economic superiority over a direct race.

## Measured work

| Network | Blocks | Mean CPU ms | Mean wall ms | Median wall ms | Events/block | Total events |
|---|---:|---:|---:|---:|---:|---:|
{times}

One process ran {total['blocks']:,} fresh CRN blocks, {data['trajectories']:,} simulated arms and the same
number of trajectories, one per arm. No batching or delays. The control uses only the buffer pair.
Block clocks include path generation and both policies. The simulator processed {total['events']:,}
events in {total['cpu_sec']:.3f} CPU seconds and {total['wall_sec']:.3f} wall seconds. Events count state
updates, arriving lots, demand and review per store, node-periods with expiry and nonempty dispatches
per route. The largest absolute conservation error was **{data['max_conservation_error']} units**.

Pilot elapsed time was {data['elapsed_sec']:.3f} s ({data['process_cpu_sec']:.3f} CPU s). Rule projection took
{1000 * data['rule_wall_sec']:.2f} ms, summaries and scoring {1000 * data['analysis_wall_sec']:.2f} ms, and
setup, dispatch and accounting {1000 * data['other_wall_sec']:.2f} ms. Peak process RSS was
{data['peak_rss_kib'] / 1024:.1f} MiB. These clocks exclude module imports and report I/O. No optimization,
surrogate fitting, scheduler or external ledger ran. The fast control changes both size and horizon.

## Operating law and checks

- The supplier starts normal, with no pipeline or backlog anywhere. The DC and stores start with
  fresh incumbent targets in both arms. Normal capacity is 135% of expected demand, rounded up.
  Disruption retains 35% rounded down and adds a period of delay. Daily recovery probability is 35%.
- Store demand is Poisson with an optional shared Poisson component. The supplier quotes a lead
  of zero or one before the disruption increment. Truck leads are one or two with probabilities
  0.75 and 0.25. A positive lead counts full intervening demand periods. Zero delivers at close.
- Each day updates supply and receives arrivals, serves demand by FEFO, ages stock and transit,
  allocates orders, expedites and replenishes, then charges cost. Outbound FEFO excludes lots
  certain to expire on the fastest trip. A longer trip can still cause expiry. The DC rations
  proportionally within equal-penalty tiers. Priority serves expensive tiers first.
- The buffer step adds half a protection-period demand standard deviation rounded up. In disruption,
  emergency delivery restores up to one day of on-hand cover, capped per store. It ignores incoming
  trucks, so a rushed unit can become surplus. All three changes are separate.
- The full networks use 14 warm-up days and 56 measured days. The fast control uses 2 and 8.
  Daily costs include 0.35 per residual on-hand unit before aging, 2.65 per expiry, store-specific
  lost-sale penalties, 0.25 per regular shipment unit and 7 per emergency unit. Terminal credit is
  zero, including transit. Service is priced through lost sales with no separate fill constraint.
- The integrity suite checks every node and age cohort, FEFO traces, transit expiry, backlog,
  terminal credit, path replay and the exact one-day Poisson Newsvendor reduction. The split test
  reads only network specifications. The simulator and catalogs were frozen in `e30c93cb`.
- At that freeze, all 4,096 Newsvendor cycles matched the pathwise loss for target 7, Poisson
  mean 6, holding 0.5, spoilage 1.5 and penalty 9. With seed 412, mean cost was 8.502930
  (SE 0.159514), 1.4574 SE from the exact 8.270458. A separate 48-block two-store test
  gave ρ = 0.990252 and contrast variance 179.33 versus 17,282.77 with independent seeds.

## Reproduction

Run from the package root with Python {data['python']} and NumPy {data['numpy']}.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python3 -m pytest -W error -v -s tests/test_phase0_des_integrity.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python3 -m shared_rule_simopt.experiments.run_phase0_des_pilot
```

The [JSON summary](phase0_des_pilot_summary.json) records the design digest, features, paired estimates,
rates in keep/change order, guard patterns, duplicates and Hamming distances. Fill is immediate service
divided by demand. Spoilage uses opening measured stock including transit plus new supply as its
denominator. The rush share uses all shipments to stores. The law is
`{data['law']}`. SeedSequence uses ({data['seed']}, network number, zero-based intervention index,
zero-based block index), with network zero reserved for the control. Timings and memory vary by run.
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[3] / "docs")
    args = parser.parse_args(argv)
    result = run_phase0_des_pilot()
    report = render_report(result)
    summary = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "phase0_des_pilot_summary.json"
    report_path = args.output_dir / "PHASE0_DES_OBSERVABILITY_REPORT.md"
    summary_path.write_text(summary + "\n", encoding="utf-8")
    report_path.write_text(report, encoding="utf-8")
    # New timings and RSS belong to the replay, never to the immutable Git snapshot.
    bundle = publish_phase0_archive(args.archive_dir)
    replay = args.archive_dir / "pilot_replays" / sha256_file(summary_path)
    for source in (summary_path, report_path):
        destination = mirror_artifact(source, replay)
        if sha256_file(destination) != sha256_file(source):
            raise OSError(f"Replay verification failed for {source.name}")
    print(f"{result['total']['blocks']} blocks in {result['elapsed_sec']:.3f} s")
    print(_diagnostics(result))
    print(f"Verified committed archive at {bundle} and replay at {replay}")


if __name__ == "__main__":
    main()
