"""Phase 0.5 paired inference with one observation per independent block."""
from __future__ import annotations

from collections import defaultdict
from math import sqrt
from typing import Iterable

import numpy as np
from scipy.stats import t

from .benchmarks import CONTAMINATION
from .phase05 import (
    EXPERIMENTS, HIGH_RECALL_THRESHOLD, PHASE05_VERSION, STRONG_ARM_B, _PROTECTED, validated_shards,
)
from .shards import encode, is_clean_producer
from .summary import _theorem3 as _fixed_expert_summary, interval
from .transfer import effective_mask, merge_effective_masks

ALLOCATION, MULTIPAIR, CONFIRMATION, SPECTRAL = EXPERIMENTS
PRIMARY = "DiagQ_4State_Skew"
CHALLENGERS = (PRIMARY, "DiagQ_3State_Cal_Skew", "Protected_4State_Skew")
LADDER = (
    ("Legacy3_Skew", "Legacy3_Raw"),
    ("FullQ_3State_Skew", "Legacy3_Skew"),
    ("DiagQ_3State_Fixed_Skew", "FullQ_3State_Skew"),
    ("DiagQ_3State_Cal_Skew", "FullQ_3State_Cal_Skew"),
    ("DiagQ_3State_Cal_Skew", "DiagQ_3State_Fixed_Skew"),
    (PRIMARY, "DiagQ_3State_Cal_Skew"),
    (PRIMARY, "DiagQ_3State_Fixed_Skew"),
)
COLD = "TargetOnlyOAK_Skew"
CONTROLS = ("GlobalCalibrated_Skew", "GlobalWarmCold_Skew", "Bayesian2SlopeGamma_Skew",
            "Signed2SlopeGammaReg", "ScreenedPerPairGammaRidge_Skew", "DiagRE_Gamma_Skew", COLD)
DELTA_OP, ADVERSE_TOL, ALPHA = .025, .025, .05
BOUNDARY_TOL = 1e-12
ENDPOINT = "fitted_full_d"
CONFIRMATION_BLOCKS = list(range(32, 64))
Blocks = list[list[dict]]


def _theorem3(rows: list[dict], method: str) -> dict:
    """Align fixed mask labels across blocks, retaining each merged expert's penalty."""
    diagnostics = [row["protected"][method] for row in rows]
    aligned = rows
    if method in _PROTECTED:
        masks, prior = _PROTECTED[method]
        indices = []
        for row in rows:
            flags = row["empty_blocks"]
            unique, _ = merge_effective_masks(masks, prior, **flags)
            indices.append([unique.index(effective_mask(mask, **flags)) for mask in masks])
        # Masks identical in every block represent one simultaneous comparison.
        columns = list(dict.fromkeys(zip(*indices)))
        aligned = []
        for d, positions in zip(diagnostics, zip(*columns)):
            bounds = [d["bounds"][j] for j in positions]
            aligned.append({"protected": {method: dict(d, bounds=bounds)}})
    result = _fixed_expert_summary(aligned, method)
    result.update(excess_over_cold=interval(d["excess_over_cold"] for d in diagnostics),
                  penalty_min=min(d["penalty_min"] for d in diagnostics),
                  max_possible_kl=max(d["max_possible_kl"] for d in diagnostics),
                  nonvacuous_fraction=float(np.mean([d["nonvacuous"] for d in diagnostics])),
                  empirical_ucb_ok=None if len(rows) == 1 else bool(result["gap"]["ucb95"] <= 0))
    return result


def _holm_adjust(p_values: list[float]) -> list[float]:
    """Step-down adjusted p-values returned in the original contrast order."""
    order = np.argsort(p_values, kind="stable")
    adjusted = np.empty(len(order))
    adjusted[order] = np.minimum(1., np.maximum.accumulate(
        np.asarray(p_values)[order] * np.arange(len(order), 0, -1)))
    return adjusted.tolist()


def _left_tail(delta: np.ndarray, threshold: float) -> float | None:
    """Test the null that expected paired loss is at least threshold."""
    if len(delta) < 2:
        return None
    se = delta.std(ddof=1) / sqrt(len(delta))
    if se == 0.0 or np.ptp(delta) == 0:
        return float(delta.mean() >= threshold - BOUNDARY_TOL)
    return float(t.cdf((delta.mean() - threshold) / se, len(delta) - 1))


def _samples(blocks: Blocks, metric: str, mean: str | None = None) -> dict[str, np.ndarray]:
    """Equal-cell mean inside each complete, validated experiment block."""
    methods = list(blocks[0][0][metric])
    values = np.asarray([[[row[metric][m] if mean is None else row[metric][m][mean]
                           for m in methods] for row in block] for block in blocks])
    return dict(zip(methods, values.mean(axis=1).T))


def _paired(samples: dict[str, np.ndarray]) -> dict:
    methods = CHALLENGERS if "Legacy3_Raw" in samples else list(samples)
    paired = {m: {ref: interval(samples[m] - values) for ref, values in samples.items() if m != ref}
              for m in methods}
    for m, ref in (*LADDER, (COLD, "TargetOnlyOAK_Raw")):
        if m in samples and ref in samples and ref not in paired.get(m, {}):
            paired.setdefault(m, {})[ref] = interval(samples[m] - samples[ref])
    return dict(mean={m: float(x.mean()) for m, x in samples.items()}, paired=paired)


def _scores(blocks: Blocks) -> dict:
    first = blocks[0][0]
    result = dict(blocks=len(blocks), cells_per_block=len(blocks[0]))
    for metric in ("mse", "mse_clipped"):
        result[metric] = _paired(_samples(blocks, metric))
        result["r" + metric] = {m: sqrt(v) for m, v in result[metric]["mean"].items()}
    if first["cell"].get("negative_control"):
        return dict(**result, negative_control=True)
    if "recovered_inv" in first:
        for key in ("recovered_known", "recovered_inv", "screen_recall"):
            result[key] = interval(np.mean([row[key] for row in block]) for block in blocks)
        if len(blocks[0]) == 1:
            result["scale_invariant_info"] = first["scale_invariant_info"]
        return result

    means = next(iter(first["regret"].values()))
    result["regret"] = {name: _paired(_samples(blocks, "regret", name)) for name in means}
    for metric in ("screen_recall", "q", "level_bias", "spatial_mse"):
        result[metric] = {
            k: np.mean([[row[metric][k] for row in block] for block in blocks], axis=(0, 1)).tolist()
            for k in first[metric]}
    if "pair_subspace_mse" in first:
        bound = np.mean([[row["rank1_lower_bound"] for row in block] for block in blocks], axis=1)
        samples = _samples(blocks, "pair_subspace_mse")
        result["rank1_lower_bound"] = float(bound.mean())
        result["pair_subspace_mse"] = _paired(samples)
        result["minus_rank1_bound"] = {m: interval(x - bound) for m, x in samples.items()}
    if len(blocks[0]) == 1:
        rows = [block[0] for block in blocks]
        result["theorem3"] = {m: _theorem3(rows, m) for m in first["protected"]}
    return result


def _allocation_reversal(blocks: Blocks) -> list[dict]:
    """Compare r_s=8 to r_s=16 on shared supports, task signs and target draws."""
    grouped = defaultdict(lambda: defaultdict(list))
    for block in blocks:
        for row in block:
            c = row["cell"]
            grouped[c["B"], c["b"], c["scale_regime"]][c["r_s"]].append(row)
    result = []
    for (B, b, regime), design in sorted(grouped.items()):
        if 8 not in design or 16 not in design:
            continue
        pairs = list(zip(design[8], design[16]))
        changes = {key: interval(x[key] - y[key] for x, y in pairs)
                   for key in ("recovered_known", "recovered_inv", "screen_recall")}
        changes["mse"] = {m: interval(x["mse"][m] - y["mse"][m] for x, y in pairs)
                          for m in pairs[0][0]["mse"]}
        result.append(dict(B=B, b=b, scale_regime=regime, **changes))
    return result


def _adverse_group(cell: dict) -> str | None:
    if cell.get("regime") == "support_shift_matched_var":
        return cell["regime"]
    if cell.get("rho", 0) > 0:
        return cell["kind"]
    return None


def _cold_checks(blocks: Blocks) -> dict:
    """Pointwise upper bounds, separate from the Holm superiority family."""
    x = _samples(blocks, "regret", ENDPOINT)
    checks = {}
    for method in CHALLENGERS:
        test = interval(x[method] - x[COLD])
        upper = test["ucb95"]
        checks[method] = dict(**test, passed=None if upper is None else bool(upper <= ADVERSE_TOL + BOUNDARY_TOL))
    return checks


def _materiality(blocks: Blocks, ids: list[int], smoke: bool, *, clean_producer: bool = True) -> dict:
    """Only the full, fresh ladder from a clean producer may decide the operational claim."""
    eligible = clean_producer and not smoke and ids == CONFIRMATION_BLOCKS and len(blocks) == len(ids)
    gate = dict(endpoint=ENDPOINT, primary=PRIMARY, experiment=CONFIRMATION, blocks=ids,
                clean_producer=clean_producer, eligible=eligible,
                delta_op=DELTA_OP, adverse_tol=ADVERSE_TOL, alpha=ALPHA,
                adjustment="Holm-Bonferroni", contrasts=[], adverse={}, full_contamination={},
                candidates={}, passed=None)
    if not blocks:
        return gate
    x = _samples(blocks, "regret", ENDPOINT)
    for method in CHALLENGERS:
        for ref in CONTROLS:
            delta = x[method] - x[ref]
            p_raw = _left_tail(delta, -DELTA_OP)
            gate["contrasts"].append(dict(method=method, reference=ref, **interval(delta),
                                          p=p_raw, p_raw=p_raw, p_holm=None, passed=None))
    if len(blocks) > 1:
        adjusted = _holm_adjust([item["p_raw"] for item in gate["contrasts"]])
        for item, p in zip(gate["contrasts"], adjusted):
            item.update(p_holm=p, passed=bool(p <= ALPHA and item["ucb95"] < -DELTA_OP - BOUNDARY_TOL))

    for label in ("support_shift_matched_var", *CONTAMINATION):
        adverse = [[row for row in block if _adverse_group(row["cell"]) == label]
                   for block in blocks]
        if adverse[0]:
            gate["adverse"][label] = _cold_checks(adverse)
        if label in CONTAMINATION:
            full = [[row for row in block if row["cell"]["rho"] == 1.] for block in adverse]
            if full[0]:
                gate["full_contamination"][label] = _cold_checks(full)
    checks = [*gate["adverse"].values(), *gate["full_contamination"].values()]
    for method in CHALLENGERS:
        superiority = all(c["passed"] for c in gate["contrasts"] if c["method"] == method)
        safety = len(checks) == 1 + 2 * len(CONTAMINATION) and all(g[method]["passed"] for g in checks)
        gate["candidates"][method] = bool(superiority and safety) if eligible else None
    if eligible:
        gate["passed"] = gate["candidates"][PRIMARY]
    return gate


def _strong_arm(blocks: Blocks) -> dict:
    """The frozen B=128, 16×8, b=.40 arm is diagnostic. All cells remain in the analysis."""
    values = []
    for block in blocks:
        recall = [row["screen_recall"]["pair"] for row in block
                  if STRONG_ARM_B.items() <= row["cell"].items()]
        if len(recall) != 2 or recall[0] != recall[1]:
            raise ValueError("expected one shared strong-arm archive across both target budgets")
        values.append(recall[0])
    result = interval(values)
    return dict(design=STRONG_ARM_B.copy(), pair_recall=result, threshold=HIGH_RECALL_THRESHOLD,
                high_recall=result["mean"] >= HIGH_RECALL_THRESHOLD)


def summarize(shards: Iterable[dict]) -> dict:
    """Require one exact producer via validated_shards, including for in-memory input."""
    data = defaultdict(dict)
    for shard in validated_shards(shards):
        exp, block = shard["experiment"], shard["block"]
        producer = shard["provenance"]
        smoke = shard["smoke"]
        data[exp][block] = sorted(shard["rows"], key=lambda row: encode(row["cell"]))
    if not data:
        raise ValueError("empty input")

    cells, experiments = [], {}
    for exp, shards_by_id in sorted(data.items()):
        ids = sorted(shards_by_id)
        blocks = [shards_by_id[i] for i in ids]
        summary = dict(block_ids=ids, **_scores(blocks))
        if exp == ALLOCATION:
            summary["r8_minus_r16"] = _allocation_reversal(blocks)
        if exp == MULTIPAIR:
            summary["strong_arm"] = _strong_arm(blocks)
        if exp == CONFIRMATION:
            summary["parts"] = {}
            for part in sorted({r["cell"]["part"] for r in blocks[0]}):
                subset = [[r for r in block if r["cell"]["part"] == part] for block in blocks]
                summary["parts"][part] = _scores(subset)
        experiments[exp] = summary
        for rows in zip(*blocks):
            cells.append(dict(experiment=exp, cell=rows[0]["cell"],
                              **_scores([[row] for row in rows])))
    ids = sorted(data.get(CONFIRMATION, {}))
    all_ids = {block_id for exp_map in data.values() for block_id in exp_map}
    clean = is_clean_producer(producer)
    if not smoke and any(32 <= b <= 63 for b in all_ids) and not clean:
        raise ValueError("confirmation blocks 32–63 require a clean, committed producer")
    gate = _materiality([data[CONFIRMATION][i] for i in ids], ids, smoke, clean_producer=clean)
    return dict(version=PHASE05_VERSION, smoke=smoke, shards=sum(map(len, data.values())),
                source_digest=producer["source_digest"], provenance=[producer],
                experiments=experiments, cells=cells, materiality=gate)


def _number(value: float | None) -> str:
    return "—" if value is None else f"{value:.5g}"


def _ci(item: dict) -> str:
    ci = item["ci95"]
    return f"[{_number(ci[0])}, {_number(ci[1])}]" if ci else "—"


def _gate_table(gate: dict) -> list[str]:
    label = {None: "NO DECISION", True: "PASS", False: "FAIL"}[gate["passed"]]
    lines = [f"## P0-09 materiality gate · {label}", "",
             "The primary endpoint is fitted_full_d Gaussian 95% VaR regret. "
             f"Only {PRIMARY} determines the decision. The other two challengers are diagnostic.",
             f"Each superiority test requires a one-sided 95% upper bound below −{DELTA_OP} "
             "with a 1e−12 guard and Holm p ≤ 0.05. The family covers 21 primary contrasts "
             "(three challengers × seven controls) on the 24-cell confirmation mean.",
             f"Separate pointwise adverse upper bounds against {COLD} must be ≤ +{ADVERSE_TOL}. "
             "Each challenger has five grouped checks (support shift and four positive-rate averages) "
             "and four individual vetoes at ρ = 1.", ""]
    if not gate["eligible"]:
        lines.append("Only the full confirmation set of independent blocks 32–63 can decide the gate.")
    else:
        for method, passed in gate["candidates"].items():
            lines.append(f"- {method} {'passed' if passed else 'failed'} the joint requirements.")
    if not gate["contrasts"]:
        return lines
    lines.extend(["", "| Method | Control | Δ regret | 95% CI | UCB95 | Holm p |",
                  "|---|---|---:|---:|---:|---:|"])
    for x in gate["contrasts"]:
        lines.append(f"| {x['method']} | {x['reference']} | {_number(x['mean'])} | {_ci(x)} "
                     f"| {_number(x['ucb95'])} | {_number(x['p_holm'])} |")
    lines.extend(["", "| Adverse regime | Method | Δ vs cold | 95% CI | UCB95 |",
                  "|---|---|---:|---:|---:|"])
    for key, suffix in (("adverse", " (group)"), ("full_contamination", " (ρ = 1 veto)")):
        for group, tests in gate[key].items():
            for method, x in tests.items():
                lines.append(f"| {group}{suffix} | {method} | {_number(x['mean'])} | {_ci(x)} "
                             f"| {_number(x['ucb95'])} |")
    return lines


def _cell_label(c: dict) -> str:
    if "B" in c:
        return f"{c.get('scale_regime', 'multi-pair')} B={c['B']} r_s={c['r_s']} b={c['b']}"
    if "regime" in c:
        return c["regime"]
    return f"{c['kind']} ρ={c['rho']}"


def _allocation_table(cells: list[dict]) -> list[str]:
    lines = ["The weak-signal coefficients describe the single-pair model. "
             "Recovery and top-eight screen recall are measured separately.", "",
             "| Design | F known | F invariant | MAP known | MAP invariant | Recall | "
             "Skew RMSE known | Skew RMSE invariant |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in cells:
        info, rmse = row["scale_invariant_info"], row["rmse"]
        lines.append(f"| {_cell_label(row['cell'])} | {info['F_known']:.5g} | {info['F_inv']:.5g} "
                     f"| {row['recovered_known']['mean']:.3f} | {row['recovered_inv']['mean']:.3f} "
                     f"| {row['screen_recall']['mean']:.3f} | {rmse['DecodedGamma_Skew']:.4f} "
                     f"| {rmse['DecodedGamma_Inv_Skew']:.4f} |")
    return lines


def _operational_table(x: dict, cells: list[dict]) -> list[str]:
    lines = []
    multi = "rank1_lower_bound" in x
    if multi:
        arm = x["strong_arm"]
        lines.extend([f"Prespecified strong arm (B=128, 16×8, b=0.40) mean pair recall "
                      f"{arm['pair_recall']['mean']:.4f} "
                      f"{'meets' if arm['high_recall'] else 'falls below'} the {arm['threshold']:.2f} "
                      "threshold. All low-recall cells remain included.", "",
                      f"The mean rank-one lower bound is {x['rank1_lower_bound']:.4f} in expectation "
                      "over independent target signs. Pair MSE scores the three active Walsh "
                      "coefficients before fresh-site clipping.", ""])
    lines.extend(["| Method | RMSE | Clipped RMSE | Level bias | Spatial MSE | Fitted regret | "
                  "Oracle regret |" + (" Pair MSE |" if multi else ""),
                  "|---|---:|---:|---:|---:|---:|---:|" + ("---:|" if multi else "")])
    for method, rmse in x["rmse"].items():
        pair = f" {x['pair_subspace_mse']['mean'][method]:.4f} |" if multi else ""
        lines.append(f"| {method} | {rmse:.4f} | {x['rmse_clipped'][method]:.4f} "
                     f"| {x['level_bias'][method]:.4f} | {x['spatial_mse'][method]:.4f} "
                     f"| {x['regret'][ENDPOINT]['mean'][method]:.4f} "
                     f"| {x['regret']['oracle']['mean'][method]:.4f} |{pair}")
    lines.extend(["", "### Paired ablation ladder", "",
                  "| Method | Subtract | Δ MSE | 95% CI | Δ fitted regret | 95% CI |",
                  "|---|---|---:|---:|---:|---:|"])
    for method, ref in LADDER:
        mse = x["mse"]["paired"][method][ref]
        regret = x["regret"][ENDPOINT]["paired"][method][ref]
        lines.append(f"| {method} | {ref} | {_number(mse['mean'])} | {_ci(mse)} "
                     f"| {_number(regret['mean'])} | {_ci(regret)} |")
    lines.extend(["", "### Fitted regret by cell", "",
                  "| Design | N × r | Main recall | Pair recall | Four states | Three calibrated | "
                  "Protected | Global calibrated | Cold |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for row in cells:
        c, rec = row["cell"], row["screen_recall"]
        values = row["regret"][ENDPOINT]["mean"]
        costs = " | ".join(f"{values[m]:.4f}" for m in (*CHALLENGERS, CONTROLS[0], COLD))
        lines.append(f"| {_cell_label(c)} | {c['N']} × {c['r']} | {rec['main']:.3f} "
                     f"| {rec['pair']:.3f} | {costs} |")
    lines.extend(["", "### Theorem 3 · cumulative sequential KL", "",
                  "The bound concerns expected prefix loss. The nonvacuous fraction compares "
                  "each minimum expert bound with the largest possible bounded KL.", ""])
    for method in cells[0]["theorem3"]:
        checks = [c["theorem3"][method] for c in cells]
        upper = [v["gap"]["ucb95"] for v in checks if v["gap"]["ucb95"] is not None]
        lines.append(f"- {method} has mean excess over cold "
                     f"{np.mean([v['excess_over_cold']['mean'] for v in checks]):.5g}, "
                     f"minimum penalty {min(v['penalty_min'] for v in checks):.5g}, "
                     f"nonvacuous fraction {np.mean([v['nonvacuous_fraction'] for v in checks]):.1%}, "
                     f"maximum MGF {max(v['max_mgf'] for v in checks):.13g}, "
                     f"maximum curvature {max(v['max_curvature'] for v in checks):.5g} and "
                     f"largest gap UCB95 {_number(max(upper, default=None))}.")
    return lines


def _spectral_table(cells: list[dict]) -> list[str]:
    lines = ["Spectral misspecification is a negative control excluded from the materiality gate. "
             "The random rotation uses the same decay weights as DCT. Each linear fit uses eight modes.",
             "", "| Frequency | Method | RMSE | Clipped RMSE | Δ MSE vs zero | 95% CI |",
             "|---|---|---:|---:|---:|---:|"]
    for row in cells:
        for method, rmse in row["rmse"].items():
            zero = row["mse"]["paired"][method].get("FixedZeroBaseline")
            contrast = f"{_number(zero['mean'])} | {_ci(zero)}" if zero else "— | —"
            lines.append(f"| {row['cell']['frequency']} | {method} | {rmse:.4f} "
                         f"| {row['rmse_clipped'][method]:.4f} | {contrast} |")
    return lines


def report(summary: dict) -> str:
    kind = "smoke" if summary["smoke"] else "full grid"
    lines = [f"# Phase 0.5 · {kind}", "",
             f"{summary['shards']} shards and {len(summary['cells'])} design cells. "
             f"Source SHA-256 `{summary['source_digest']}`.", "",
             "Each block contributes one equal-cell mean. Paired differences subtract the control. "
             "Student intervals for paired losses are pointwise. Dashes mark unavailable estimates. "
             "RMSE takes the square root of pooled MSE.", ""]
    if summary["smoke"]:
        unique_blocks = {b for s in summary["experiments"].values() for b in s["block_ids"]}
        count_text = ("1 development block" if len(unique_blocks) == 1
                      else f"{len(unique_blocks)} development blocks")
        lines.extend([f"Smoke estimates use a subset of design cells from {count_text}. "
                      "They verify execution only.", ""])
    lines.extend(_gate_table(summary["materiality"]))
    for exp, scores in summary["experiments"].items():
        cells = [c for c in summary["cells"] if c["experiment"] == exp]
        unit = "block" if scores["blocks"] == 1 else "blocks"
        lines.extend(["", f"## {exp} · {scores['blocks']} {unit}", ""])
        if exp == SPECTRAL:
            lines.extend(_spectral_table(cells))
        elif exp == ALLOCATION:
            lines.extend(_allocation_table(cells))
        else:
            lines.extend(_operational_table(scores, cells))
    lines.extend(["", "## Phase 0 record correction", "",
                  "The development replay against Signed2SlopeGammaReg gave GammaEB 8/16 fitted "
                  "wins (Δ −0.02796, 95% CI [−0.07249, +0.01658]) and 14/16 oracle wins "
                  "(Δ −0.09024, 95% CI [−0.13133, −0.04914]). The oracle losses were coherent "
                  "reversal at 100% (0.54549 vs 0.35858) and wrong support at 25% (0.41814 vs 0.40926).",
                  "The recorded harm fraction was a supplied noninferiority margin. "
                  "The corrected-log transformation preserves information. "
                  "The known-scale weak-signal optimum is specific to that model.", ""])
    extras = ["paired cell estimates"]
    if any(exp in (MULTIPAIR, CONFIRMATION) for exp in summary["experiments"]):
        extras.extend(["state probabilities", "diagnostic mean models"])
    extras.append("producer metadata")
    lines.append(f"The JSON includes {', '.join(extras[:-1])} and {extras[-1]}.")
    return "\n".join(lines)
