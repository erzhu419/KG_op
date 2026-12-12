"""Precommitted barrier and scoring checks on small, stored JSON records."""
from collections import Counter
from fractions import Fraction
from math import comb, fsum, isfinite
from statistics import mean, median, stdev

if __package__:
    from . import block_cal, block_data
    from .prospective_cal import _digest, _check
else:
    import block_cal, block_data
    from prospective_cal import _digest, _check

ARMS = ("whole", "partial", "grid")
BLOCKS = 8
LIMITS = {"ref": (480, 170), "cal": (8, 4940), "target": (384, 265)}
PRIOR, TOTAL = 55.49325053838339, 117.41
RESERVED = sum(n*s for n, s in LIMITS.values())


def reserve(stage, start, end, workers):
    n, seconds = LIMITS[stage]
    _check(all(type(x) is int for x in (start, end, workers)) and
           0 <= start < end <= n and 1 <= workers <= end-start and
           (end-start) % workers == 0, "Range or unpaid partial wave")
    _check(RESERVED == 222880 and PRIOR+RESERVED/3600 <= TOTAL, "Budget")
    return (end-start)//workers * seconds


def roster(stage, j):
    _check(stage in LIMITS and type(j) is int and 0 <= j < LIMITS[stage][0], "Off roster")
    return divmod(j, LIMITS[stage][0]//BLOCKS)


def seal(refs, calibrations=None):
    _check(len(refs) == 480, "Require all reference draws")
    if calibrations is not None:
        _check(len(calibrations) == BLOCKS, "Require all calibration streams")
    blocks = []
    for b in range(BLOCKS):
        rows = refs[60*b:60*(b+1)]
        for i, row in enumerate(rows):
            block_data.validate_ref(b, i, row)
        pin = _digest(rows)
        if calibrations is None:
            blocks.append(dict(block=b, reference_sha256=pin))
        else:
            cal = calibrations[b]
            obj = block_cal.finalize(b, rows, cal)
            _check(obj["block"] == b and obj["reference_sha256"] == pin
                   and obj["calibration_sha256"] == _digest(cal), "Seal identity")
            blocks.append(obj)
    return dict(stage="ref" if calibrations is None else "cal", blocks=blocks)


def paired_difference(records, arm, other_fee, partial_fee):
    """Use the exact stored binary times before taking signs, including the mean sign."""
    service = sum(Fraction(row["arms"][arm]["score_s"]) -
                  Fraction(row["arms"]["partial"]["score_s"]) for row in records)
    return (service + Fraction(other_fee) - Fraction(partial_fee))/48


def contrast(d):
    _check(len(d) == BLOCKS and all(isfinite(x) for x in d), "Incomplete comparison")
    m, wins, ties = mean(map(Fraction, d)), sum(x > 0 for x in d), sum(x == 0 for x in d)
    hw = 2.3646242515927844*stdev(d)/(BLOCKS**.5)
    return dict(values_s=list(map(float, d)), mean_s=float(m), median_s=float(median(d)),
                nominal_t95_s=[float(m)-hw, float(m)+hw],
                wins=wins, ties=ties, losses=BLOCKS-wins-ties,
                upper_tail=sum(comb(BLOCKS, k) for k in range(wins, BLOCKS+1))/2**BLOCKS,
                passes=m > 0 and wins >= 7)


def summarize(refs, calibrations, targets, sealed):
    _check(seal(refs, calibrations) == sealed and len(targets) == 384, "Broken inputs")
    differences = {"whole": [], "grid": []}
    blocks = []
    for b, cut in enumerate(sealed["blocks"]):
        reference = refs[60*b:60*(b+1)]
        records = targets[48*b:48*(b+1)]
        for i, row in enumerate(records):
            block_data.validate_target(b, i, row, cut)
        shared = fsum(r["shared_sec"] for r in reference)
        result = dict(block=b, shared_s=shared, shared_per_target_s=shared/48,
                      exceeds_outside_ceiling=shared/48 > 30,
                      ref_valid=sum(r["ref_valid"] for r in reference),
                      ref_1pct=sum(r["verified_1pct"] for r in reference),
                      target_1pct=sum(r["verified_1pct"] for r in records),
                      reference_checks=dict(Counter(r["primal"]["reason"] for r in reference)),
                      audit_checks=dict(Counter(r["primal"]["reason"] for r in records)),
                      arms={}, contrasts={})
        for key in ARMS:
            rows = [r["arms"][key] for r in records]
            cal = calibrations[b]["arms"][key]
            fee, trace = cal["wall_sec"], cal["trace"]
            service = mean(r["score_s"] for r in rows)
            result["arms"][key] = dict(
                idx=cal["idx"], calls=len(trace), touched=sum(x > 0 for x in cal["depth"]),
                acq_s=fee, probe_s=fsum(t["wall_sec"] for t in trace),
                probe_status=dict(Counter(t["probe_status"] for t in trace)),
                primal_checks=dict(Counter(t["audit"]["reason"] for t in trace)),
                service_s=service, loss_s=service+(shared+fee)/48,
                mean_wall_s=mean(r["wall_sec"] for r in rows),
                observed_fixed_total=sum(r["n_fixed_binaries"] or 0 for r in rows),
                masks=sum(r["mask"] is not None for r in rows),
                retained=sum(r["witness_retained"] is True for r in rows),
                checked=sum(r["witness_retained"] is not None for r in rows),
                quality=dict(Counter(r["primary_quality_label"] for r in rows)))
        for key in ("whole", "grid"):
            c, p = [result["arms"][k] for k in (key, "partial")]
            acquisition = (c["acq_s"]-p["acq_s"])/48
            service = c["service_s"]-p["service_s"]
            value = paired_difference(records, key, c["acq_s"], p["acq_s"])
            differences[key].append(value)
            result["contrasts"][key] = dict(
                acquisition_s=acquisition, service_s=service, saving_s=float(value),
                common_masks=sum(row["arms"][key]["mask"] is not None and
                    row["arms"][key]["mask"] == row["arms"]["partial"]["mask"] for row in records))
        blocks.append(result)
    summary = {k: contrast(series) for k, series in differences.items()}
    return dict(blocks=blocks, contrasts=summary,
                joint_repeatable_saving=all(s["passes"] for s in summary.values()))
