"""Replay the two exploratory diagnostics from compact records, without a solver.

Positive differences are seconds saved by the first named arm. Rank sensitivity
uses whole calibration records in descending order of their initial indices.
Recorded probe times are a retrospective sum, not a wall-clock benchmark.
"""
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).resolve().parent / "data"
PACKET_SHA = "386754c05f32991efb16f88c8da6a6e133dbcbd3df143195462fa6c2e0052f53"
RELEASE = "83ed66fcd00adc6c9399481f0a5f11095a4677f1da4f2ad61ca0c3fc46f2f784"
TOPOLOGY = "6f60b25e602384d5af8f16b330e09e1eeff88550a309b873c874a266d054237b"
GRID = (.4, .7, 1., 1.3, 1.6, 1.9, 2.2, 2.5, 2.9, 3.3, 3.8, 4.4, 5., 5.8, 6.8, None)
WIT, OPT = "Witness-Coord-EB", "OptSet-Coord-EB"
LIMITS = {"grid": (192, 65), "cal": (60, 240), "target": (24, 300)}
ORDERS = tuple(permutations(("cold", "opt", "wit")))
LABELS = ("GOOD", "BAD", "AMBIGUOUS", "UNCERTIFIED")
TIMEOUT = "Time limit reached (R5-1 restored)"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def pinned(name, digest):
    raw = (DATA / name).read_bytes()
    check(sha256(raw).hexdigest() == digest, f"Digest mismatch for {name}")
    return raw


def digest(obj, compact=False):
    sep = (",", ":") if compact else None
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False, separators=sep).encode()).hexdigest()


def paired(a, b):
    changes = [y - x for x, y in zip(a, b, strict=True)]
    return dict(n=len(a), mean_s=mean(changes), median_s=median(changes),
                wins=sum(x > 0 for x in changes), ties=changes.count(0),
                losses=sum(x < 0 for x in changes))


def summarize(rows):
    quality = Counter(r["primary_quality_label"] for r in rows)
    fixed = [r["n_fixed_binaries"] for r in rows if r["n_fixed_binaries"] is not None]
    return dict(score_s=mean(r["y_primary"] for r in rows), wall_s=mean(r["wall_sec"] for r in rows),
                quality={k: quality[k] for k in LABELS}, masks=len(fixed),
                mean_fixed=mean(fixed) if fixed else None)


def receipt(arm, lo, hi, valid, frozen=False):
    first, n = arm["primary_receipt"], arm["n_fixed_binaries"]
    wall, overhead = arm["wall_sec"], arm["overhead_sec"]
    check(wall > 0 and (overhead is None or overhead >= 0), "Invalid clock")
    label, score = "UNCERTIFIED", 30.
    if first is not None:
        t, u, l = (first[k] for k in ("decision_time_sec", "incumbent_u", "bound_l"))
        kind, scope = first["cert_type"], first["bound_scope"]
        slack = 1e-9 if frozen else 0.
        check(0 <= t <= min(wall, 30.) + slack and 0 < l <= u and first["pred_gap"] is None,
              "Invalid proof time or bounds")
        if n:
            ok = (kind, scope) == ("restricted_conformal", "restricted_domain")
            gap = (u-l)/u <= 1/102 + slack if frozen else u-l <= u/102
        else:
            ok = (kind, scope) == ("deterministic_global", "full_domain")
            gap = (u-l)/l <= .02 + slack if frozen else u-l <= .02*l
        check(ok and gap, "Invalid proof scope or gap")
        label = "AMBIGUOUS"
        if valid:
            good = u/lo-1 <= .02 + slack if frozen else u <= 1.02*lo
            bad = u/hi-1 > .02 + slack if frozen else u > 1.02*hi
            if good:
                label, score = "GOOD", t
            elif bad:
                label = "BAD"
    check((label, score) == (arm["primary_quality_label"], arm["y_primary"]), "Wrong quality or score")


def service_sensitivity(blocks):
    """Keep each original first receipt. Never resume a rejected run."""
    check(len(blocks) == 96 and [b["target"] for b in blocks] == list(range(360, 408))*2,
          "Unpaired ID blocks")
    kinds = ("deterministic_global", "restricted_conformal", "conformal_early_stop",
             "uncalibrated_lp_claim", "missing")
    stats = {}
    for arm in sorted(blocks[0]["arms"]):
        runs = [b["arms"][arm] for b in blocks]
        cross = {k: Counter() for k in kinds}
        global_cost = []
        for _, _, first, label, score, _, _ in runs:
            kind = first[4] if first else "missing"
            check(label in LABELS and (first is None) == (label == "UNCERTIFIED") and
                  score == (first[0] if label == "GOOD" else 30), "First claim inconsistent")
            cross[kind][label] += 1
            global_cost.append(score if kind == "deterministic_global" else 30.)
        counts = Counter(x[3] for x in runs)
        non_global = 96-counts["UNCERTIFIED"]-sum(cross["deterministic_global"].values())
        stats[arm] = dict(score_s=mean(x[4] for x in runs), wall_s=mean(x[0] for x in runs),
                          non_global_issued=non_global,
                          global_only_s=mean(global_cost), quality_by_kind={k: dict(v) for k,v in cross.items()},
                          counts={k: counts[k] for k in LABELS})
    protected = OPT + "+B0"
    times = [b["arms"][protected][2][0] for b in blocks if b["arms"][protected][2] and
             b["arms"][protected][2][4] == "deterministic_global"]
    if blocks[0]["network"] == "mmcn_p1":
        check(len(times) == 6 and min(times) > 5, "Saved global proof timing changed")
    stats[protected]["global_first_after_5s"] = sum(t > 5 for t in times)
    comparisons = {}
    for arm, control in stats.items():
        if arm == OPT:
            continue
        eb = stats[OPT]
        diffs = [b["arms"][arm][4]-b["arms"][OPT][4] for b in blocks]
        common = [d for d,b in zip(diffs, blocks)
                  if b["arms"][arm][3] == b["arms"][OPT][3] == "GOOD"]
        slopes = {k: (control["counts"][k]-eb["counts"][k])/96 for k in LABELS[1:]}
        audit_slope = (control["non_global_issued"]-eb["non_global_issued"])/96
        # Difference as a function of the three prices, each centred at 30.
        gains = mean(diffs)
        # Point-mean sensitivity only. The statistical tests always use the original service endpoint.
        v25 = price_check = None
        if (blocks[0]["network"] == "mmcn_p1" and arm in ("Nearest-Context", "CS-WarmLocPred")):
            check((control["non_global_issued"], eb["non_global_issued"]) == (0, 95), "Audit counts")
            v25 = (.75*control["score_s"]-eb["score_s"])*96/95
            check(round(v25, 3) == (6.663 if arm == "Nearest-Context" else 6.572), "25 percent sensitivity")
            # A common per-job charge cancels in the difference but not in the ratio.
            slope = -.25*96/95
            gain30 = 100*gains/(control["score_s"]+30)
            check(round(gain30, 2) == (23.15 if arm == "Nearest-Context" else 22.97)
                  and v25+30*slope < 0, "No nonnegative audit price at K=30")
            for k in (0, 10, 30):
                check(abs(eb["score_s"]+k+(v25+k*slope)*95/96-.75*(control["score_s"]+k))
                      < 1e-10, "Percent margin identity")
            price_check = dict(common_charge_slope=slope, gain_percent_at_K30_v0=gain30)
        comparisons[arm] = dict(extra_audit_for_25pct_at_K0_s=v25, shared_charge=price_check, score_s=gains, execution_s=control["wall_s"]-eb["wall_s"],
                                common_n=len(common), common_s=mean(common) if common else None,
                                common_contribution_s=sum(common)/96,
                                other_contribution_s=gains-sum(common)/96, slopes=slopes,
                                audit_slope=audit_slope,
                                break_even_audit=-gains/audit_slope if audit_slope else None,
                                break_even_bad=30-gains/slopes["BAD"] if slopes["BAD"] else None,
                                break_even_common=30-gains/sum(slopes.values()) if sum(slopes.values()) else None)
    return dict(arms=stats, eb_vs=comparisons)


def timing_excess():
    records = json.loads(pinned("probe_timing.json",
        "1cd26292e5c180c542e33226d4a63dbcafd5433decaba859dfb2d7f11d5d47f6"))
    result = {}
    for col, rule in enumerate(("eb", "equiv", "lp"), 2):
        durations = [p[1] for r in records for p in r[col][2]]
        late = sorted(t-10 for t in durations if t > 10)
        result[rule] = dict(probes=len(durations), late=len(late), excess_s=sum(late),
                            median_s=median(late), p95_s=late[math.ceil(.95*len(late))-1], max_s=max(late))
    check(sum(x["late"] for x in result.values()) == 407, "Unexpected late returns")
    return result


def rank_sensitivity(rows, grid):
    """Return bounds only when the relevant ID mask counts were not recorded."""
    results = {}
    for offset in range(0, 360, 60):
        part = rows[offset:offset+60]
        family, a = part[0][:2]
        check([r[:3] for r in part] == [[family,a,i] for i in range(60)], "Rank cohort")
        u, z = ([r[j] for r in part] for j in (4, 5))
        witness, opt = sorted(u), sorted(z)
        restored = Counter(sorted(z[:i]+[u[i]]+z[i+1:])[57] for i in range(60))
        item = dict(initial=witness[56:], refined=opt[56:], restored_58=dict(sorted(restored.items())))
        if a < 2:
            arc_count = 110 if family == "mmcn_p1" else 60
            archive = grid[family]["archives"][a]
            gamma_w, gamma_o, gamma_g = archive["gamma"]
            check((GRID[witness[57]], GRID[opt[57]]) == (gamma_g, gamma_o), "ID cutoffs")
            observed = [(gamma_w, archive["continuous_fixed"]), (gamma_o, archive["opt_fixed"]),
                        (gamma_g, archive["grid"]["mean_fixed"]), (math.inf, 0.)]
            intervals = []
            for idx in opt[56:]:
                q = math.inf if GRID[idx] is None else GRID[idx]
                lower = max(v for t,v in observed if t >= q)
                upper = min([arc_count]+[v for t,v in observed if t <= q])
                check(0 <= lower <= upper <= arc_count, "Inconsistent nested fixing counts")
                intervals.append([lower, upper])
            item["mean_fixed_bounds"] = intervals
        results[f"{family}_{a}"] = item
    return results


def gridded(rows, manifest):
    history = json.loads(pinned("first_receipts.json",
        "b4511358c8510dce282bd8b683097d9c874d97f30da01485bab80bdf4355ec3f"))
    report = {}
    for j, (family, seed, edges) in enumerate((("mmcn_p1", 42100000, 110), ("mcnf_b", 41100000, 60))):
        by_arch, scores = [], []
        base = "study2_confirm_v2p1_" + family
        for a in (0, 1):
            diag = json.loads((DATA/"stage2_diag"/f"{family}_archive_{a}_diag.json").read_bytes())
            gw, go = diag["gamma_witness_eb"], diag["gamma_optset_eb"]
            gg = next(g for g in GRID[:-1] if g-1e-9 > gw)
            offset = 96*j+48*a
            part = rows[offset:offset+48]
            vals = {"opt": [], "grid": [], "continuous": []}
            reused = Counter()
            by_source = {}
            old = []
            for t, r in enumerate(part):
                idx = 72*a+t
                b = history["blocks"][144*j+idx]
                old.append(b)
                expected = (family, a, idx, 360+t, seed+t)
                check((r["family"], r["archive_id"], r["block_index"], r["item_index"], r["seed"]) ==
                      (b["network"], b["archive"], b["block"], b["target"], b["seed"]) == expected
                      and r["i"] == offset+t and b["split"] == "test_id", "Grid identity")
                check(r["reference_sha256"] == manifest[f"{base}/stage1/item_{360+t:04}.pkl"] and
                      r["archive_sha256"] == manifest[f"{base}/stage2/archive_{a}_bundle.pkl"] and
                      r["source_block_sha256"] == b["sha256"] == manifest[f"{base}/stage3/block_{idx:04}.json"]
                      and (r["l_ref"], r["u_ref"]) == (b["l_ref"], b["u_ref"]), "Grid provenance")
                check((r["gamma_witness"], r["gamma_optset"], r["gamma_grid"]) == (gw, go, gg)
                      and go <= gg, "Grid thresholds")
                n, src, mask = r["n_fixed_binaries"], r["source_reused"], r["mask_sha256"]
                w, o = b["arms"][WIT], b["arms"][OPT]
                check(type(n) is int and 0 <= n <= min(w[5], o[5], edges)
                      and type(r["witness_retained"]) is bool, "Non-nested fixing count")
                if mask is None:
                    check(n == 0 and src is None and r["primary_receipt"] is None
                          and not r["witness_retained"], "Invalid missing mask")
                else:
                    check(len(mask) == 64 and all(c in "0123456789abcdef" for c in mask), "Mask digest")
                    # In nested masks, equal fixed counts imply equal masks.
                    expected_src = OPT if gg == go else WIT if n == w[5] else OPT if n == o[5] else None
                    check(src == expected_src and (r["witness_retained"] or not (w[6] or o[6])),
                          "Invalid reuse or retention")
                check((r["overhead_sec"] is None) == (src is not None), "Overhead mismatch")
                if src:
                    wall, _, first, quality, score, count, keep = b["arms"][src]
                    prior = dict(zip(history["receipt_fields"], first, strict=True)) if first else None
                    check((wall, prior, quality, score, count, keep) ==
                          (r["wall_sec"], r["primary_receipt"], r["primary_quality_label"],
                           r["y_primary"], n, r["witness_retained"]), "Reused measurement changed")
                receipt(r, b["l_ref"], b["u_ref"], True, frozen=True)
                source = src or ("new" if mask else "timeout")
                reused[source] += 1
                by_source.setdefault(source, []).append(r["y_primary"] - o[4])
                for key, value in zip(vals, (o[4], r["y_primary"], w[4])):
                    vals[key].append(value)
            scores.append(vals)
            cost = diag["cal_service_wall_sec"]["optset_eb"]
            check(cost == diag["optset_probe_audit"]["eb"]["total_wall_sec"], "Probe cost mismatch")
            by_arch.append(dict(archive=a, gamma=[gw, go, gg], grid=summarize(part), reuse=dict(reused),
                                grid_minus_opt_by_source_s={k: mean(v) for k,v in by_source.items()},
                                continuous_fixed=mean(b["arms"][WIT][5] for b in old),
                                opt_fixed=mean(b["arms"][OPT][5] for b in old),
                                probe_cost_s=cost,
                                net_48_s=sum(vals["continuous"])-sum(vals["opt"])-cost,
                                **contrasts(vals)))
        pooled = {k: [mean(pair) for pair in zip(scores[0][k], scores[1][k])] for k in scores[0]}
        blocks = [b for b in history["blocks"] if b["network"] == family and b["split"] == "test_id"]
        report[family] = dict(archives=by_arch, pooled=contrasts(pooled), service=service_sensitivity(blocks))
    return report


def contrasts(v):
    return dict(means={k: mean(x) for k, x in v.items()}, opt_vs_grid=paired(v["opt"], v["grid"]),
                grid_vs_continuous=paired(v["grid"], v["continuous"]),
                opt_vs_continuous=paired(v["opt"], v["continuous"]))


def calibration(rows, cut, pins):
    w, z, probes = [], [], []
    exclusion_margins, inversions = [], []
    for r in rows:
        g = r["witness_gamma"]
        check((g is not None) == r["verified_1pct"] and (g is None or g >= 0), "Witness validity")
        initial = next((i for i, v in enumerate(GRID[:-1]) if g is not None and v-1e-9 > g), 15)
        lo, hi, best = 0, initial-1, initial
        for p in r["probes"]:
            mid = (lo+hi)//2
            late = p["wall_sec"] > 10
            status = p["probe_status"]
            check(r["ref_valid"] and lo <= hi and p["grid_idx"] == mid and 0 <= p["n_fix"] <= 76
                  and p["wall_sec"] >= 0 and p["overdue"] is late and (not late or status == "unresolved"),
                  "Inconsistent probe")
            if status == "found":
                check(0 < p["u_best"] <= 1.01*r["l_ref"], "Invalid probe witness")
                best, hi = mid, mid-1
            else:
                check(status in ("proven_excluded", "unresolved"), "Probe status")
                if status == "proven_excluded":
                    # All recorded exclusions have numerical bounds. Reconstruct
                    # the strict probe test without relying on an infeasible flag.
                    l, u = p["l_best"], p["u_best"]
                    guard = 1.01*r["l_ref"] + 1e-5
                    check(l is not None and u is not None and math.isfinite(l) and math.isfinite(u)
                          and min(l, u) > guard, "Invalid exclusion bound")
                    # Preserve small numerical inversions and test the lower of
                    # the two values against the same guard, without slack.
                    if l > u:
                        inversions.append((l-u)/math.ulp(u))
                        check(inversions[-1] <= 3, "Exclusion bounds crossed by over three ULPs")
                    exclusion_margins.append(min(l, u)-guard)
                lo = mid+1
        check((lo > hi or not r["ref_valid"]) and (initial, best) == (r["idx_wit"], r["best_idx"]),
              "Bisection endpoint")
        w.append(initial)
        z.append(best)
        probes.extend(r["probes"])
    k = math.ceil(.95*(len(rows)+1))
    iw, iz = sorted(w)[k-1], sorted(z)[k-1]
    check(cut == dict(**pins, n_cal=60, k=k, idx_wit=iw, best_idx=iz, gamma_wit=GRID[iw],
                      gamma_opt=GRID[iz], cal_sha256=digest(rows, True)), "Cutoff replay failed")
    lower, upper, used = [0]*60, list(w), []
    for i in sorted(range(60), key=lambda i: (-w[i], i)):
        if sorted(lower)[k-1] == sorted(upper)[k-1]:
            break
        lower[i] = upper[i] = z[i]
        used.append(i)
    check(sorted(lower)[k-1] == sorted(upper)[k-1] == iz, "Rank replay failed")
    chosen = [p for i in used for p in rows[i]["probes"]]
    return dict(gamma_opt=GRID[iz], gamma_wit=GRID[iw], valid_refs=sum(r["ref_valid"] for r in rows),
                verified=sum(r["verified_1pct"] for r in rows), strict_improvements=sum(x>y for x,y in zip(w,z)),
                crosses_cutoff=sum(x>iz>=y for x,y in zip(w,z)), records_used=len(used),
                probe_status=dict(Counter(p["probe_status"] for p in probes)), late=sum(p["overdue"] for p in probes),
                ref_status=dict(Counter(r["ref_status"] for r in rows)),
                exclusion_bounds_checked=len(exclusion_margins),
                min_exclusion_margin=min(exclusion_margins, default=None),
                exclusion_inversions=len(inversions), max_inversion_ulps=max(inversions, default=0),
                probes_used=len(chosen), probes_total=len(probes), recorded_s_used=sum(p["wall_sec"] for p in chosen),
                recorded_s_total=sum(p["wall_sec"] for p in probes),
                ranks={k1: [GRID[sorted(w)[k1-1]], GRID[sorted(z)[k1-1]]] for k1 in range(57,61)})


def targets(rows, cut):
    for i, r in enumerate(rows):
        arms, order = r["arms"], ORDERS[i%6]
        check(r["cutoff"] == cut and set(arms) == set(order) and r["arm_order"] == list(order),
              "Target cutoff, arms or order")
        sources = {}
        for key in order:
            v = arms[key]
            m, src = v["mask"], v["reused_from"]
            if m is None:
                check(key != "cold" and cut["gamma_"+key] is not None and v["status"] == "feature_timeout"
                      and src is v["n_fixed_binaries"] is v["witness_retained"] is v["primary_receipt"] is None,
                      "Unexpected timeout")
            else:
                check(len(m) == 76 and set(m) <= set(".01") and v["n_fixed_binaries"] == 76-m.count("."),
                      "Wrong target mask")
                y = r["y_ref"]
                retained = None if y is None else all(a == "." or a == b for a,b in zip(m,y))
                check(v["witness_retained"] is retained, "Target retention")
                if key == "cold" or cut["gamma_"+key] is None:
                    check(m == "."*76, "Cold mask")
                    canonical = "cold"
                else:
                    canonical = sources.setdefault(m, key)
                check(src == (None if key == canonical else canonical), "Unexpected target alias")
                if src:
                    check(v == dict(arms[src], reused_from=src), "Alias changed result")
            receipt(v, r["l_ref"], r["u_ref"], r["ref_valid"])
        om, wm = arms["opt"]["mask"], arms["wit"]["mask"]
        if om and wm:
            check(all(b == "." or a == b for a,b in zip(om,wm)) and
                  (cut["gamma_opt"] != cut["gamma_wit"] or om == wm), "Non-nested target masks")
    # Count only distinct measured executions. The two infinite thresholds
    # alias the same cold run. UNCERTIFIED alone does not imply a timeout.
    measured = [v for r in rows for v in r["arms"].values() if v["reused_from"] is None]
    statuses = Counter(v["status"] for v in measured)
    check(statuses == {TIMEOUT: 24}, "Target execution timeout statuses")
    for v in measured:
        l, u = v["l_final"], v["u_final"]
        check(v["wall_sec"] >= 30. and v["primary_receipt"] is None and
              l is not None and u is not None and 0 < l and u > 1.02*l, "Target timeout evidence")
    stats, values = {}, {}
    for key in ORDERS[0]:
        part = [r["arms"][key] for r in rows]
        values[key] = [p["y_primary"] for p in part]
        stats[key] = dict(**summarize(part), reuse=dict(Counter(p["reused_from"] or "own" for p in part)),
                          status=dict(Counter(p["status"] for p in part)),
                          retained=sum(p["witness_retained"] is True for p in part),
                          retention_known=sum(p["witness_retained"] is not None for p in part))
    return dict(arms=stats, valid_refs=sum(r["ref_valid"] for r in rows),
                execution_status=dict(statuses), ref_status=dict(Counter(r["ref_status"] for r in rows)),
                opt_vs_cold=paired(values["opt"], values["cold"]),
                opt_vs_wit=paired(values["opt"], values["wit"]))


def compute(shards, cut):
    prior = json.loads(pinned("study2_receipt_summary.json",
        "fd76b028fae86d19766d56750bdc319c95fa3f7b037e96206b6c7370a2da1a28"))["total_eff_h"]
    paid, reserve = Counter(), Counter()
    covered = {k: [] for k in LIMITS}
    for s in shards:
        stage, start, end, w = (s[key] for key in ("stage", "start", "end", "workers"))
        size, seconds = LIMITS[stage]
        n = end-start
        check(0 <= start < end <= size and 1 <= w <= n and s["success"] is True and s["codes"] == [0]*n,
              "Invalid shard coverage or failure")
        cap = math.ceil(n/w)*seconds + 20
        check(s["release_sha256"] == RELEASE and
              s["cutoff_sha256"] == (digest(cut) if stage == "target" else None), "Invalid deployment")
        check(cap == s["cap"] and w*cap <= 1.2*(seconds+20)*n and 0 < s["wall"] <= cap and
              abs(s["hours"] - w*s["wall"]/3600) < 1e-12, "Shard charge mismatch")
        covered[stage].extend(range(start,end))
        paid[stage] += s["hours"]
        reserve[stage] += w*cap/3600
    check(all(sorted(covered[k]) == list(range(n)) for k,(n,_) in LIMITS.items()), "Missing or duplicate item")
    check(prior + sum(reserve.values()) <= 60, "Excess allocation")
    return dict(reserved_h=dict(reserve), paid_h=dict(paid), extra_h=sum(paid.values()), prior_h=prior,
                combined_h=prior+sum(paid.values()), shards=len(shards))


def verify():
    links = json.loads(pinned("sioux_topology.json", TOPOLOGY))
    check(len({(u,v) for u,v,d in links if 0 <= u < 24 and 0 <= v < 24 and u != v and d > 0}) == 76,
          "Unexpected directed topology")
    packet = json.loads(pinned("diagnostics.json", PACKET_SHA))
    return check_packet(packet)


def check_packet(packet):
    json.dumps(packet, allow_nan=False)
    check(set(packet) == {*LIMITS, "cutoff", "shards"} and all(len(packet[k]) == n for k,(n,_) in LIMITS.items()),
          "Unexpected diagnostic roster")
    raw = pinned("study2_execution_SHA256SUMS.txt",
        "51042150103b46ade40d85f88f7fe2c41d825ef191ef1607aeaf263f8b7f4bb8")
    manifest = {path: h for h,path in (line.split() for line in raw.decode().splitlines())}
    model = manifest["study2_confirm_v2p1_mmcn_p1/stage2/archive_0_loc.pkl"]
    pins = dict(model_sha256=model, topology_sha256=TOPOLOGY)
    for stage, start in (("cal", 43000000), ("target", 43100000)):
        for i, r in enumerate(packet[stage]):
            check((r["stage"],r["i"],r["seed"]) == (stage,i,start+i) and r["ok"] is True
                  and all(r[k] == v for k,v in pins.items()) and 0 < r["ref_wall_sec"] <= r["wall_sec"],
                  "Transfer roster, time or provenance")
            if stage == "target":
                check(r["ref_status"] == TIMEOUT and r["ref_wall_sec"] >= 150.,
                      "Target reference timeout mismatch")
            lo, hi, y = r["raw_l_ref"], r["raw_u_ref"], r["y_ref"]
            if None not in (lo,hi) and hi < lo <= hi + math.ulp(hi):
                lo, hi = hi, lo
            valid = None not in (lo,hi) and 1e-9 < lo <= hi
            check((y is None or (len(y)==76 and set(y)<=set("01"))) and
                  (lo,hi) == (r["l_ref"], r["u_ref"]) and valid is r["ref_valid"] and
                  r["verified_1pct"] is (valid and y is not None and hi <= 1.01*lo), "Reference mismatch")
    cut = packet["cutoff"]
    grid = gridded(packet["grid"],manifest)
    indices = json.loads(pinned("calibration_indices.json",
        "75b084f3280f22e31095db4d783ae9531718b865e898868f5531ee22bba57b57"))
    return dict(grid=grid, rank_sensitivity=rank_sensitivity(indices, grid), excess=timing_excess(),
                cal=calibration(packet["cal"],cut,pins),
                target=targets(packet["target"],cut), compute=compute(packet["shards"],cut))


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
