"""Static EMS development protocol. No confirmation stage or R1 Gate access."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np

from metaprior_sivar import baselines as b, decoder
from metaprior_sivar.metrics import paired_gains
from metaprior_sivar.sivar_race import SIVARRace
from metaprior_sivar.streams import Stream

from .data_custodian import origin_ids
from .g0_audit import (DIRECT_PAID, TRUTH_ROWS, code_hash, digest, run_g0, save,
                       truth_panels)
from .inference import summarize
from .menu_and_features import build_context, fit_reference
from .simulator import EMSEvaluator


def _entrants():
    roster = dict(saa=b.DirectSAA(), proxy=b.TopProxyDirectRace(),
                  neighbor=b.IncumbentNeighborDuel(), gp=b.ColdDSPBO_CVaR(),
                  cold=b.ColdFullFeatureScreenDuel(), zero_screen=b.NominalSeededResidualRiskRace(0))
    for model in ("mean_scale", "es"):
        for fraction in (.25, .5):
            roster[f"{model}-{int(100*fraction)}"] = b.NominalSeededResidualRiskRace(fraction, model)
    if len(roster) != DIRECT_PAID:
        raise RuntimeError("G0 control roster mismatch")
    return roster


def _gains(risk, left, right):
    return list(paired_gains(risk[left], risk[right], identical=left == right))


def _support_set(tasks, replay, primary):
    seed = Stream("p4v2", "ems", "portfolio", replay, "random-support").keys(1)[0]
    supports = dict(primary=primary.support(), random=decoder.random_support(tasks, seed).support(),
                    mean=decoder.mean_only_support(tasks).support(),
                    signed=decoder.signed_pooling(tasks).support(),
                    multitask=decoder.standardized_multitask_ridge(tasks).support())
    supports["unnormalized"] = decoder.unnormalized_projection(tasks).support()
    supports["common_scale"] = decoder.common_scale_global(tasks).support()
    supports["log_variance"] = decoder.centered_log_var(tasks).support()
    gen = Stream("p4v2", "ems", "portfolio", replay, "permutation").generator()
    permutation = gen.permutation(len(primary.ranking))
    supports["permuted"] = tuple(int(permutation[i]) for i in primary.support())
    return supports


def _stress(c, replay, row, margins, supports, battery, name, evaluator, rows):
    study = "p4v2-stress-"+name
    support = supports["permuted" if name == "permuted" else "primary"]
    actions = {}
    for budget in (128, 256):
        key = f"G3/{budget}/{name}"
        margins[key] = margins[key+"/delay"] = -30.
        if c.origin_id not in battery[name]["eligible"]:
            continue
        result = SIVARRace(support).run(c, evaluator, budget, replay_id=replay, study_id=study)
        row["decisions"][key] = asdict(result)
        actions[budget] = result.policy_idx
    if not actions:
        return
    distinct = sorted(set(actions.values()) | {c.incumbent_idx})
    risk, calls = truth_panels(c, evaluator, distinct, replay, rows, study_id=study)
    keys = Stream(study, "ems", c.origin_id, replay, "ordinary").keys(rows)
    ordinary = evaluator.eval_batch(c, distinct, keys, mode="uniform")
    means = dict(zip(distinct, ordinary.aux_metrics["ordinary_delay"].mean(axis=1)))
    row["truth_calls"] += calls
    row["ordinary_calls"] += ordinary.calls_charged
    for budget, idx in actions.items():
        key = f"G3/{budget}/{name}"
        gain = _gains(risk, idx, c.incumbent_idx)
        delay = float(means[c.incumbent_idx]-means[idx])
        row["contrasts"][key] = gain
        row["contrasts"][key+"/delay"] = [delay, delay]
        row["catastrophe"] |= battery[name][str(budget)] == c.origin_id and gain[0] < -120


def _origin(c, ev, replay, supports, caps, common_time, archive_cpu, persistent,
            margins, battery, *, mini):
    """Pair decision streams, then score distinct decisions once per generator."""
    if c.split != "dev" or c.origin_id not in origin_ids("dev"):
        raise PermissionError("only registered 2023 origins may enter development")
    rows = 16 if mini else TRUTH_ROWS
    row = dict(contrasts={}, timeouts={}, catastrophe=False, decisions={}, truth_calls=0,
               ordinary_calls=0, setup_seconds=common_time,
               effective_days=c.policy_metadata["library"].effective_days,
               fallback=c.policy_metadata["library"].fallback)
    jobs, comparisons, actions = {}, {}, {}

    def contrast(label, left, right, margin=None):
        comparisons[label] = (left, right)
        if margin is not None:
            margins[label] = margin

    for budget in (128, 256):
        buyer = f"{budget}/primary"
        support = supports["primary"]
        jobs[buyer] = SIVARRace(support), budget, None
        roster = _entrants()
        roster["nominal"] = b.ZeroCallNominal()
        horizons = (np.inf, 64) if mini else b.HORIZONS
        for h in horizons:
            cost = b.direct_budget(budget, h)
            name = "delayed" if h == np.inf else f"H{h}"
            rules = dict(roster)
            if h == 64:
                rules["persistent"] = persistent[budget, "calls"]
            for method, strategy in rules.items():
                label = f"{budget}/{name}/{method}"
                if method == "nominal" and h != np.inf:
                    label = f"{budget}/delayed/nominal"
                jobs[label] = strategy, cost, None
                required = h in (64, np.inf)
                contrast(f"{'G1' if required else 'horizon'}/{budget}/{name}/{method}",
                         buyer, label, (18.75 if h == np.inf else 15.) if required else None)
        # Both timed access regimes use the identical timed buyer.
        cap = caps[str(budget)] - common_time
        timed = buyer+"/clock"
        jobs[timed] = SIVARRace(support), budget, cap
        for h, price, tag in ((np.inf, 18.75, "delayed"), (64, 15., "H64")):
            allowance = cap + archive_cpu/h
            rules = {**roster, "batched": b.TimedBatchedSAA()}
            if h == 64:
                rules["persistent"] = persistent[budget, "clock"]
            for name, rule in rules.items():
                label = f"{budget}/clock/{tag}/{name}"
                if name not in ("batched", "nominal"):
                    rule = b.TimedDirect(rule, b.direct_budget(budget, h))
                jobs[label] = rule, sys.maxsize, allowance
                contrast("G1/"+label, timed, label, price)
        if budget == 256:
            for name in ("random", "mean", "signed", "multitask"):
                jobs[name] = SIVARRace(supports[name]), budget, None
                contrast("G2/"+name, buyer, name, 0. if name=="multitask" else 3.75)
            for name, cls in (("one_shot", b.StaticOneShotSurrogate), ("duel96", b.SingleDuel96)):
                jobs[name] = cls(support), budget, None
                contrast("G2/"+name, buyer, name, 0.)
            contrast("G2/cold", buyer, "256/delayed/cold", 3.75)
            contrast("G2/challenger", buyer+"/nominee", "random/nominee", 0.)
            jobs["all_patients"] = SIVARRace(support, all_patients=True), budget, None
            jobs["mean_score"] = SIVARRace(support, q=0), budget, None
            # Common global scaling is recorded as an alias. It does not buy
            # an extra independent comparison of the very same selector.
            for name in ("unnormalized", "log_variance"):
                jobs[name] = SIVARRace(supports[name]), budget, None
            for name in ("all_patients", "mean_score", "unnormalized", "log_variance"):
                contrast("secondary/"+name, buyer, name)

    gen = Stream("p4v2", "ems", c.origin_id, replay, "method-order").generator()
    for key in gen.permutation(list(jobs)).tolist():
        strategy, budget, timeout = jobs[key]
        decision = strategy.run(c, ev, budget, replay_id=replay, timeout=timeout)
        actions[key] = decision.policy_idx
        if key in ("256/primary", "random"):
            nominee = decision.challenger_idx
            actions[key+"/nominee"] = c.incumbent_idx if nominee is None else nominee
        if key.endswith("/primary/clock"):
            row["timeouts"][key] = bool(decision.fallback and decision.fallback.startswith("Timeout"))
        record = asdict(decision)
        if budget == sys.maxsize:
            record["unused_calls"] = None
        row["decisions"][key] = record

    risk, row["truth_calls"] = truth_panels(c, ev, actions.values(), replay, rows)
    row["panel_risks"] = {str(i): asdict(r) for i,r in risk.items()}
    for label, (left, right) in comparisons.items():
        row["contrasts"][label] = _gains(risk, actions[left], actions[right])
    for name, kwargs in (("high_load", {}), ("permuted", {}), ("fleet", {"fleet_factor": .9}),
                         ("offload", {"offload_mean": 40})):
        _stress(c, replay, row, margins, supports, battery, name, EMSEvaluator(**kwargs), rows)
    row["online_calls"] = sum(r["calls_charged"] for r in row["decisions"].values())
    return row


def _battery(targets, threshold, replay):
    battery = {}
    for name in ("high_load", "fleet", "offload", "permuted"):
        ids = [c.origin_id for c, _ in targets if name != "high_load" or
               c.policy_metadata["library"].forecast_load >= threshold]
        battery[name] = {"eligible": ids}
        for budget in (128, 256):
            gen = Stream("p4v2", "ems", name, replay, f"battery-{budget}").generator()
            battery[name][str(budget)] = str(gen.choice(ids)) if ids else None
    return battery


def _contexts(data):
    start = process_time()
    reference = fit_reference(data)
    source = [build_context(data, o, reference=reference, allow_confirmation=False)
              for o in origin_ids("source")]
    source_setup = process_time()-start
    targets = []
    for origin in origin_ids("dev")[:1 if data.synthetic else None]:
        start = perf_counter()
        c = build_context(data, origin, reference=reference, allow_confirmation=False)
        targets.append((c, perf_counter()-start))
    return source, targets, source_setup


def run_replay(source, targets, audit, replay, *, source_setup=0.):
    if len(source) != 24 or any(c.split != "source" for c in source):
        raise PermissionError("24 historical tasks required")
    battery = _battery(targets, audit["load_q75"], replay)
    ev = EMSEvaluator(backend="c")
    start = process_time()
    tasks = decoder.buy_archive(source, ev, replay)
    primary = decoder.decode(tasks)
    cpu = source_setup + process_time()-start
    supports = _support_set(tasks, replay, primary)
    result = dict(replay_id=replay, archive_calls=sum(t.losses.size for t in tasks),
                  archive_cpu_seconds=cpu, supports=supports,
                  source_setup_seconds=source_setup,
                  research_decode_seconds=source_setup+process_time()-start-cpu,
                  zero_denominators=primary.zero_denominators,
                  aliases={"common_scale": "unnormalized"},
                  origins={}, margins={}, battery=battery)
    for index, (c, setup) in enumerate(targets):
        if index % 64 == 0:
            persistent = {(budget, mode): b.PersistentDirect()
                          for budget in (128, 256) for mode in ("calls", "clock")}
        result["origins"][c.origin_id] = _origin(c, ev, replay, supports,
            audit["canary"]["p95_seconds"], setup, cpu, persistent, result["margins"],
            battery, mini=audit["synthetic"])
    return result


def _read(path):
    obj = json.loads(path.read_text())
    if digest({k:v for k,v in obj.items() if k!="manifest_sha256"}) != obj["manifest_sha256"]:
        raise ValueError(f"invalid checkpoint checksum at {path}")
    return obj


def _publish(path, doc):
    save(path, dict(doc, manifest_sha256=digest(doc)))


def _for_inference(checkpoint):
    # Discard detailed ledgers before reading the next replay.
    for row in checkpoint["origins"].values():
        for k in ("panel_risks", "decisions"):
            row.pop(k, None)
    return checkpoint


def run_stage(data, stage, output_dir, *, shard_index=0, num_shards=1):
    import fcntl
    if stage not in ("g0", "futility16", "dev80"):
        raise PermissionError("confirmation is sealed")
    if not 0 <= shard_index < num_shards:
        raise ValueError("require 0 <= shard-index < num-shards")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out/f"worker-{shard_index:04d}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _run_locked(data, stage, out, shard_index, num_shards)


def _run_locked(data, stage, out, shard_index, num_shards):
    if stage == "g0" and shard_index != 0:
        return dict(stage=stage, shard=shard_index, assigned=0)
    path = out/"g0.json"
    if stage == "g0" and not path.exists():
        save(path, run_g0(data))
    if not path.exists():
        raise PermissionError("missing source-only G0 manifest")
    audit = _read(path)
    if (audit["code_hash"] != code_hash() or audit["synthetic"] != data.synthetic or
            audit["source_vintage"] != data.audit["source_vintage"]):
        raise ValueError("G0 implementation or source inputs changed, use a new run directory")
    if stage == "g0":
        return audit
    if not data.synthetic and not audit["passed"]:
        raise PermissionError("G0 blocked real development")
    # Full identification includes the dev vintage. A reduced fixture can
    # exercise orchestration but can never release a real-data stage.
    identity = digest([audit["manifest_sha256"], data.audit, num_shards])
    if stage == "dev80":
        futility_path = out/"futility16.json"
        if not futility_path.exists():
            raise PermissionError("complete the 16-replay look before dev80")
        look = _read(futility_path)
        if look["identity"] != identity or (look["stop"] and not data.synthetic):
            raise PermissionError("futility look blocked further development")
    n = 16 if stage == "futility16" else 80

    def checkpoint(i):
        return out/f"shard-{i % num_shards:04d}"/f"replay-{i:03d}.json"

    pending = []
    for i in range(n):
        if checkpoint(i).exists():
            item = _read(checkpoint(i))
            if item["identity"] != identity or item["replay_id"] != i:
                raise ValueError("replay identity changed")
        elif i < 16 and n == 80:
            raise ValueError("missing original futility replay")
        elif i % num_shards == shard_index:
            pending.append(i)
    if pending:
        source, targets, source_setup = _contexts(data)
        for i in pending:
            record = run_replay(source, targets, audit, i, source_setup=source_setup)
            _publish(checkpoint(i), dict(record, identity=identity))
    completed = [i for i in range(n) if checkpoint(i).exists()]
    result = dict(stage=stage, shard=shard_index, completed=len(completed),
                  assigned=len(pending), synthetic=data.synthetic)
    if len(completed) == n:
        # Only the final shard publishes, with an advisory lock for concurrent completions.
        import fcntl
        with (out/"aggregate.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            summary = out/(stage+".json")
            if not summary.exists():
                records = [_for_inference(_read(checkpoint(i))) for i in range(n)]
                if any(r["identity"] != identity for r in records):
                    raise ValueError("mixed checkpoint manifests")
                stats = summarize(records, futility=n==16)
                _publish(summary, dict(stats, identity=identity, synthetic=data.synthetic))
            stats = _read(summary)
            if stats["identity"] != identity:
                raise ValueError("summary identity changed")
            result.update(stop=stats["stop"], summary=str(summary))
    return result
