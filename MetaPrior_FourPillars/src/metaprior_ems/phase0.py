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
from metaprior_sivar.protocol import hardware_metadata, reused_decision, verify_smoke_calls
from metaprior_sivar.sivar_race import SIVARRace
from metaprior_sivar.streams import Stream

from .data_custodian import origin_ids
from .g0_audit import (DIRECT_PAID, TRUTH_ROWS, code_hash, digest, run_g0, save,
                       truth_panels)
from .inference import expected_battery, protocol_manifest, summarize, validate_checkpoint
from .menu_and_features import build_context, fit_reference
from .simulator import EMSEvaluator


def _entrants():
    roster = dict(saa=b.DirectSAA(), proxy=b.TopProxyDirectRace(),
                  neighbor=b.IncumbentNeighborDuel(), gp=b.ColdDSPBO_CVaR(),
                  opt_design=b.OptDesignLinearRace(),
                  cold=b.ColdFullFeatureScreenDuel(), zero_screen=b.NominalSeededResidualRiskRace(0))
    for model in ("mean_scale", "es"):
        for fraction in (.25, .5):
            roster[f"{model}-{int(100*fraction)}"] = b.NominalSeededResidualRiskRace(fraction, model)
    if len(roster) != DIRECT_PAID:
        raise RuntimeError("G0 control roster mismatch")
    return roster


def _gains(risk, left, right):
    return list(paired_gains(risk[left], risk[right], identical=left == right))


def _score(c, ev, replay, row, margins, supports, battery, rows, actions, comparisons):
    """Complete selection first. Each generator buys one pair per distinct policy."""
    evaluators = {"base": ev, "fleet": EMSEvaluator(fleet_factor=.9),
                  "offload": EMSEvaluator(offload_mean=40)}
    stress_actions = {law: {} for law in evaluators}
    for stress in ("high_load", "permuted", "fleet", "offload"):
        law = stress if stress in evaluators else "base"
        for budget in (128, 256):
            key = f"G3/{budget}/{stress}"
            margins[key] = margins[key+"/delay"] = -30.
            if c.origin_id not in battery[stress]["eligible"]:
                continue
            if stress == "high_load":
                decision = reused_decision(row["decisions"], f"{budget}/primary")
            else:
                support = supports["permuted" if stress == "permuted" else "primary"]
                decision = asdict(SIVARRace(support).run(
                    c, evaluators[law], budget, replay_id=replay, study_id="p4v2"))
            row["decisions"][key] = decision
            stress_actions[law][key] = decision["policy_idx"]

    inc = c.incumbent_idx
    row["panel_risks"] = {}
    with decoder.ResearchLedger() as ledger:
        for law, cells in stress_actions.items():
            ordinary_ids = sorted({inc, *cells.values()})
            distinct = set(ordinary_ids)
            if law == "base":
                distinct.update(actions.values())
            evaluator = evaluators[law]
            study = "p4v2" if law == "base" else "p4v2-stress-"+law
            risk, calls = truth_panels(c, evaluator, distinct, replay, rows, study_id=study)
            ledger.calls += calls
            row["truth_calls"] += calls
            panels = row["panel_risks"][law] = {str(i): asdict(r) for i, r in risk.items()}
            keys = Stream(study, "ems", c.origin_id, replay, "ordinary").keys(rows)
            ordinary = ledger.buy(evaluator, c, ordinary_ids, keys, mode="uniform")
            row["ordinary_calls"] += ordinary.calls_charged
            means = dict(zip(ordinary_ids, ordinary.aux_metrics["ordinary_delay"].mean(axis=1)))
            for idx, mean in means.items():
                panels[str(idx)]["ordinary_delay"] = float(mean)
            if law == "base":
                for label, (left, right) in comparisons.items():
                    row["contrasts"][label] = _gains(risk, actions[left], actions[right])
            for key, idx in cells.items():
                _, budget, stress = key.split("/")
                gain = _gains(risk, idx, inc)
                delay = float(means[inc]-means[idx])
                row["contrasts"][key] = gain
                row["contrasts"][key+"/delay"] = [delay, delay]
                row["catastrophe"] |= battery[stress][budget] == c.origin_id and gain[0] < -120


def _origin(c, ev, replay, supports, caps, common_time, archive_cpu, persistent,
            margins, battery, *, mini, frozen_sign):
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
                jobs[label] = strategy, (0 if method == "nominal" else cost), None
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
            jobs["cold_var_only"] = b.ColdVarianceOnlyScreenDuel(), budget, None
            contrast("G2/cold_var_only", buyer, "cold_var_only", 3.75)
            contrast("G2/cold", buyer, "256/delayed/cold", 3.75)
            contrast("G2/challenger", buyer+"/nominee", "random/nominee", 0.)
            jobs["all_patients"] = SIVARRace(support, all_patients=True), budget, None
            jobs["mean_score"] = SIVARRace(support, q=0), budget, None
            # Common global scaling is recorded as an alias. It does not buy
            # an extra independent comparison of the very same selector.
            fitted = ("unnormalized", "log_variance", "joint_mean_var",
                      *(name for name in supports if name.startswith("depth_")))
            for name in fitted:
                jobs[name] = SIVARRace(supports[name]), budget, None
            jobs["frozen_sign"] = SIVARRace(support, frozen_sign=frozen_sign), budget, None
            jobs["no_protection"] = SIVARRace(support, no_protection=True), budget, None
            for name in ("all_patients", "mean_score", "frozen_sign", "no_protection", *fitted):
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
        if timeout is not None:
            record.update(allowance_seconds=timeout+common_time,
                          total_seconds=decision.wall_seconds+common_time)
        if budget == sys.maxsize:
            record["unused_calls"] = None
        row["decisions"][key] = record

    _score(c, ev, replay, row, margins, supports, battery, rows, actions, comparisons)
    row["online_calls"] = sum(r["calls_charged"] for r in row["decisions"].values())
    return row


def _protocol(data, audit, depths):
    high = tuple(o for o in origin_ids("dev")
                 if data.library(o).forecast_load >= audit["load_q75"])
    return protocol_manifest(high, synthetic=data.synthetic, depths=depths)


def _contexts(data, manifest):
    start = process_time()
    reference = fit_reference(data)
    source = [build_context(data, o, reference=reference) for o in origin_ids("source")]
    source_setup = process_time()-start
    targets = []
    for origin in manifest.expected_origins:
        start = perf_counter()
        c = build_context(data, origin, reference=reference)
        targets.append((c, perf_counter()-start))
    return source, targets, source_setup


def run_replay(source, targets, audit, replay, *, manifest, source_setup=0., depths=()):
    if len(source) != 24 or any(c.split != "source" for c in source):
        raise PermissionError("24 historical tasks required")
    battery = expected_battery(manifest, replay)
    ev = EMSEvaluator(backend="c")
    start = process_time()
    with decoder.ResearchLedger() as ledger:
        tasks = decoder.buy_archive(source, ev, replay)
        ledger.calls = sum(t.losses.size for t in tasks)
        primary = decoder.decode(tasks)
        cpu = source_setup + process_time()-start
        controls = decoder.archive_controls(tasks, primary, ev, replay, "ems",
                                            audit["support_permutation"], depths)
    result = dict(replay_id=replay, archive_calls=ledger.calls,
                  clock_caps=audit["canary"]["p95_seconds"], truth_rows=manifest.truth_rows,
                  archive_cpu_seconds=cpu, source_setup_seconds=source_setup,
                  research_setup="measured per replay", hardware=hardware_metadata(),
                  zero_denominators=primary.zero_denominators, synthetic=audit["synthetic"],
                  protocol_sha256=manifest.sha256, origins={}, margins={}, battery=battery,
                  **controls)
    for index, (c, setup) in enumerate(targets):
        if index % 64 == 0:
            persistent = {(budget, mode): b.PersistentDirect()
                          for budget in (128, 256) for mode in ("calls", "clock")}
        result["origins"][c.origin_id] = _origin(c, ev, replay, result["supports"],
            audit["canary"]["p95_seconds"], setup, cpu, persistent, result["margins"],
            battery, mini=audit["synthetic"], frozen_sign=result["frozen_sign"])
    return result


def _read(path):
    obj = json.loads(path.read_text())
    if digest({k:v for k,v in obj.items() if k!="manifest_sha256"}) != obj["manifest_sha256"]:
        raise ValueError(f"invalid checkpoint checksum at {path}")
    return obj


def _publish(path, doc):
    save(path, dict(doc, manifest_sha256=digest(doc)))


def run_stage(data, stage, output_dir, *, shard_index=0, num_shards=1, depths=()):
    import fcntl
    if stage not in ("g0", "smoke", "futility16", "dev80"):
        raise PermissionError("confirmation is sealed")
    if not 0 <= shard_index < num_shards:
        raise ValueError("require 0 <= shard-index < num-shards")
    out = Path(output_dir)
    if stage == "smoke":
        if not data.synthetic or num_shards != 1:
            raise PermissionError("smoke requires an unsharded synthetic fixture")
        out = out / "smoke" / digest([code_hash(), data.audit, sorted(depths)])
    out.mkdir(parents=True, exist_ok=True)
    with (out/f"worker-{shard_index:04d}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _run_locked(data, stage, out, shard_index, num_shards, depths)


def _run_locked(data, stage, out, shard_index, num_shards, depths):
    if stage == "g0" and shard_index != 0:
        return dict(stage=stage, shard=shard_index, assigned=0)
    path = out/"g0.json"
    if stage in ("g0", "smoke") and not path.exists():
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
    manifest = _protocol(data, audit, depths)
    caps = audit["canary"]["p95_seconds"]
    identity = digest([audit["manifest_sha256"], data.audit, num_shards, manifest.sha256])
    if stage == "dev80":
        futility_path = out/"futility16.json"
        if not futility_path.exists():
            raise PermissionError("complete the 16-replay look before dev80")
        look = _read(futility_path)
        if look["identity"] != identity or (look["stop"] and not data.synthetic):
            raise PermissionError("futility look blocked further development")
    n = {"smoke": 1, "futility16": 16, "dev80": 80}[stage]

    def checkpoint(i):
        return out/f"shard-{i % num_shards:04d}"/f"replay-{i:03d}.json"

    pending = []
    for i in range(n):
        if checkpoint(i).exists():
            item = _read(checkpoint(i))
            if item["identity"] != identity or item["replay_id"] != i:
                raise ValueError("replay identity changed")
            validate_checkpoint(item, manifest, clock_caps=caps)
        elif i < 16 and n == 80:
            raise ValueError("missing original futility replay")
        elif i % num_shards == shard_index:
            pending.append(i)
    for i in pending:
        source, targets, source_setup = _contexts(data, manifest)
        record = run_replay(source, targets, audit, i, source_setup=source_setup,
                            manifest=manifest, depths=depths)
        validate_checkpoint(record, manifest, clock_caps=caps)
        _publish(checkpoint(i), dict(record, identity=identity))
    completed = [i for i in range(n) if checkpoint(i).exists()]
    result = dict(stage=stage, shard=shard_index, completed=len(completed),
                  assigned=len(pending), synthetic=data.synthetic, protocol_sha256=manifest.sha256)
    if stage == "smoke":
        record = _read(checkpoint(0))
        validate_checkpoint(record, manifest, clock_caps=caps)
        verify_smoke_calls(record, manifest)
        row = record["origins"][manifest.expected_origins[0]]
        return dict(result, checkpoint=str(checkpoint(0)), resumed=not pending,
                    archive_calls=record["archive_calls"], online_calls=row["online_calls"],
                    research_archive_calls=record["research_archive_calls"],
                    truth_calls=row["truth_calls"], ordinary_calls=row["ordinary_calls"],
                    timeouts=row["timeouts"], calls_conserved=True, manifest_validated=True,
                    eligible_for_dev=False, confirmation="sealed")
    if len(completed) == n:
        # Only the final shard publishes, with an advisory lock for concurrent completions.
        import fcntl
        with (out/"aggregate.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            summary = out/(stage+".json")
            if not summary.exists():
                def records():
                    for i in range(n):
                        record = _read(checkpoint(i))
                        if record["identity"] != identity or record["replay_id"] != i:
                            raise ValueError("mixed checkpoint manifests")
                        yield record

                stats = summarize(records(), futility=n==16, manifest=manifest, clock_caps=caps)
                _publish(summary, dict(stats, identity=identity, synthetic=data.synthetic))
            stats = _read(summary)
            if stats["identity"] != identity:
                raise ValueError("summary identity changed")
            result.update(stop=stats["stop"], summary=str(summary))
    return result
