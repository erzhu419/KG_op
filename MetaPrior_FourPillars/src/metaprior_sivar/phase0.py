"""Static replay over a shared track evaluator. No data loading or release path.

Selection sees only the ordinary context and eval_batch API. For the financial
battery the evaluator also provides trailing_vol(context) and stressed(name).
All truth panels, including the pre-duel contrasts, are bought after selection.
"""
from __future__ import annotations

from dataclasses import asdict
from math import inf
import sys
from time import process_time
from typing import Protocol

import numpy as np

from . import baselines as b, decoder
from .metrics import paired_gains, panel_risk, sample
from .protocol import HEDGING_TIMED_EXTRA, hardware_metadata, reused_decision
from .sivar_race import SIVARRace
from .streams import Stream
from .types import TrackEvaluator


BUDGETS = (128, 256)
H0 = 4
GATES = (inf, H0, 64)
STRESSES = ("high_vol", "double_cost", "maint_25", "permuted")
STUDY = "p4v2"


class ReplayEvaluator(TrackEvaluator, Protocol):
    """A track provides its own as-of state, stress variants and mean_pnl_bp."""

    track: str
    replay: int
    synthetic: bool

    def trailing_vol(self, context) -> float: ...

    def stressed(self, name: str) -> TrackEvaluator: ...

    def historical_enumeration(self): ...


def _roster():
    rules = dict(nominal=b.ZeroCallNominal(), saa=b.DirectSAA(),
                 proxy=b.TopProxyDirectRace(), neighbor=b.IncumbentNeighborDuel(),
                 gp=b.ColdDSPBO_CVaR(), cold=b.ColdFullFeatureScreenDuel(),
                 opt_design=b.OptDesignLinearRace(),
                 zero_screen=b.NominalSeededResidualRiskRace(0))
    for model in ("mean_scale", "es"):
        for pct in (25, 50):
            rules[f"{model}-{pct}"] = b.NominalSeededResidualRiskRace(pct / 100, model)
    return rules


def _archive(source, evaluator, replay, track, permutation, depths):
    setup = sum(c.policy_metadata.get("setup_cpu_seconds", 0.) for c in source)
    start = process_time()
    with decoder.ResearchLedger() as ledger:
        tasks = decoder.buy_archive(source, evaluator, replay, track=track, depth=8)
        ledger.calls = sum(t.losses.size for t in tasks)
        primary = decoder.decode(tasks)
        cpu = setup + process_time() - start
        if ledger.calls != 6144:
            raise RuntimeError("archive call mismatch")
        controls = decoder.archive_controls(tasks, primary, evaluator, replay,
                                            track, permutation, depths)
    return dict(archive_calls=ledger.calls, archive_cpu_seconds=cpu, source_setup_seconds=setup,
                zero_denominators=primary.zero_denominators, **controls)


def _battery(targets, evaluator, threshold, replay, track):
    """Draw before buying any simulations. Empty strata remain unresolved."""
    if not np.isfinite(threshold):
        raise ValueError("missing source volatility threshold")
    vols = {c.origin_id: evaluator.trailing_vol(c) for c in targets}
    battery = {}
    for stress in STRESSES:
        ids = [o for o, v in vols.items() if stress != "high_vol" or v >= threshold]
        for budget in BUDGETS:
            rng = Stream(STUDY, track, stress, replay, f"battery-{budget}").generator()
            battery[f"{budget}/{stress}"] = dict(
                eligible=ids, drawn_origin=str(rng.choice(ids)) if ids else None)
    return battery, vols


def _truth(context, evaluator, ids, replay, track, rows):
    """Two independent shared panels, once per distinct policy and ledger law."""
    ids = sorted(set(ids))
    panels = []
    pnl = np.zeros(len(ids))
    with decoder.ResearchLedger() as ledger:
        for role in ("truth-A", "truth-B"):
            keys = Stream(STUDY, track, context.origin_id, replay, role).keys(rows)
            batch = ledger.buy(evaluator, context, ids, keys)
            panels.append([sample(batch, i) for i in range(len(ids))])
            pnl += .5 * batch.aux_metrics["mean_pnl_bp"]
        risks = {}
        for idx, (a, wa), (d, wd) in zip(ids, *panels):
            risks[idx] = panel_risk(a, d, weights_a=wa, weights_b=wd)
        log = {str(i): dict(**asdict(risks[i]), mean_pnl_bp=float(p)) for i, p in zip(ids, pnl)}
    return risks, log, ledger.calls


def _jobs(supports, caps, setup, cpu, persistent, frozen_sign, historical_enumeration):
    """Key each comparable deployment separately. Reuse the same two buyers."""
    jobs, g1, curve = {}, {}, {}
    support = supports["primary"]
    for budget in BUDGETS:
        primary = f"primary/{budget}"
        cap = caps[budget] - setup
        jobs[primary] = SIVARRace(support), budget, None
        jobs["timed_"+primary] = SIVARRace(support), budget, cap
        for h in b.HORIZONS:
            access = "delayed" if h == inf else f"advance_H{h}"
            price = b.direct_budget(budget, h)
            rules = _roster()
            if h == H0:
                rules["persistent"] = persistent[budget, "calls"]
            for name, rule in rules.items():
                key = f"{access}/{budget}/{name}"
                jobs[key] = rule, (0 if name == "nominal" else price), None
                curve[f"H{h}/{budget}/{name}"] = primary, key
                if h in GATES:
                    g1[key] = primary, key
            if h not in GATES:
                continue
            rules["batched"] = b.TimedBatchedSAA()
            rules["hist_enum"] = historical_enumeration()
            if h == H0:
                rules["persistent"] = persistent[budget, "clock"]
            for name, rule in rules.items():
                key = f"timed_{access}/{budget}/{name}"
                if name not in ("nominal", *HEDGING_TIMED_EXTRA):
                    rule = b.TimedDirect(rule, price)
                jobs[key] = rule, sys.maxsize, cap + cpu/h
                g1[key] = "timed_"+primary, key

    mechanisms = {k: SIVARRace(supports[k]) for k in
                  ("random", "mean", "signed", "multitask", "unnormalized", "log_variance",
                   "joint_mean_var", *(name for name in supports if name.startswith("depth_")))}
    mechanisms.update(cold_var_only=b.ColdVarianceOnlyScreenDuel(),
                      frozen_sign=SIVARRace(support, frozen_sign=frozen_sign),
                      no_protection=SIVARRace(support, no_protection=True),
                      one_shot=b.StaticOneShotSurrogate(support),
                      duel96=b.SingleDuel96(support), mean_score=SIVARRace(support, q=0))
    for name, rule in mechanisms.items():
        jobs[name] = rule, 256, None
    g2 = {name: ("primary/256", name) for name in mechanisms}
    g2.update(cold=("primary/256", "delayed/256/cold"),
              challenger=("primary/256/nominee", "random/nominee"))
    return jobs, g1, g2, curve


def _origin(c, evaluator, variants, replay, track, result, caps, persistent):
    setup = c.policy_metadata.get("setup_seconds", 0.)
    supports = result["supports"]
    jobs, g1, g2, curve = _jobs(supports, caps, setup, result["archive_cpu_seconds"],
                                persistent, result["frozen_sign"], evaluator.historical_enumeration)
    actions, decisions, timeouts = {}, {}, {}
    order = Stream(STUDY, track, c.origin_id, replay, "method-order").generator()
    for key in order.permutation(list(jobs)).tolist():
        rule, budget, timeout = jobs[key]
        out = rule.run(c, evaluator, budget, replay_id=replay, study_id=STUDY,
                       track=track, timeout=timeout)
        actions[key] = out.policy_idx
        if key in ("primary/256", "random"):
            actions[key+"/nominee"] = (c.incumbent_idx if out.challenger_idx is None
                                       else out.challenger_idx)
        if key.startswith("timed_primary/"):
            timeouts[key.split("/")[1]] = (out.fallback or "").startswith("Timeout")
        record = asdict(out)
        if timeout is not None:
            record.update(allowance_seconds=timeout+setup, total_seconds=out.wall_seconds+setup)
        if budget == sys.maxsize:
            record["unused_calls"] = None
        decisions[key] = record

    # Use exactly the same CRNs. A stratum changes no policy or generator.
    # Permutation changes support only. Fee/maintenance shifts require new ledgers.
    by_law = {"base": set(actions.values())}
    stress_actions = {}
    for key, draw in result["battery"].items():
        if c.origin_id not in draw["eligible"]:
            continue
        budget, stress = key.split("/")
        law = stress if stress in variants else "base"
        if stress == "high_vol":
            action = actions["primary/"+budget]
            decisions["G3/"+key] = reused_decision(decisions, "primary/"+budget)
        else:
            support = supports["permuted" if stress == "permuted" else "primary"]
            out = SIVARRace(support).run(c, variants.get(law, evaluator), int(budget),
                                         replay_id=replay, track=track, study_id=STUDY)
            decisions["G3/"+key] = asdict(out)
            action = out.policy_idx
        stress_actions[key] = law, action
        by_law.setdefault(law, set()).update((action, c.incumbent_idx))

    risks, panels = {}, {}
    with decoder.ResearchLedger() as ledger:
        for law, actions_to_score in by_law.items():
            risks[law], panels[law], charged = _truth(
                c, variants.get(law, evaluator), actions_to_score, replay, track, result["truth_rows"])
            ledger.calls += charged

    def gain(left, right, law="base"):
        return paired_gains(risks[law][left], risks[law][right], identical=left == right)

    def compare(pairs):
        return {key: gain(actions[left], actions[right]) for key, (left, right) in pairs.items()}

    horizon_risks = {key: (risks["base"][actions[left]].within,
                           risks["base"][actions[right]].within)
                     for key, (left, right) in curve.items()}
    g3 = {}
    for key, (law, action) in stress_actions.items():
        inc = c.incumbent_idx
        minus, ordinary = gain(action, inc, law)
        net = panels[law][str(inc)]["mean_pnl_bp"] - panels[law][str(action)]["mean_pnl_bp"]
        g3[key] = dict(harm_bp=-minus, ordinary_harm_bp=-ordinary, net_return_harm_bp=net,
                       policy_idx=action, catastrophe=bool(
                           result["battery"][key]["drawn_origin"] == c.origin_id and -minus > 50))
    return dict(decisions=decisions, timeouts=timeouts, setup_seconds=setup,
                panel_risks=panels, truth_calls=ledger.calls,
                online_calls=sum(d["calls_charged"] for d in decisions.values()),
                g1=compare(g1), g2=compare(g2), horizon=compare(curve),
                horizon_risks=horizon_risks, g3=g3)


def _summarize(result):
    origins = result["origins"]
    rows = list(origins.values())
    for family in ("g1", "g2", "horizon"):
        pairs = {k: np.mean([r[family][k] for r in rows], axis=0)
                 for k in rows[0][family]}
        for i, field in enumerate(("gains", "ordinary")):
            result[f"{family}_{field}_bp"] = {k: float(pair[i]) for k, pair in pairs.items()}
    result["horizon_risks_bp"] = {
        k: np.mean([r["horizon_risks"][k] for r in rows], axis=0).tolist()
        for k in rows[0]["horizon_risks"]}
    result["timeouts"] = {str(budget): float(np.mean([r["timeouts"][str(budget)] for r in rows]))
                          for budget in BUDGETS}
    result["g3"] = {}
    for key, draw in result["battery"].items():
        cells = [origins[o]["g3"][key] for o in draw["eligible"]]
        summary = dict(origins=len(cells), catastrophe=any(c["catastrophe"] for c in cells))
        for field in ("harm_bp", "net_return_harm_bp"):
            summary[field] = float(np.mean([c[field] for c in cells])) if cells else None
        for field in ("harm_bp", "ordinary_harm_bp"):
            summary["worst_"+field] = max((c[field] for c in cells), default=None)
        result["g3"][key] = summary
    result["catastrophe"] = any(c["catastrophe"] for c in result["g3"].values())
    result["truth_calls"] = sum(r["truth_calls"] for r in rows)
    result["online_calls"] = sum(r["online_calls"] for r in rows)
    calendar = result["calendar"] = {}
    for origin, row in origins.items():
        year = calendar.setdefault(origin[:4], {})
        values = {f"{family.upper()}/{key}": pair[0] for family in ("g1", "g2")
                  for key, pair in row[family].items()}
        values.update({f"G3/{key}/{field}": cell[field] for key, cell in row["g3"].items()
                       for field in ("harm_bp", "net_return_harm_bp")})
        for label, value in values.items():
            cell = year.setdefault(label, [0., 0])
            cell[0] += value
            cell[1] += 1


def run_replay(replay, source_contexts, dev_contexts, evaluator: ReplayEvaluator, g0_report,
               *, depths=()):
    """Buy a single archive and evaluate the fixed chronological portfolio."""
    source, targets = tuple(source_contexts), tuple(dev_contexts)
    manifest = g0_report["manifest"]
    mini = manifest["data"]["synthetic"]
    if mini != evaluator.synthetic or (not mini and not (
            g0_report["passed"] and g0_report["eligible_for_dev"])):
        raise PermissionError("unqualified G0 or incompatible track")
    if len(source) != 24 or not targets or (not mini and len(targets) != 28):
        raise ValueError("expected 24 source and 28 real development origins")
    for group, split in ((source, "source"), (targets, "dev")):
        if any(c.split != split for c in group):
            raise PermissionError("only source and development contexts permitted")
        if [c.origin_id for c in group] != sorted({c.origin_id for c in group}):
            raise ValueError("replay needs unique chronological origins")
        if any(c.feature_names != source[0].feature_names for c in group):
            raise ValueError("feature dictionary changed")
    if evaluator.replay != replay:
        raise ValueError("inconsistent replay keys")
    track = evaluator.track
    caps = {b: manifest["clock"][str(b)]["cap_seconds"] for b in BUDGETS}
    if not all(np.isfinite(v) and v > 0 for v in caps.values()):
        raise ValueError("expected positive source canary caps")
    battery, vols = _battery(targets, evaluator, g0_report["summary"]["trailing_vol_q75"],
                             replay, track)
    archive = _archive(source, evaluator, replay, track, manifest["support_permutation"], depths)
    result = dict(replay_id=replay, track=track, synthetic=mini, origins={}, battery=battery,
                  clock_caps={str(b): cap for b, cap in caps.items()},
                  hardware=hardware_metadata(), research_setup="measured per replay",
                  trailing_vol=vols, truth_rows=16 if mini else 4096, **archive)
    variants = {k: evaluator.stressed(k) for k in ("double_cost", "maint_25")}
    for i, c in enumerate(targets):
        if i % H0 == 0:
            persistent = {(budget, mode): b.PersistentDirect()
                          for budget in BUDGETS for mode in ("calls", "clock")}
        result["origins"][c.origin_id] = _origin(
            c, evaluator, variants, replay, track, result, caps, persistent)
    _summarize(result)
    return result
