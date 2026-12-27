"""Exploratory B1 falsification on expanding 1999–2010 hedging histories only.

One 20-task CRN archive per replay. Only prefix slices reach the fits. Online
decisions use the locked hedging menus and ledger, with no clock or promotion
hurdle. Truth panels are shared across decisions and all pre-duel nominees.
"""
from __future__ import annotations

from collections import Counter
from copy import copy
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import scipy

from metaprior_sivar.baselines import ColdFullFeatureScreenDuel, NominalSeededResidualRiskRace
from metaprior_sivar.decoder import ResearchLedger, SourceTask, standardized
from metaprior_sivar.metrics import PanelRisk, batch_risk, paired_gains, panel_risk, student_limits
from metaprior_sivar.protocol import ARCHIVE_CALLS, MENU_SIZE, freeze_permutation, permuted_support
from metaprior_sivar.sivar_race import Strategy, greedy_design, ordered_others, ridge_predict
from metaprior_sivar.streams import Stream

from . import data_custodian as data
from .adapter import TrackEvaluator
from .checkpoints import checkpoint, write_json
from .g0_audit import code_hashes, digest
from .whitebox_controls import empirical_cvar, projected_tracking_proxy


STUDY, TRACK = "p4v2-b1", "hedging"
PREFIXES = (8, 12, 16, 20)
BUDGET = 256
PRIMARY = "b1_resid_cvar"
SPARSE = (PRIMARY, "b1_centered_var", "b1_random_sup", "b1_proxy_only_sup", "b1_permuted_sup")
RESIDUAL = (*SPARSE, "b1_lowrank_public", "b1_full_cold_resid")
PAID_ARCHIVE = (PRIMARY, "b1_centered_var", "b1_permuted_sup", "hist_winner_transfer", "vg_" + PRIMARY)
DIRECT = {"delayed": BUDGET, **{f"advance_H{h}": BUDGET + ARCHIVE_CALLS // h for h in (64, 4)}}
BASE_COSTS = {
    **dict.fromkeys(RESIDUAL, BUDGET),
    "nominal": 0, "filtered_moment_proxy": 0, "hist_winner_transfer": BUDGET,
    **{f"{access}_{rule}": cost for access, cost in DIRECT.items() for rule in ("cold", "es25")},
}
GATED = (PRIMARY, "b1_random_sup", "b1_full_cold_resid", "delayed_es25", "delayed_cold",
         "advance_H64_es25", "advance_H4_cold")
ARMS = (*BASE_COSTS, *("vg_" + name for name in GATED))
ATTRIBUTION = ("b1_random_sup", "b1_proxy_only_sup", "b1_lowrank_public", "b1_full_cold_resid")
HURDLES = {
    "cleared_delayed_6p25": (6.25, ("delayed_es25", "delayed_cold", "vg_delayed_es25",
                                     "vg_delayed_cold")),
    "cleared_H64_5p00": (5., ("advance_H64_es25", "advance_H64_cold", "vg_advance_H64_es25")),
    "cleared_H4_5p00": (5., ("advance_H4_cold", "advance_H4_es25", "vg_advance_H4_cold")),
}
CONTRASTS = {
    PRIMARY: ("nominal", "filtered_moment_proxy", *ATTRIBUTION, "hist_winner_transfer",
              *(arm for _, controls in HURDLES.values() for arm in controls)),
    "vg_" + PRIMARY: tuple("vg_" + arm for arm in GATED if arm != PRIMARY),
}
SUMMARY = "b1_source_screen_summary.json"


def guard_source(origin):
    """The shared custodian admits development. This screen never does."""
    if hasattr(origin, "origin_id"):
        day, split = str(origin.origin_id), getattr(origin, "split", None)
    else:
        day, split = str(origin), "source"
    if split != "source" or not "1999" <= day[:4] <= "2010":
        raise PermissionError("B1 is restricted to 1999–2010 source origins")
    data.guard_origin(day)


def _guard_panel(panel):
    if (panel.metadata.get("end_year", 2010) > 2010
            or np.any(panel.dates >= np.datetime64("2011-01-01"))):
        raise PermissionError("B1 requires a panel ending in 2010 or earlier")


def _calendar(panel):
    _guard_panel(panel)
    origins = data.origins(panel, "source")
    for origin in origins:
        guard_source(origin)
    if len(origins) != 24 or any(a.index + data.SESSIONS > b.index - data.EMBARGO
                                 for a, b in zip(origins, origins[1:])):
        raise ValueError("Expected 24 ordered origins with completed forecast windows")
    return origins


def _check_contexts(contexts, ev=None):
    # Preflight the entire sequence, including its last item, before any purchase.
    if hasattr(ev, "_panel"):
        _guard_panel(ev._panel)
    for c in contexts:
        guard_source(c)
    if any(c.menu_size != MENU_SIZE or c.incumbent_idx != 0
           or c.feature_names != contexts[0].feature_names for c in contexts):
        raise ValueError("Expected the fixed hedging dictionary and incumbent")
    if any(a.origin_id >= b.origin_id for a, b in zip(contexts, contexts[1:])):
        raise ValueError("Source history must be strictly chronological")


def prepare_source(panel):
    origins = _calendar(panel)
    ev = TrackEvaluator(panel)
    source = tuple(ev.context(o) for o in origins)
    _check_contexts(source, ev)
    return ev, source


def buy_archive(train, ev, replay):
    """Buy 32 iid sites per origin with one independent CRN panel per half."""
    train = tuple(train)
    _check_contexts(train, ev)
    if not 1 <= len(train) <= PREFIXES[-1] or ev.replay != replay:
        raise ValueError("Invalid archive size or evaluator replay")
    tasks = []
    with ResearchLedger() as ledger:
        for c in train:
            gen = Stream(STUDY, TRACK, c.origin_id, replay, "archive-crn:8").generator()
            indices = gen.integers(MENU_SIZE, size=32)
            keys = gen.bit_generator.random_raw((2, 8))
            if np.unique(keys).size != 16:
                raise RuntimeError("Repeated archive scenario key")
            losses = np.vstack([ledger.buy(ev, c, sites, rows.tolist()).scalar_losses
                                for sites, rows in zip(indices.reshape(2, 16), keys)])
            key_hash = sha256(keys.astype("<u8", copy=False).tobytes()).hexdigest()
            tasks.append(SourceTask(c, indices, losses, STUDY, TRACK, replay, 8, key_hash))
    if ledger.calls != len(train) * 256:
        raise RuntimeError("Archive call mismatch")
    return tuple(tasks)


def archive_scores(archive):
    """Cross independent within-half projections, then average over tasks."""
    _check_contexts(tuple(task.context for task in archive))
    products = []
    for task in archive:
        phi = task.phi.reshape(2, 16, -1)
        phi -= phi.mean(axis=1, keepdims=True)
        resid = empirical_cvar(task.losses) - task.context.proxy_scores[task.indices]
        # Each column of the transposed array is one independent half.
        rc = standardized(resid.reshape(2, 16).T).T
        v = task.losses.var(axis=1, ddof=1).reshape(2, 16)
        mean = v.mean(axis=1, keepdims=True)
        vc = np.divide(v - mean, mean, out=np.zeros_like(v), where=mean > 0)
        z = np.einsum("hij,khi->khj", phi, np.stack((rc, vc))) / 16
        products.append(z[:, 0] * z[:, 1])
    return tuple(np.mean(products, axis=0))


def _top_four(scores):
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite decoder scores")
    return tuple(np.argsort(-scores, kind="stable")[:4].tolist())


def public_bases(train):
    """Outcome-free supports. The Gram matrix is that of the stacked menus."""
    _check_contexts(train)
    gram = np.zeros((len(train[0].feature_names),) * 2)
    squared = []
    for c in train:
        x = standardized(c.features)
        corr = x.T @ standardized(c.proxy_scores) / c.menu_size
        squared.append(corr**2)
        gram += x.T @ x
    # Right singular vectors in descending singular value order.
    lowrank = np.linalg.eigh(gram)[1][:, -1:-5:-1]
    return _top_four(np.mean(squared, axis=0)), lowrank


def historical_winner(archive):
    """Best recurring ID by mean within-half CVaR rank, with ID breaking ties.

    The uniform design rarely contains nominal. Compare ranks within shared
    scenarios and count each ID once per origin for recurrence. If no ID
    recurs across origins, use the same ranking among all observed challengers.
    """
    _check_contexts(tuple(task.context for task in archive))
    totals, counts, origins = np.zeros((3, MENU_SIZE))
    for task in archive:
        origins[np.unique(task.indices)] += 1
        for ids, risk in zip(task.indices.reshape(2, 16), empirical_cvar(task.losses).reshape(2, 16)):
            ranks = (risk[:, None] > risk).sum(axis=1)
            np.add.at(totals, ids, ranks)
            np.add.at(counts, ids, 1)
    origins[0] = 0
    eligible = np.flatnonzero(origins >= (2 if origins.max() >= 2 else 1))
    return int(eligible[np.argmin(totals[eligible] / counts[eligible])])


@dataclass(frozen=True)
class PrefixFit:
    m: int
    prefix_q75: float
    supports: dict[str, tuple[int, ...]]
    lowrank: np.ndarray
    hist_idx: int


def fit_prefix(train, archive, ev, replay):
    """Accept only an aligned training slice, never the forward target block."""
    _check_contexts(train, ev)
    _check_contexts(tuple(task.context for task in archive))
    m = len(train)
    if (m not in PREFIXES or len(archive) != m or ev.replay != replay
            or [c.origin_id for c in train] != [o.origin_id for o in _calendar(ev._panel)[:m]]
            or any(a.context.origin_id != c.origin_id or a.replay_id != replay
                   or a.study_id != STUDY or a.track != TRACK or a.losses.shape != (32, 8)
                   for c, a in zip(train, archive))):
        raise ValueError("Mismatched training prefix and CRN archive")
    cutoff = float(np.quantile([ev.trailing_vol(c) for c in train], .75))
    proxy, lowrank = public_bases(train)
    residual, variance = archive_scores(archive)
    primary = _top_four(residual)
    names = train[0].feature_names
    rng = Stream(STUDY, TRACK, f"block-{m}", replay, "random-sup").generator()
    supports = {
        PRIMARY: primary, "b1_centered_var": _top_four(variance),
        "b1_proxy_only_sup": proxy,
        "b1_random_sup": tuple(rng.choice(len(names), 4, replace=False).tolist()),
        "b1_permuted_sup": permuted_support(freeze_permutation(TRACK, names), TRACK, names, primary),
    }
    return PrefixFit(m, cutoff, supports, lowrank, historical_winner(archive))


class ResidCVaRRace(Strategy):
    """Proxy-anchored residual ridge with a zero-hurdle protected duel."""

    def __init__(self, basis_spec, *, penalty=.25):
        self.basis_spec, self.penalty = basis_spec, penalty

    def select(self, ledger):
        c, inc = ledger.context, ledger.inc
        _check_contexts((c,), ledger.evaluator)
        if ledger.budget != BUDGET:
            raise ValueError("B1 uses exactly 256 calls")
        basis = self.basis_spec
        if isinstance(basis, np.ndarray):
            if basis.shape != (c.features.shape[1], 4):
                raise ValueError("Expected four public coordinates")
            v = standardized(standardized(c.features) @ basis)
        elif basis == "full":
            v = standardized(c.features)
        else:
            if len(set(basis)) != 4 or any(j < 0 or j >= c.features.shape[1] for j in basis):
                raise ValueError("Expected four distinct feature IDs")
            v = standardized(c.features[:, basis])
        design = np.column_stack((np.ones(c.menu_size), standardized(c.proxy_scores), v))
        sites = greedy_design(design, 16, [inc])
        batch = ledger.buy(sites, 4, "calibration")
        obs = batch_risk(batch) - c.proxy_scores[sites]
        score = c.proxy_scores + ridge_predict(v, sites, obs, penalty=self.penalty)
        return ledger.race(ordered_others(score, inc)[:2], 32, 64)


class _HistoryDuel(Strategy):
    def __init__(self, winner):
        self.winner = winner

    def select(self, ledger):
        _check_contexts((ledger.context,), ledger.evaluator)
        return ledger.race([self.winner], 0, 128)


def filtered_moment_proxy(c, ev):
    _check_contexts((c,), ev)
    past = data.filter_window(ev.window(c), vol_filter=data.VOL_FILTER)
    proxy = projected_tracking_proxy(past, ev.baskets)
    return int(np.argmin(proxy.score(c.policy_metadata["policies"])))


def _decide(name, c, ev, fit):
    _check_contexts((c,), ev)
    budget = BASE_COSTS[name]
    if not budget:
        idx = 0 if name == "nominal" else filtered_moment_proxy(c, ev)
        return dict(policy_idx=idx, challenger_idx=None, calls_charged=0)
    if name in RESIDUAL:
        if name == "b1_lowrank_public":
            basis = fit.lowrank
        elif name == "b1_full_cold_resid":
            basis = "full"
        else:
            basis = fit.supports[name]
        rule = ResidCVaRRace(basis)
    elif name == "hist_winner_transfer":
        rule = _HistoryDuel(fit.hist_idx)
    elif name.endswith("_cold"):
        rule = ColdFullFeatureScreenDuel()
    else:
        rule = NominalSeededResidualRiskRace(.25, "es")
    result = rule.run(c, ev, budget, replay_id=ev.replay, study_id=STUDY, track=TRACK)
    if result.fallback or result.calls_charged != budget or result.challenger_idx is None:
        raise RuntimeError(f"Incomplete {name} race at {c.origin_id}: {result.fallback}")
    return dict(policy_idx=result.policy_idx, challenger_idx=result.challenger_idx,
                calls_charged=result.calls_charged)


def _truth(c, ev, decisions, rows):
    _check_contexts((c,), ev)
    ids = sorted({idx for d in decisions.values() for idx in (d["policy_idx"], d["challenger_idx"])
                  if idx is not None})
    panels = []
    pnl = np.zeros(len(ids))
    with ResearchLedger() as ledger:
        for role in ("truth-A", "truth-B"):
            keys = Stream(STUDY, TRACK, c.origin_id, ev.replay, role).keys(rows)
            batch = ledger.buy(ev, c, ids, keys)
            panels.append(batch.scalar_losses)
            pnl += .5 * batch.aux_metrics["mean_pnl_bp"]
    risks = {str(idx): dict(**asdict(panel_risk(a, b)), mean_pnl_bp=float(p))
             for idx, a, b, p in zip(ids, *panels, pnl)}
    return risks, ledger.calls


def evaluate_origin(c, ev, fit):
    _check_contexts((c,), ev)
    if fit.m not in PREFIXES or c.origin_id not in {
            o.origin_id for o in _calendar(ev._panel)[fit.m:fit.m+4]}:
        raise ValueError("Target is outside the next four source origins")
    vol = ev.trailing_vol(c)
    high = vol >= fit.prefix_q75
    order = Stream(STUDY, TRACK, c.origin_id, ev.replay, "method-order").generator()
    methods = order.permutation(ARMS).tolist()
    decisions, cache = {}, {}
    for name in methods:
        base = name.removeprefix("vg_")
        if name != base and not high:
            decisions[name] = dict(policy_idx=0, challenger_idx=None, calls_charged=0)
            continue
        if base not in cache:
            cache[base] = _decide(base, c, ev, fit)
        decisions[name] = cache[base]
    risks, calls = _truth(c, ev, decisions, 16 if ev.synthetic else 4096)
    return dict(prefix=fit.m, trailing_vol=vol, high_vol=high, method_order=methods,
                decisions=decisions, panel_risks=risks, truth_calls=calls,
                online_calls=sum(d["calls_charged"] for d in cache.values()))


def run_replay(source, evaluator, replay):
    """Use one adapter replay salt for archive, online and independent truth streams."""
    _check_contexts(source, evaluator)
    if [c.origin_id for c in source] != [o.origin_id for o in _calendar(evaluator._panel)]:
        raise ValueError("Expected the complete 24-origin source calendar")
    ev = copy(evaluator)
    ev.replay = replay
    archive = buy_archive(source[:PREFIXES[-1]], ev, replay)
    receipts = {a.context.origin_id: dict(indices=a.indices.tolist(),
                                          scenario_keys_sha256=a.scenario_keys_sha256,
                                          distinct_scenarios=16, calls=a.losses.size)
                for a in archive}
    blocks, origins = {}, {}
    for m in PREFIXES:
        fit = fit_prefix(source[:m], archive[:m], ev, replay)
        blocks[str(m)] = dict(prefix_q75=fit.prefix_q75, archive_calls=m * 256,
                              supports={k: list(v) for k, v in fit.supports.items()},
                              lowrank=fit.lowrank.tolist(),
                              hist_idx=fit.hist_idx)
        for c in source[m:m+4]:
            origins[c.origin_id] = evaluate_origin(c, ev, fit)
    return dict(replay=replay, synthetic=ev.synthetic, truth_rows=16 if ev.synthetic else 4096,
                archive=receipts, archive_calls=sum(a["calls"] for a in receipts.values()),
                blocks=blocks, origins=origins,
                online_calls=sum(o["online_calls"] for o in origins.values()),
                truth_calls=sum(o["truth_calls"] for o in origins.values()))


def _guard_record(record):
    for day in (*record["archive"], *record["origins"]):
        guard_source(day)


def _validate_replay(record, calendar, synthetic):
    """Fail closed on stale, incomplete or unscored decisions, including rejected nominees."""
    _guard_record(record)
    for day in calendar:
        guard_source(day)
    origins = record["origins"]
    if (record["synthetic"] != synthetic or record["truth_rows"] != (16 if synthetic else 4096)
            or sorted(record["archive"]) != calendar[:20] or record["archive_calls"] != 5120
            or sorted(origins) != calendar[8:] or set(record["blocks"]) != set(map(str, PREFIXES))):
        raise ValueError("Incompatible B1 calendar, archive or truth depth")
    for i, day in enumerate(calendar[8:]):
        row = origins[day]
        m = PREFIXES[i // 4]
        block = record["blocks"][str(m)]
        decisions, panel = row["decisions"], row["panel_risks"]
        if (row["prefix"] != m or block["archive_calls"] != m * 256
                or row["high_vol"] != (row["trailing_vol"] >= block["prefix_q75"])
                or set(decisions) != set(ARMS) or sorted(row["method_order"]) != sorted(ARMS)):
            raise ValueError("Incomplete roster or incorrect expanding block")
        ids = set()
        for name, d in decisions.items():
            base = name.removeprefix("vg_")
            active = name == base or row["high_vol"]
            budget = BASE_COSTS[base] if active else 0
            idx, nominee = d["policy_idx"], d["challenger_idx"]
            if (d["calls_charged"] != budget or not 0 <= idx < MENU_SIZE
                    or (budget and (nominee is None or not 0 < nominee < MENU_SIZE
                                    or idx not in (0, nominee)))
                    or (not budget and nominee is not None)
                    or (not budget and name != "filtered_moment_proxy" and idx != 0)
                    or (active and d != decisions[base])):
                raise ValueError(f"Invalid B1 decision or nominee for {day} {name}")
            ids.add(str(idx))
            if nominee is not None:
                ids.add(str(nominee))
        if (set(panel) != ids or row["truth_calls"] != 2 * record["truth_rows"] * len(ids)
                or row["online_calls"] != sum(BASE_COSTS.values())):
            raise ValueError("Incomplete nominee truth coverage or incorrect call counts")
    for key in ("truth_calls", "online_calls"):
        if record[key] != sum(row[key] for row in origins.values()):
            raise ValueError(f"Inconsistent replay {key}")


def _gains(row, left, right):
    panel = row["panel_risks"]

    def risk(idx):
        entry = panel[str(idx)]
        return PanelRisk(entry["within"], entry["crossed"], entry["disagreement"])

    a, b = (row["decisions"][name]["policy_idx"] for name in (left, right))
    return paired_gains(risk(a), risk(b), identical=a == b)


def _stats(values):
    # Each observation is one paired 16-origin calendar mean. An unresolved
    # Student limit (single or constant sample) is represented by JSON null.
    x = np.asarray(values, dtype=float)
    sd = float(x.std(ddof=1)) if len(x) > 1 else None
    lower = float(student_limits(x)[0]) if np.ptp(x) else None
    return dict(mean=float(x.mean()), sd=sd, lcl_97p5=lower)


def _contrasts(records):
    for record in records:
        _guard_record(record)
    result = {}
    for primary, controls in CONTRASTS.items():
        result[primary] = {}
        for control in controls:
            values = [np.mean([_gains(row, primary, control) for row in record["origins"].values()],
                              axis=0) for record in records]
            minus, ordinary = np.array(values).T
            result[primary][control] = dict(g_minus=_stats(minus), g_ord=_stats(ordinary))
    return result


def decisions_for(contrasts):
    """Mean-based source screen only. Gated B1 is a diagnostic, never a substitute."""
    gains = {arm: x["g_minus"]["mean"] for arm, x in contrasts[PRIMARY].items()}
    matched = all(gains[arm] > 0 for arm in ATTRIBUTION)
    return {flag: matched and all(gains[arm] > margin for arm in controls)
            for flag, (margin, controls) in HURDLES.items()}


def _arm_table(rows, name):
    def group(subset):
        if not subset:
            return None
        gains = np.mean([_gains(row, name, "nominal") for row in subset], axis=0)
        decisions = [row["decisions"][name] for row in subset]
        picks = [d["policy_idx"] for d in decisions]
        pnls = [r["panel_risks"][str(i)]["mean_pnl_bp"] for r, i in zip(subset, picks)]
        return dict(g_minus=float(gains[0]), g_ord=float(gains[1]), mean_pnl_bp=float(np.mean(pnls)),
                    average_calls=float(np.mean([d["calls_charged"] for d in decisions])),
                    incumbent_pick_rate=picks.count(0) / len(subset))

    return dict(all=group(rows), high_vol=group([r for r in rows if r["high_vol"]]),
                normal_vol=group([r for r in rows if not r["high_vol"]]))


def _nominees(rows, name):
    gains, promoted = [], 0
    for row in rows:
        d = row["decisions"][name]
        nominee = d["challenger_idx"]
        if nominee is not None:
            panel = row["panel_risks"]
            gains.append(panel["0"]["within"] - panel[str(nominee)]["within"])
            promoted += d["policy_idx"] == nominee
    expected = sum(not name.startswith("vg_") or r["high_vol"] for r in rows)
    return dict(expected=expected, scored=len(gains), coverage=len(gains) / expected if expected else None,
                mean_gain_bp=float(np.mean(gains)) if gains else None,
                promotion_rate=promoted / len(gains) if gains else None)


def _stability(blocks, names):
    result = {}
    for arm in SPARSE:
        selections = [frozenset(b["supports"][arm]) for b in blocks]
        counts = Counter(names[j] for support in selections for j in support)
        jaccard = [len(a & b) / len(a | b) for a, b in combinations(selections, 2)]
        result[arm] = dict(distinct_supports=len(set(selections)), feature_counts=dict(counts),
                           mean_pairwise_jaccard=float(np.mean(jaccard)) if jaccard else None)
    return result


def summarize(records, calendar, names, synthetic):
    """Aggregate complete whole-calendar replays in replay order."""
    for i, record in enumerate(records):
        _validate_replay(record, calendar, synthetic)
        if record["replay"] != i:
            raise ValueError("Expected consecutive paired replay IDs")
        if any(record["origins"][day]["trailing_vol"] != records[0]["origins"][day]["trailing_vol"]
               for day in calendar[8:]):
            raise ValueError("Trailing volatility differs across replays")
    first = records[0]
    high = [day for day in calendar[8:] if first["origins"][day]["high_vol"]]
    prefixes = {}
    for m in PREFIXES:
        blocks = [r["blocks"][str(m)] for r in records]
        block = blocks[0]
        if any(b["prefix_q75"] != block["prefix_q75"]
               or b["supports"]["b1_proxy_only_sup"] != block["supports"]["b1_proxy_only_sup"]
               or b["lowrank"] != block["lowrank"] for b in blocks):
            raise ValueError("Public prefix fit differs across replays")
        prefixes[str(m)] = dict(train=calendar[:m], targets=calendar[m:m+4],
                                prefix_q75=block["prefix_q75"], archive_calls=block["archive_calls"],
                                support_stability=_stability(blocks, names))
    rows = [r["origins"][day] for r in records for day in calendar[8:]]
    contrasts = _contrasts(records)
    nominees = {name: _nominees(rows, name) for name in ARMS
                if BASE_COSTS[name.removeprefix("vg_")]}
    coverage = sum(n["scored"] for n in nominees.values()) / sum(n["expected"] for n in nominees.values())
    costs = dict(full_offer_calls=ARCHIVE_CALLS, paid_archive_arms=PAID_ARCHIVE,
                 archive_calls_per_replay=first["archive_calls"],
                 distinct_archive_scenarios=sum(a["distinct_scenarios"] for a in first["archive"].values()),
                 advance_extra_calls={k: v - BUDGET for k, v in DIRECT.items() if k != "delayed"},
                 direct_budgets=DIRECT, online_calls_per_replay=first["online_calls"],
                 total_truth_calls=sum(r["truth_calls"] for r in records))
    return dict(study_id=STUDY, exploratory=True, synthetic=synthetic, replays=len(records),
                truth_rows=first["truth_rows"], source_origins=calendar, forward_origins=calendar[8:],
                feature_names=names, support_size=4, residual_ridge_penalty=.25, promotion_hurdle=0,
                high_vol_origins=high, normal_vol_origins=[d for d in calendar[8:] if d not in high],
                prefixes=prefixes, costs=costs, units="bp", arms={a: _arm_table(rows, a) for a in ARMS},
                nominee_quality=nominees, nominee_coverage=coverage, contrasts=contrasts,
                primary=PRIMARY, attribution_controls=ATTRIBUTION, hurdles=HURDLES,
                decision=decisions_for(contrasts))


def run_shard(output_dir, *, data_dir=None, synthetic=False, replays=None,
              num_shards=1, shard_index=0):
    """Resume locked per-replay purchases and publish only a complete summary."""
    if replays is None:
        replays = 4 if synthetic else 40
    if replays < 1 or not 0 <= shard_index < num_shards:
        raise ValueError("Expected a positive replay count and a valid zero-based shard")
    root = Path(output_dir).expanduser()

    def path(i):
        return root / f"replay-{i:02d}.json"

    # Reject mixed or out-of-custody checkpoints even on another shard, before
    # loading inputs or spending any new simulation calls.
    existing = {}
    for i in range(replays):
        if path(i).is_file():
            row = json.loads(path(i).read_text())
            _guard_record(row)
            if row["synthetic"] != synthetic or row["replay"] != i:
                raise ValueError(f"Incompatible B1 checkpoint {path(i)}")
            existing[i] = row

    panel = (data.synthetic_panel(end_year=2010) if synthetic
             else data.load_panel(data_dir, end_year=2010))
    ev, source = prepare_source(panel)
    if ev.synthetic != synthetic:
        raise ValueError("Source panel mode mismatch")
    calendar = [c.origin_id for c in source]
    run_id = digest([STUDY, synthetic, replays, calendar, ev.reference.digest,
                     sha256(panel.rows.tobytes()).hexdigest(), sha256(panel.dates.tobytes()).hexdigest(),
                     code_hashes(), np.__version__, scipy.__version__])

    def compute(i):
        result = run_replay(source, ev, i)
        _validate_replay(result, calendar, synthetic)
        return dict(run_id=run_id, **result, result_sha256=digest(result))

    def verify(i, row):
        _guard_record(row)
        signature = row.pop("result_sha256")
        if row.pop("run_id") != run_id or row["replay"] != i or signature != digest(row):
            raise ValueError(f"Incompatible B1 checkpoint {path(i)}")
        return row

    records = {i: verify(i, row) for i, row in existing.items()}
    for i in range(shard_index, replays, num_shards):
        if i not in records:
            records[i] = verify(i, checkpoint(path(i), lambda i=i: compute(i)))
    for i in range(replays):
        if i not in records and path(i).is_file():
            records[i] = verify(i, json.loads(path(i).read_text()))
    if len(records) < replays:
        return dict(completed=len(records), required=replays)
    report = summarize([records[i] for i in range(replays)], calendar, source[0].feature_names, synthetic)
    report.update(run_id=run_id, reference_sha256=ev.reference.digest)
    write_json(root / SUMMARY, report)
    return report
