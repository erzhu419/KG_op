"""Study 2 release contracts on deterministic miniature development tapes only."""

import json
import struct
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import ceil, fsum
from shutil import copytree
from statistics import median, variance

import numpy as np
import pytest

from shared_rule_simopt.experiments import study2_cluster as cluster
from shared_rule_simopt.experiments import study2_inference as inference
from shared_rule_simopt.experiments import study2_runner as runner
from shared_rule_simopt.simulation import perishable_inventory_des as des
from shared_rule_simopt.simulation.des_bounds import PairedBounds, SupportViolationError
from shared_rule_simopt.simulation.des_rule_libraries import project_library
from shared_rule_simopt.simulation.inventory_contexts import (
    development_contexts, fast_control, intervention,
)

OPT = "P5-S2-dev-opt-v1"
EVAL = "P5-S2-dev-eval-v1"
SITES = ("dev_network_03", "dev_network_18")
ZERO_COST = {"IncumbentOnly", "AlwaysChange", "BestDevRule", "B0", "B1", "B2", "B3"}
REFERENCE_ARMS = ZERO_COST | {
    "FitOnly", "SharedRule-Inspect-Certified", "SharedRule-Inspect-Certified-Ungated",
    "SharedRule-Inspect-Certified-OrigBound", "SharedRule-Inspect-EB-CS",
    "SharedRule-Inspect-EB-CS-Ungated", "SharedRule-Inspect-VA",
    "BestDevRule-Inspect-Certified", "BestDevRule-Inspect-EB-CS", "BestDevRule-Inspect-VA",
    "SimultaneousReuse-Certified", "DirectLocal-Betting", "DirectLocal-Betting-DevFallback",
    "DirectLocal-VA", "DirectLocal-VA-DevFallback", "PooledPlusLocalOverride-DES",
    "ContextualRS-DES",
}


@pytest.fixture(scope="module", autouse=True)
def development_only():
    allowed = {c.network for c in (*development_contexts(), fast_control())}
    paired_block = des.paired_block

    def checked(net, *args, **kwargs):
        if net not in allowed:
            pytest.fail("A non-development network reached the paired simulator")
        return paired_block(net, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(des, "paired_block", checked)
        yield


def _bank(path, namespace=OPT):
    return runner.PrefixBank(path, runner.Study2SeedChannel(namespace), inspect_cap=32, n_eval=16)


def _mini_worker(directory, stage, end):
    return cluster.main([
        "worker", "--stage", stage, "--output-dir", str(directory),
        "--start", "0", "--end", str(end), "--workers", "1", "--allow-local-test", "--mini",
    ])


@pytest.fixture(scope="module")
def miniature(tmp_path_factory):
    directory = tmp_path_factory.mktemp("study2")
    for stage, end in (("dev-opt-sim", 2), ("dev-eval-sim", 2), ("dev-tune", 1)):
        assert _mini_worker(directory, stage, end) == 0
    return directory


def _freeze(directory):
    return runner.verify_freeze(directory / "study2_dev_freeze_manifest.json")


def test_distinct_uint32_seed_words_and_private_randomness():
    opt, evaluation = map(runner.Study2SeedChannel, (OPT, EVAL))
    keys = [k for k in product(range(4), SITES, "BEP", ("fit", "inspect"), range(32))
            if k[1:3] != (SITES[1], "P")]
    words = [opt.seed(*key) for key in keys]
    fields = (OPT, "opt", *keys[0])
    payload = b"".join(len(v).to_bytes(8, "big") + v for v in (str(x).encode() for x in fields))
    assert words[0] == struct.unpack(">4I", sha256(payload).digest()[:16])
    other = runner.Study2SeedChannel(OPT)
    assert words == [other.seed(*key) for key in keys]
    words += [evaluation.seed(None, site, arm, "eval", visit)
              for site, arm, visit in product(SITES, "BEP", range(16))]
    assert len(words) == len(set(words))
    for seed in words:
        assert type(seed) is tuple and len(seed) == 4
        assert all(type(w) is int and 0 <= w < 2**32 for w in seed)
    raw = runner.private_rng(OPT, 2, "FitOnly").bytes(32)
    assert raw == runner.private_rng(OPT, 2, "FitOnly").bytes(32)
    assert raw != runner.private_rng(OPT, 2, "Other").bytes(32)
    assert raw != runner.private_rng(OPT, 1, "FitOnly").bytes(32)
    with pytest.raises(ValueError):
        evaluation.seed(0, SITES[0], "B", "eval", 0)
    with pytest.raises(ValueError):
        opt.seed(None, SITES[0], "B", "fit", 0)


def test_namespaces_fail_before_any_outcome_access(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("An invalid request reached the DES")

    monkeypatch.setattr(des, "paired_block", forbidden)
    for namespace, root in ((OPT, 0), (EVAL, None)):
        for invalid in ("confirm_network_01", "dev_network_33", "../dev_network_01"):
            with pytest.raises(ValueError):
                _bank(tmp_path, namespace).build(invalid, "B", root)
    with pytest.raises(ValueError):
        runner.Study2SeedChannel("P5-S2-dev-opt-v2")
    fake = tmp_path / "malformed.json"
    fake.write_text("{}")
    for stream, manifest in (("opt", "freeze_manifest"), ("eval", "decision_manifest")):
        namespace = f"P5-S2-confirm-{stream}-v1"
        unlock = {f"unlock_confirm_{stream}": True}
        for options in ({}, unlock, {manifest: fake}, {**unlock, manifest: fake}):
            with pytest.raises((ValueError, FileNotFoundError)):
                runner.Study2SeedChannel(namespace, **options)


@pytest.mark.parametrize(("stage", "count"), [("dev-eval-sim", 96), ("dev-opt-sim", 80)])
def test_default_shards_are_disjoint(stage, count, capsys):
    assert cluster.main(["list-items", "--stage", stage]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["count"] == count
    assert len({json.dumps(item, sort_keys=True) for item in result["items"]}) == count


def test_two_root_chunks_and_production_contract(capsys):
    assert cluster.main(["list-items", "--stage", "dev-opt-sim", "--root-chunks", "2"]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert listing["count"] == 160
    sites = {}
    for item in listing["items"]:
        sites.setdefault((item["network"], item["code"]), []).append((item["start"], item["end"]))
    assert len(sites) == 80
    assert all(chunks == [(0, 32), (32, 64)] for chunks in sites.values())
    design = runner.Design()
    assert tuple(map(len, design.folds)) == (16, 16)
    assert len({s.key for s in design.scenarios}) == 54
    for s in design.scenarios:
        assert {"FitOnly", runner.VA, runner.CONTEXTUAL} <= set(runner.method_names(s))
    assert runner.Scenario(price_scale=10).key != runner.PRIMARY


def test_local_worker_limits_and_failed_shard_recovery(tmp_path, miniature, monkeypatch):
    monkeypatch.setattr(cluster.socket, "gethostname", lambda: "login")
    common = ["worker", "--stage", "dev-tune", "--start", "0", "--end", "1",
              "--output-dir", str(tmp_path)]
    for options in ([], ["--allow-local-test"], ["--mini"]):
        with pytest.raises(SystemExit):
            cluster.main(common + ["--workers", "1", *options])
    with pytest.raises(SystemExit):
        cluster.main(common + ["--workers", "2", "--allow-local-test", "--mini"])
    assert not (tmp_path / "shards").exists()
    with pytest.raises(SystemExit):
        _mini_worker(tmp_path, "dev-tune", 1)
    shard = tmp_path / "shards" / "shard_dev-tune_0_1.json"
    assert json.loads(shard.read_bytes())["status"] == "failed"
    assert not (tmp_path / runner.FREEZE_FILE).exists()
    for folder in ("prefixes", "tuning"):
        copytree(miniature / folder, tmp_path / folder)
    assert _mini_worker(tmp_path, "dev-tune", 1) == 0
    report = json.loads(shard.read_bytes())
    assert report["status"] == "complete" and report["completed"] == [0]
    assert report["published_digest"] == _freeze(miniature)["dev_freeze_digest"]


def test_deployment_revision_fallback(tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("No git checkout")

    marker = tmp_path / "DEPLOYED_COMMIT.txt"
    monkeypatch.setattr(runner, "PACKAGE", tmp_path / "src" / "shared_rule_simopt")
    monkeypatch.setattr(runner.subprocess, "check_output", unavailable)
    marker.write_text("a" * 40 + "\n")
    assert runner.commit_sha.__wrapped__() == "a" * 40
    marker.write_text("invalid revision")
    with pytest.raises(ValueError):
        runner.commit_sha.__wrapped__()


@pytest.mark.parametrize("stage", [
    "confirm-opt-sim", "confirm-opt-run", "confirm-eval-sim", "confirm-analyze",
])
def test_cli_holds_confirmation_without_explicit_release(stage):
    with pytest.raises(SystemExit) as error:
        cluster.main(["list-items", "--stage", stage])
    assert error.value.code != 0


def test_seed_collision_stops_before_simulation(tmp_path, monkeypatch):
    bank = _bank(tmp_path)
    monkeypatch.setattr(bank.channel, "seed", lambda *args: (1, 2, 3, 4))
    with pytest.raises(ValueError, match="collision"):
        bank.build(SITES[0], "B", 0)


def test_support_failure_never_publishes_a_prefix(tmp_path, monkeypatch):
    bank = _bank(tmp_path)
    key = (fast_control().instance_id, "B", 0)
    paired_block = des.paired_block
    calls = 0

    def corrupt_second(*args, **kwargs):
        nonlocal calls
        pair = paired_block(*args, **kwargs)
        calls += 1
        if calls == 2:
            return replace(pair, keep=replace(pair.keep, centered_cost=Fraction(10**12)))
        return pair

    monkeypatch.setattr(des, "paired_block", corrupt_second)
    with pytest.raises(SupportViolationError):
        bank.build(*key)
    assert calls == 2
    assert not bank.paths(*key)[1].exists()


def test_paired_identity_and_free_opt_tie(tmp_path):
    key = (SITES[1], "P")
    opt = _bank(tmp_path).build(*key, 0)
    assert not opt.fit and not opt.inspect
    assert opt.header["structural_tie"] and opt.header["physical_blocks"] == 0
    evaluation = _bank(tmp_path, EVAL).build(*key)
    assert len(evaluation.pairs) == 16 and all(k == c for k, c in evaluation.pairs)
    assert evaluation.D == (0,) * 16
    with pytest.raises(ValueError):
        runner.Study2SeedChannel(OPT).seed(0, *key, "fit", 0)


def test_priority_ties_are_included_but_never_inspected(miniature, tmp_path):
    prefs = tuple(_bank(tmp_path).build(site, "P", 0) for site in SITES)
    config = dict(_freeze(miniature)["configs"][runner.PRIMARY], best_rule="P1")
    scenario = runner.Scenario(intervention="P", batch_size=1)
    rows = runner.replay(prefs, scenario, config)
    assert set(rows) >= {"P0", "P1", "P2", "P3"}
    assert rows["AlwaysChange"]["actions"] == (1, 0)
    assert Fraction(rows["SharedRule-Inspect-Certified"]["alpha_j"]) == Fraction(1, 20)
    for row in rows.values():
        assert row["actions"][1] == row["paid_blocks"][1] == 0
        assert row["stopping_reasons"][1] == "STRUCTURAL_TIE"


def test_expedite_original_and_effective_price_equivalence(miniature, tmp_path):
    p = _bank(tmp_path).build(SITES[0], "E", 0)
    config = dict(_freeze(miniature)["configs"][runner.PRIMARY], best_rule="E3")
    base = runner.Scenario("E", "original", 16, 365)
    alternate = replace(base, H_deploy=3650, price_scale=10.0)
    left, right = [runner.replay((p,), s, config) for s in (base, alternate)]
    assert {"E0", "E1", "E3"} <= left.keys() and "E2" not in left
    for name in left:
        assert left[name]["actions"] == right[name]["actions"]
        assert left[name]["paid_blocks"] == right[name]["paid_blocks"]
        assert right[name]["paid_cost"] == pytest.approx(10 * left[name]["paid_cost"])


def test_physical_prefix_matches_des_and_resume_never_redraws(miniature, monkeypatch):
    bank = _bank(miniature)
    channel = runner.Study2SeedChannel(OPT)
    key = (SITES[0], "B", 2)
    prefix = bank.load(*key)
    npz, header = bank.paths(*key)
    metadata = json.loads(header.read_bytes())
    assert metadata["npz_sha256"] == sha256(npz.read_bytes()).hexdigest()
    assert metadata["physical_blocks"] == 64 and metadata["physical_trajectories"] == 128
    assert len(prefix.fit) == len(prefix.inspect) == 32
    net = prefix.context.network
    assert Fraction(metadata["expected_b0"]) == prefix.b0 == net.expected_shortage_b0
    policies = intervention(prefix.context, "raise_safety_buffer")
    for phase, index in (("fit", 0), ("inspect", 32)):
        seed = channel.seed(2, SITES[0], "B", phase, 0)
        block = des.paired_block(net, *policies, block_seed=seed)
        prefix.bounds.check(block)
        prefix.original.check(block)
        assert prefix.pairs[index] == (block.keep.centered_cost, block.change.centered_cost)
        assert prefix.D[index] == block.paired_centered_contrast
        for action, result in (("keep", block.keep), ("change", block.change)):
            assert prefix.data["raw_" + action][index] == result.raw_cost

    def forbid(*args, **kwargs):
        pytest.fail("Resume or replay resimulated a physical block")

    monkeypatch.setattr(des, "paired_block", forbid)
    resumed = bank.build(*key)
    assert resumed.pairs == prefix.pairs and resumed.header == prefix.header
    np.testing.assert_array_equal(prefix.data["sim_cpu_s"], resumed.data["sim_cpu_s"])


def test_damaged_physical_bytes_and_header_are_rejected(tmp_path):
    bank = _bank(tmp_path)
    key = (fast_control().instance_id, "B", 0)
    bank.build(*key)
    npz, header = bank.paths(*key)
    data = npz.read_bytes()
    npz.write_bytes(data + b"tampered")
    with pytest.raises(ValueError):
        bank.load(*key)
    npz.write_bytes(data)
    header.write_text(json.dumps(dict(json.loads(header.read_bytes()), commit_sha="0" * 40)))
    with pytest.raises(ValueError):
        bank.load(*key)


def test_every_comparator_pays_for_its_exact_prefix(miniature):
    bank = _bank(miniature)
    scenario = runner.Scenario()
    config = _freeze(miniature)["configs"][runner.PRIMARY]
    prefixes = tuple(bank.load(site, "B", 0) for site in SITES)
    rows = runner.replay(prefixes, scenario, config)
    assert set(rows) == REFERENCE_ARMS
    reverse = runner.replay(prefixes, scenario, config, methods=reversed(rows))
    for method, record in rows.items():
        for key in ("actions", "paid_blocks", "stopping_reasons", "sim_cpu_seconds"):
            assert record[key] == reverse[method][key]
    fit_size = 4 * ceil(config["f"] / 4)
    rules = project_library([p.context for p in prefixes], "B", "S_dev")
    scores = {name: sum(a * sum(p.D[:fit_size]) for a, p in zip(actions, prefixes))
              for name, actions in rules.vectors.items()}
    best = rules.select(scores)
    assert rows["FitOnly"]["rule_id"] == best
    assert tuple(rows["FitOnly"]["actions"]) == rules.vectors[best]
    assert tuple(rows["BestDevRule"]["actions"]) == rules.vectors[config["best_rule"]]
    for name, row in rows.items():
        paid = tuple(row["paid_blocks"])
        assert len(paid) == 2 and all(0 <= n <= 64 and n % 4 == 0 for n in paid)
        assert tuple(row["physical_trajectories"]) == tuple(2 * n for n in paid)
        assert all(0 <= x < 4 for x in row["batch_overshoot"])
        assert len(row["stopping_reasons"]) == len(row["fallback_actions"]) == 2
        assert all(u >= 0 for u in row["unspent_allowance"])
        assert row["algo_cpu_seconds"] >= 0 and row["algo_wall_seconds"] >= 0
        times = []
        for j, p in enumerate(prefixes):
            f, n = row["fit_tape_blocks"][j], row["inspect_tape_blocks"][j]
            assert f + n == paid[j] and 0 <= f <= 32 and 0 <= n <= 32
            times.extend(p.data["sim_cpu_s"][:f])
            times.extend(p.data["sim_cpu_s"][32:32 + n])
        assert row["sim_cpu_seconds"] == pytest.approx(fsum(times), rel=1e-13)
        if name in ZERO_COST:
            assert paid == (0, 0)
        if name.startswith("SharedRule-Inspect") or name in ("FitOnly", "SimultaneousReuse-Certified"):
            assert tuple(row["fit_blocks"]) == (fit_size, fit_size)
        if name.startswith("BestDevRule-Inspect"):
            assert not any(row["fit_blocks"])
        if "-VA" in name:
            assert row["formal_fwer_guarantee"] is False
    assert Fraction(rows["SimultaneousReuse-Certified"]["alpha_j"]) == Fraction(1, 80)
    screened = rows["SharedRule-Inspect-Certified"]
    assert screened["actions"] == rows["FitOnly"]["actions"]
    assert screened["paid_blocks"] == rows["FitOnly"]["paid_blocks"]
    assert "B2" not in runner.method_names(runner.Scenario(library_set="original"))
    with pytest.raises(ValueError):
        runner.replay(tuple(_bank(miniature, EVAL).load(site, "B") for site in SITES),
                      scenario, config)
    with pytest.raises(ValueError):
        runner.replay((prefixes[0], bank.load(SITES[1], "B", 1)), scenario, config)


def test_balanced_rounding_tie_order_and_forced_contextual_pilot(miniature):
    config = dict(_freeze(miniature)["configs"][runner.PRIMARY], f=4,
                  contextual={"eps": "fixed", "pilot_batches": 1})
    prefixes = []
    for site in SITES:
        p = _bank(miniature).load(site, "B", 1)
        prefixes.append(replace(p, data=dict(p.data, c_change=p.data["c_keep"])))
    rows = runner.replay(prefixes, runner.Scenario(batch_size=16), config,
                         methods=["FitOnly", "ContextualRS-DES"])
    assert rows["FitOnly"]["rule_id"] == "B0"
    assert rows["FitOnly"]["paid_blocks"] == (16, 16)
    assert rows["ContextualRS-DES"]["purchases"][:2] == (0, 1)


def test_short_control_uses_separate_scale_and_prices(miniature, tmp_path):
    directory = copytree(miniature, tmp_path / "fast")
    report = runner.run_fast_control(directory, runner.Design(mini=True))
    site = fast_control().instance_id
    evaluation = _bank(directory, EVAL).load(site, "B")
    k_fast = float(sum(k + evaluation.b0 for k, _ in evaluation.pairs) / 16)
    assert report["K_fast"] == k_fast > 0 and report["H_meas"] == 8
    assert report["physical_ledger"]["physical_blocks"] == 16 + 4 * 64
    p = _bank(directory).load(site, "B", 2)
    assert p.context.network.horizon == 8 and p.bounds == p.original
    price = inference.reference_block_prices().c_j["fast_control"]
    for scale in (0.1, 1.0, 10.0):
        cell = report["sensitivity"][str(scale)]
        assert cell["F"] == 3650 / 8 and cell["block_price"] == pytest.approx(price * scale)
        for row in cell["methods"].values():
            assert row["mean_paid_cost"] == pytest.approx(price * scale * row["mean_paid_blocks"])
        cap = inference.inspection_cap(3650 / 8, price * scale, k_fast, 4)
        assert cell["inspection_cap"] == min(cap, 32)
    with pytest.raises(ValueError):
        runner.replay((p,), runner.Scenario(), dict(report["config"], K_fast=0))


def test_patch_accounting_keeps_unresolved_and_contradicted_deployments():
    # Tiny bounded fixtures force all three outcomes of the independent audit.
    # At b0=100 and centered keep=0 the keep-to-change gain is D - 1.
    bounds = PairedBounds((0, 0), (-8, 8), (-8, 8), (-9, 7), (-9, 7))
    changes = {("first", "B"): [-7] * 128, ("second", "B"): [-1] * 128}
    audit = inference.adjudicate_patches(
        {key: [0] * 128 for key in changes}, changes, 100, {key: bounds for key in changes},
    )
    good, bad, uncertain = ("first", "B", -1), ("first", "B", 1), ("second", "B", -1)
    cases = {0: [good, bad], 1: [uncertain], 2: [good], 3: []}
    summary = inference.summarize_patch_accounting(audit, cases)
    assert summary["root_patch_counts"] == {"SUPPORTED": 2, "CONTRADICTED": 1, "UNRESOLVED": 1}
    assert summary["unique_site_counts"] == dict.fromkeys(summary["root_patch_counts"], 1)
    assert summary["any_contradicted_by_root"] == {0: True, 1: False, 2: False, 3: False}
    assert summary["unresolved_fraction"] == 0.25


def test_fold_calibration_ranks_refit_and_precision(miniature):
    freeze = _freeze(miniature)
    assert freeze["folds"] == [[SITES[0]], [SITES[1]]]
    assert freeze["offline_ledger"]["physical_blocks"] == 544
    config = freeze["configs"][runner.PRIMARY]
    ranks = freeze["ranks"][runner.PRIMARY]
    assert ranks.keys() == {"f", "t", "direct_t", "pooled", "contextual"}
    for name, rows in ranks.items():
        assert [r["rank"] for r in rows] == list(range(1, len(rows) + 1))
        order = [(r["mean_cost"], r["paid_blocks"], r["id"]) for r in rows]
        assert order == sorted(order)
        assert all(len(r["folds"]) == 2 for r in rows)
        assert rows[0]["candidate"] == config[name]
    assert {r["candidate"] for r in ranks["f"]} == {4, 16, 32}
    assert {r["candidate"] for r in ranks["t"]} == {2, 3, 4}
    assert {r["candidate"] for r in ranks["direct_t"]} == {2, 3, 4}
    assert len(ranks["contextual"]) == 8
    for frac in (0, 0.25, 0.5, 1):
        candidates = [r["candidate"] for r in ranks["pooled"] if r["candidate"]["f_frac"] == frac]
        assert any(c.get("skip_override") for c in candidates)
        assert {(c.get("t_patch"), c.get("t_retain")) for c in candidates} >= {
            (2, 2), (3, 3), (4, 4), (3, 1.5), (4, 2),
        }
    tapes = [_bank(miniature, EVAL).load(site, "B") for site in SITES]
    projection = project_library([p.context for p in tapes], "B", "S_dev")
    scores = {rule: sum(a * sum(p.D) for a, p in zip(row, tapes))
              for rule, row in projection.vectors.items()}
    assert config["best_rule"] == projection.select(scores)
    assert min(config["v0"].values()) > 0 and min(config["noise"].values()) > 0
    # The only training network for each miniature validation tranche is
    # the opposite one. Unseen sizes must back off to this training pool.
    for train, p in zip(freeze["training"][runner.PRIMARY], reversed(tapes)):
        variances = [variance(-s * d - (k + p.b0) / 100 for d, (k, _) in zip(p.D, p.pairs))
                     for s in (-1, 1)]
        assert set(train["v0"].values()) == {float(median(variances))}
        assert set(train["noise"].values()) == {float(variance(p.D)) or 1.0}
    precision = freeze["precision"]
    family = set(inference.PRIMARY_COMPARATORS)
    assert len(precision["folds"]) == 2 and all(set(f) == family for f in precision["folds"])
    for p, fold in zip(tapes, precision["folds"]):
        for row in fold.values():
            assert len(row["grid"]) == 9
            target = .001 * (3650 / 56) * inference.K_SIZE[p.context.scale]
            assert row["target"] == pytest.approx(target)
    assert set(precision["passed"]) == family
    assert precision["feasible"] == all(precision["passed"].values())
    assert freeze["R_opt"] in inference.ROOT_GRID
    assert freeze["N_eval"] in inference.EVALUATION_GRID


def test_joint_precision_failure_is_explicit(miniature):
    folds = _freeze(miniature)["precision"]["folds"]
    # Force one comparison on just one fold to exhaust both count grids.
    for point in folds[1]["FitOnly"]["grid"]:
        point.update(meets_target=False, half_width=2 * point["target"])
    plan = runner.precision_plan(folds)
    assert not plan["feasible"] and not plan["passed"]["FitOnly"]
    assert plan["descriptive_only"] and plan["smallest_feasible"] is None
    assert (plan["R_opt"], plan["N_eval"]) == (256, 16_384)


def test_miniature_and_tampered_freezes_cannot_unlock(miniature, tmp_path):
    frozen = miniature / "study2_dev_freeze_manifest.json"
    with pytest.raises(ValueError):
        runner.Study2SeedChannel("P5-S2-confirm-opt-v1", unlock_confirm_opt=True,
                                 freeze_manifest=frozen)
    data = _freeze(miniature)
    public = data["confirmation_catalog"]["projections"]
    for code, count in (("B", 32), ("E", 32), ("P", 16)):
        for library in ("original", "dev"):
            projection = public[code][library]
            assert sum(projection["eligibility_mask"]) == count
            assert sum(map(Fraction, projection["mixture_weights"].values())) == 1
            assert all(len(row) == 32 for row in projection["vectors"].values())
    data["configs"][runner.PRIMARY]["t"] += 1
    stale = tmp_path / frozen.name
    stale.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        runner.verify_freeze(stale)
    # Even a consistent checksum cannot make a nonwinning tune deployable.
    del data["dev_freeze_digest"]
    stale.write_text(json.dumps(dict(data, dev_freeze_digest=runner.digest(data))))
    with pytest.raises(ValueError):
        runner.verify_freeze(stale)


def test_blind_scoring_reports_and_manifest_verification(miniature, tmp_path, monkeypatch):
    directory = copytree(miniature, tmp_path / "scoring")
    decision = directory / "decision_manifest.json"
    load = runner.PrefixBank.load

    def guarded_load(bank, *args, **kwargs):
        if bank.channel.stream == "eval":
            assert decision.is_file(), "Scoring opened before the decision seal"
        return load(bank, *args, **kwargs)

    monkeypatch.setattr(runner.PrefixBank, "load", guarded_load)
    report = runner.run_dev_audit(directory, reps=200)
    locked = runner.verify_decision(decision)
    assert report["decision_digest"] == locked["decision_digest"]
    assert report["primary"]["combined_claim_supported"] is False
    contrasts = report["primary"]["contrasts"]
    assert set(contrasts) == set(inference.PRIMARY_COMPARATORS)
    summary = report["cells"][runner.PRIMARY]
    methods = summary["methods"]
    assert set(methods) == REFERENCE_ARMS
    assert summary["roots"] == 4 and summary["F"] == 3650 / 56
    tapes = [_bank(directory, EVAL).load(site, "B") for site in SITES]
    incumbent = sum(sum(k + p.b0 for k, _ in p.pairs) / 16 for p in tapes)
    assert methods["IncumbentOnly"]["mean_total_cost"] == pytest.approx(float(incumbent) * summary["F"])
    for key, row in contrasts.items():
        comparator = runner.BEST_VA if key == "BestDevRule+VA" else key
        diff = methods[runner.VA]["mean_total_cost"] - methods[comparator]["mean_total_cost"]
        assert row["delta_hat"] == pytest.approx(diff, abs=1e-7)
        assert methods[comparator]["nominal_VA_minus_method_ci"] == pytest.approx(
            row["nominal_ci"], abs=1e-7)
        assert row["reps"] == 200 and tuple(row["evaluation_counts"]) == (16, 16)
        assert row["statistical_status"] == "approximate_crossed_paired_bootstrap"
    assert len(report["adjudications"]) == 4
    for audit in report["adjudications"].values():
        assert audit["interval_alpha"] == pytest.approx(.05 / 160)
        assert "eb_interval" in audit and "hoeffding_interval" in audit
    provenance = json.loads((directory / "study2_provenance_manifest.json").read_bytes())
    assert provenance["decision_digest"] == locked["decision_digest"]
    for filename in ("study2_dev_report.json", "study2_dev_report.md"):
        assert provenance["archive_sha256"][filename] == sha256((directory / filename).read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        runner.Study2SeedChannel("P5-S2-confirm-eval-v1", unlock_confirm_eval=True,
                                 decision_manifest=decision)
    row_path = next(runner.decision_paths(directory, _freeze(directory)))
    raw = row_path.read_bytes()
    row = json.loads(raw)
    row["methods"][runner.VA]["actions"][0] ^= 1
    row_path.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        runner.verify_decision(decision)
    row_path.write_bytes(raw)
    seed_index = directory / "decisions" / "opt_seeds.bin"
    raw = seed_index.read_bytes()
    seed_index.write_bytes(raw[:-16])
    with pytest.raises(ValueError):
        runner.verify_decision(decision)
    seed_index.write_bytes(raw)
    decision.write_text(json.dumps(dict(locked, decision_digest="0" * 64)))
    with pytest.raises(ValueError):
        runner.verify_decision(decision)
