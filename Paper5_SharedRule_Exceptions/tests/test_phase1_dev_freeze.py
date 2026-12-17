"""Development freeze verification uses exact candidate reports and no world draws."""

import json
from types import SimpleNamespace

import pytest

from shared_rule_simopt.experiments import study1_cluster as cluster
from shared_rule_simopt.experiments import study1_runner as runner


def _reseal(saved):
    saved["id"] = runner._digest([saved["key"], saved["configs"], saved["reports"]])


@pytest.fixture
def dev_selections(tmp_path, monkeypatch, synthetic_tuning):
    def forbid_draw(*args, **kwargs):
        pytest.fail("Unexpected seed channel or world")

    monkeypatch.setattr(runner, "_tune", synthetic_tuning)
    monkeypatch.setattr(runner, "SeedChannel", forbid_draw)
    monkeypatch.setattr(runner, "generate_world", forbid_draw)
    hashes = runner._provenance(runner._optional_solvers())["hashes"]
    owners = {}
    for owner, source in cluster._dev_sources().items():
        _, owners[owner] = runner._configuration(source[0], "dev", tmp_path, hashes)
    return hashes, owners


def test_freeze_digest_and_manifest_require_all_owners(tmp_path, capsys, dev_selections):
    hashes, owners = dev_selections
    args = ["verify-dev", "--tuning-dir", str(tmp_path), "--write-manifest"]
    expected = runner._digest([sorted(owners.items()), runner.CELL_DIGEST, hashes])
    default = tmp_path / "dev_freeze_manifest.json"
    custom = tmp_path / "archive" / "freeze.json"
    for target in (default, custom):
        assert cluster.main(args if target == default else [*args, str(target)]) == 0
        result = json.loads(capsys.readouterr().out)
        assert json.loads(target.read_bytes()) == result
        assert result["count"] == 43 and result["owners"] == result["owner_ids"] == owners
        assert result["freeze_digest"] == expected
        assert result["matrix_digest"] == runner.CELL_DIGEST and result["hashes"] == hashes

    path = tmp_path / "P5-001.tuning.json"
    saved = json.loads(path.read_bytes())
    saved["reports"]["BestDevFixed"]["cpu_seconds"] += 1
    runner._save(path, saved)
    with pytest.raises(ValueError, match="mismatched"):
        cluster.verify_dev(tmp_path)
    _reseal(saved)
    runner._save(path, saved)
    assert cluster.verify_dev(tmp_path)["freeze_digest"] != expected
    for field in ("configs", "reports"):
        saved[field] = {"BestDevFixed": saved[field]["BestDevFixed"]}
    _reseal(saved)
    runner._save(path, saved)
    with pytest.raises(ValueError, match="selectors"):
        cluster.verify_dev(tmp_path, write_manifest=True)
    assert json.loads(default.read_bytes())["freeze_digest"] == expected


def test_freeze_rejects_corrupt_or_resealed_manifest(tmp_path, dev_selections):
    hashes, owners = dev_selections
    freeze = cluster.verify_dev(tmp_path)
    path = tmp_path / "freeze.json"
    for field, value in (("count", 42), ("hashes", {}), ("matrix_digest", "0" * 64),
                         ("freeze_digest", "0" * 64), ("owner_ids", {})):
        runner._save(path, {**freeze, field: value})
        with pytest.raises(ValueError, match="freeze"):
            runner._read_freeze_manifest(path, hashes)
    owners["P5-002"] = owners.pop("P5-001")
    freeze.update(owners=owners, owner_ids=owners, freeze_digest=runner._freeze_digest(owners, hashes))
    runner._save(path, freeze)
    with pytest.raises(ValueError, match="freeze owners"):
        runner._read_freeze_manifest(path, hashes)


def test_eval_rejects_replaced_owner_before_seeds_or_dispatch(tmp_path, monkeypatch, dev_selections):
    output = tmp_path / "output"
    args = ["--unlock-eval", "--tuning-dir", str(tmp_path), "--output-dir", str(output)]
    batch = ["--mode", "eval", "--cell-ids", "P5-001", "P5-035", *args]
    shard = ["worker", "--stage", "eval", "--start", "112", "--end", "113",
             "--workers", "1", "--allow-local-test", *args]
    monkeypatch.setattr(cluster, "subprocess", SimpleNamespace(run=lambda *a, **kw: pytest.fail("Dispatch")))
    for main, command in ((runner.main, batch), (cluster.main, shard)):
        with pytest.raises(ValueError, match="freeze manifest"):
            main(command)

    freeze = cluster.verify_dev(tmp_path, write_manifest=True)
    path = tmp_path / "P5-035.tuning.json"
    saved = json.loads(path.read_bytes())
    report = saved["reports"]["BestDevFixed"]
    winner = "BestDevFixed(index=1)"
    report["candidates"][winner]["mean_risk"] = "0"
    report.update(winner=winner, tied_minima=1)
    saved["configs"]["BestDevFixed"]["index"] = 1
    _reseal(saved)
    runner._save(path, saved)
    # The alternative passes local verification, while the original manifest stays in place.
    assert saved["id"] != freeze["owners"]["P5-035"]
    assert cluster.verify_dev(tmp_path)["freeze_digest"] != freeze["freeze_digest"]
    for main, command in ((runner.main, batch), (cluster.main, shard)):
        with pytest.raises(ValueError, match="freeze mismatch for P5-035"):
            main(command)
    assert not output.exists()


def test_verified_eval_resume_and_worker_forwarding(tmp_path, monkeypatch, dev_selections):
    custom = tmp_path / "verified.json"
    freeze = cluster.verify_dev(tmp_path, write_manifest=custom)
    args = ["--unlock-eval", "--output-dir", str(tmp_path), "--roots-override", "1"]
    option = ["--freeze-manifest", str(custom)]
    # Resume a synthetic complete root. Even the positive path cannot open a seed channel.
    inputs = runner._provenance(runner._optional_solvers())
    for key in ("P5-113", "P5-117", "P5-150"):
        cell = next(c for c in runner.generate_study1_cells() if c["id"] == key)
        configs, token = runner._configuration(cell, "eval", tmp_path, inputs["hashes"])
        digest = freeze["freeze_digest"] if key == "P5-113" else None
        manifest = dict(inputs, cell=cell, configs=configs, tuning_id=token, mode="eval",
                        namespace=runner.EVAL_NAMESPACE, freeze_digest=digest)
        with (tmp_path / f"{key}.jsonl").open("wb") as ledger:
            runner._append_record(ledger, dict(run_id=runner._digest(manifest), root_id=0,
                                               status="complete", host="fixture", methods={}))
        command = ["--mode", "eval", "--cell-ids", key, *args]
        assert runner.main(command + (option if digest else [])) == 0
        row = json.loads((tmp_path / f"{key}.json").read_bytes())
        assert row["freeze_digest"] == digest and row["run_id"] == runner._digest(manifest)

    def launch(cmd, **kwargs):
        assert cmd[cmd.index("--freeze-manifest") + 1] == str(custom)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(cluster, "subprocess", SimpleNamespace(run=launch))
    assert cluster.main(["worker", "--stage", "eval", "--allow-local-test", "--workers", "1",
                         "--start", "112", "--end", "113", *args, *option]) == 0


@pytest.mark.parametrize("change", [
    "missing_cusum", "extra_config", "missing_report", "one_root", "missing_stratum",
    "short_grid", "extra_candidate", "wrong_config", "wrong_winner", "risk", "blocks",
    "lexicographic", "invalid_mean",
])
def test_reader_rejects_inconsistent_resealed_selection(tmp_path, synthetic_tuning, change):
    source = runner.tuning_cells(next(
        cell for cell in runner.generate_study1_cells() if cell["id"] == "P5-011"
    ))
    path, key = runner._tuning_target(source, tmp_path, {})
    configs, reports = synthetic_tuning(source, dry=False)
    saved = dict(key=key, configs=configs, reports=reports)
    fixed = reports["BestDevFixed"]
    candidates = fixed["candidates"]
    first, second = sorted(candidates)
    if change == "missing_cusum":
        del configs["TunedCUSUM"], reports["TunedCUSUM"]
    elif change == "extra_config":
        configs["Other"] = {}
    elif change == "missing_report":
        del reports["ContextualRS"]
    elif change == "one_root":
        fixed["roots"][0] = 1
    elif change == "missing_stratum":
        fixed["roots"].pop()
    elif change == "short_grid":
        del candidates[second]
    elif change == "extra_candidate":
        candidates["Other"] = candidates[second]
    elif change == "wrong_config":
        configs["BestDevFixed"]["index"] = 1
    elif change == "wrong_winner":
        fixed["winner"] = second
    elif change == "risk":
        candidates[first]["mean_risk"] = "100000000000000000001/100000000000000000000"
    elif change == "blocks":
        candidates[first]["mean_blocks"] = "1/64"
    elif change == "lexicographic":
        fixed["winner"] = second
        configs["BestDevFixed"]["index"] = 1
    elif change == "invalid_mean":
        candidates[second]["mean_risk"] = "1/0"
    _reseal(saved)
    runner._save(path, saved)
    with pytest.raises(ValueError):
        runner._configuration(source[1], "eval", tmp_path, {})
