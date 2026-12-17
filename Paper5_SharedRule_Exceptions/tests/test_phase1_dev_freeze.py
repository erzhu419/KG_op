"""Development freeze verification uses exact candidate reports and no world draws."""

import json

import pytest

from shared_rule_simopt.experiments import study1_cluster as cluster
from shared_rule_simopt.experiments import study1_runner as runner


def _reseal(saved):
    saved["id"] = runner._digest([saved["key"], saved["configs"], saved["reports"]])


def test_freeze_digest_and_manifest_require_all_owners(
    tmp_path, monkeypatch, capsys, synthetic_tuning
):
    monkeypatch.setattr(runner, "_tune", synthetic_tuning)
    monkeypatch.setattr(runner, "generate_world", lambda *_: pytest.fail("Unexpected world"))
    hashes = runner._provenance(runner._optional_solvers())["hashes"]
    owners = {}
    for owner, source in cluster._dev_sources().items():
        _, owners[owner] = runner._configuration(source[0], "dev", tmp_path, hashes)
    args = ["verify-dev", "--tuning-dir", str(tmp_path), "--write-manifest"]
    expected = runner._digest([sorted(owners.items()), runner.CELL_DIGEST, hashes])
    default = tmp_path / "dev_freeze_manifest.json"
    custom = tmp_path / "archive" / "freeze.json"
    for target in (default, custom):
        assert cluster.main(args if target == default else [*args, str(target)]) == 0
        result = json.loads(capsys.readouterr().out)
        assert json.loads(target.read_bytes()) == result
        assert result["freeze_digest"] == expected and result["owner_ids"] == owners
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
