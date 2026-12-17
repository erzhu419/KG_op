"""Deterministic Study 1 deployment, dispatch, and analysis contracts."""

from dataclasses import asdict
from fractions import Fraction as Q
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from scripts import sync_paper5_cluster as sync
from shared_rule_simopt.experiments import study1_analysis as analysis
from shared_rule_simopt.experiments import study1_cluster as cluster
from shared_rule_simopt.experiments import study1_prereg as prereg
from shared_rule_simopt.experiments import study1_provenance as provenance
from shared_rule_simopt.experiments import study1_runner as runner
from shared_rule_simopt.theory.certificates import exact_tilt_wald_risk, exact_v1_survivor_risk


CELLS = prereg.generate_study1_cells()


def test_cluster_targets_and_permutation(tmp_path, capsys):
    dev = cluster.unique_dev_cells()
    assert len(dev) == 43 and dev == tuple(sorted(set(dev)))
    for cell in CELLS:
        source = runner.tuning_cells(cell)
        if cell["panel"] in "ABCDF":
            assert source[0]["id"] in dev
        else:
            assert not source
    canonical = tuple(c["id"] for c in CELLS)
    assert cluster.ordered_eval_cells() == canonical
    for stage, ids in (("dev", dev), ("dry", canonical), ("eval", canonical)):
        assert cluster.main(["list-items", "--stage", stage]) == 0
        expected = dict(stage=stage, count=len(ids), cell_ids=list(ids))
        assert json.loads(capsys.readouterr().out) == expected
    path = tmp_path / "order.json"
    path.write_text(json.dumps({"cell_ids": canonical[::-1]}))
    assert cluster.ordered_eval_cells(path) == canonical[::-1]
    for bad in (canonical[1:], canonical[1:] + canonical[-1:], canonical[1:] + ("unknown",)):
        path.write_text(json.dumps({"cell_ids": bad}))
        with pytest.raises(ValueError):
            cluster.ordered_eval_cells(path)


def test_cluster_dry_shard_and_invalid_workers(tmp_path, monkeypatch):
    args = ["worker", "--stage", "dry", "--start", "0", "--end", "3", "--workers", "2",
            "--roots-override", "2", "--output-dir", str(tmp_path)]
    monkeypatch.setattr(cluster.socket, "gethostname", lambda: "workstation.example")
    with pytest.raises(SystemExit):
        cluster.main(args)
    args.append("--allow-local-test")
    for key, value in (("--start", "-1"), ("--end", "0"), ("--end", "151"), ("--workers", "0")):
        with pytest.raises(SystemExit):
            cluster.main(args + [key, value])
    assert not list(tmp_path.iterdir())
    assert cluster.main(args) == 0
    report = json.loads((tmp_path / "shards/shard_dry_0_3.json").read_bytes())
    ids = [c["id"] for c in CELLS[:3]]
    assert report["status"] == "complete" and report["failed"] == []
    assert report["completed"] == report["cell_ids"] == ids
    assert report["workers"] == 2 and report["wall_seconds"] > 0
    assert sorted(p.stem for p in tmp_path.glob("*.jsonl")) == ids
    for cell_id in ids:
        summary = json.loads((tmp_path / f"{cell_id}.json").read_bytes())
        assert summary["status"] == "complete" and summary["failures"] == 0
        roots = [json.loads(line) for line in (tmp_path / f"{cell_id}.jsonl").read_bytes().splitlines()]
        assert [r["root_id"] for r in roots] == [0, 1] and summary["roots"] == 2
        for root in roots:
            assert root["status"] == "complete" and root["run_id"] == summary["run_id"]
            assert root.pop("checksum") == runner._digest(root)
        peak = max(r["methods"]["ContextualRS"]["cpu_seconds"] for r in roots)
        assert summary["methods"]["ContextualRS"]["max_cpu_seconds"] == peak


def test_failed_dev_shard_reports_each_owner_once(tmp_path, monkeypatch):
    owners = cluster.unique_dev_cells()[1:4]
    launched = []

    def run(cmd, *, env, check):
        assert cmd[:4] == [sys.executable, "-u", "-m", runner.__name__]
        assert env["PYTHONPATH"] == str(Path(cluster.__file__).resolve().parents[2])
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONDONTWRITEBYTECODE"):
            assert env[key] == "1"
        cell = cmd[cmd.index("--cell-ids") + 1]
        launched.append(cell)
        return subprocess.CompletedProcess(cmd, 1 if cell == owners[1] else 0)

    monkeypatch.setattr(cluster.socket, "gethostname", lambda: "node006.example")
    monkeypatch.setattr(cluster.subprocess, "run", run)
    assert cluster.main(["worker", "--stage", "dev", "--start", "1", "--end", "4",
                         "--workers", "2", "--output-dir", str(tmp_path)]) != 0
    report = json.loads((tmp_path / "shards/shard_dev_1_4.json").read_bytes())
    assert sorted(launched) == list(owners)
    assert report["status"] == "failed" and report["failed"] == [owners[1]]
    assert report["completed"] == [owners[0], owners[2]]


def test_verify_dev_checks_all_keys_and_checksums(tmp_path, monkeypatch, capsys, synthetic_tuning):
    monkeypatch.setattr(runner, "_tune", synthetic_tuning)
    hashes = runner._provenance(runner._optional_solvers())["hashes"]
    dev = cluster.unique_dev_cells()
    for cell in CELLS:
        if cell["id"] in dev:
            runner._configuration(cell, "dev", tmp_path, hashes)
    args = ["verify-dev", "--tuning-dir", str(tmp_path)]
    assert cluster.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["count"] == 43 and report["offline_blocks"] == 43 * 7
    assert report["cpu_seconds"] == (43 * 3 + 8) * 0.5
    assert report["winners"]["BestDevFixed"] == {"BestDevFixed(index=0)": 43}
    assert sum(report["winners"]["TunedCUSUM"].values()) == 8
    path = tmp_path / f"{dev[0]}.tuning.json"
    original = path.read_bytes()
    for key in ("hashes", "matrix"):
        record = json.loads(original)
        record["key"][key] = "stale"
        record["id"] = runner._digest([record["key"], record["configs"], record["reports"]])
        runner._save(path, record)
        with pytest.raises(ValueError):
            cluster.verify_dev(tmp_path)
    runner._save(path, dict(json.loads(original), id="bad"))
    with pytest.raises(ValueError):
        cluster.verify_dev(tmp_path)
    path.rename(tmp_path / "missing.json")
    with pytest.raises(SystemExit):
        cluster.main(args)


def test_deployed_commit_precedence_and_validation(tmp_path, monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    source = Path(runner.__file__).resolve().parents[1]
    target = tmp_path / "src" / source.name
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(runner, "__file__", str(target / "experiments/study1_runner.py"))
    marker = tmp_path / "DEPLOYED_COMMIT.txt"
    marker.write_text(" " + "a" * 40 + "\n")
    monkeypatch.setenv("PAPER5_COMMIT_SHA", "b" * 40)
    monkeypatch.setattr(runner.subprocess, "check_output", no_git)
    assert runner._provenance({})["method_commit"] == "a" * 40
    marker.write_text("A" * 40)
    assert runner._provenance({})["method_commit"] == "b" * 40
    monkeypatch.setenv("PAPER5_COMMIT_SHA", "b" * 39)
    assert runner._provenance({})["method_commit"] == "unavailable"
    marker.write_text("a" * 40)
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **kw: "c" * 40 + "\n")
    assert runner._provenance({})["method_commit"] == "c" * 40


def test_sync_dirty_preview_and_code_only_upload(tmp_path, monkeypatch, capsys):
    package, stage = tmp_path / "package", tmp_path / "stage"
    wanted = ["src/module.py", "tests/test_case.py", "docs/plan.md", "scripts/tool.py", "pyproject.toml"]
    excluded = ["src/__pycache__/file", "tests/file.pyc", "docs/.pytest_cache/cache", "src/workflow/run"]
    for name in wanted + excluded:
        path = package / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    stage.mkdir()
    (stage / "stale").touch()
    calls = []
    commit = "f" * 40

    def git(command, *args):
        if command == "ls-files":
            paths = args[args.index("--") + 1:]
            assert set(paths) == {"src", "tests", "docs", "scripts", "pyproject.toml"}
            return "\0".join(wanted + excluded)
        return {"status": " M src/module.py\n", "rev-parse": commit + "\n"}[command]

    monkeypatch.setattr(sync, "ROOT", package)
    monkeypatch.setattr(sync, "STAGE", stage)
    monkeypatch.setattr(sync, "_git", git)
    monkeypatch.setattr(sync.subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw)))
    monkeypatch.setattr(sys, "argv", ["sync", "--dry-run"])
    with pytest.raises(SystemExit):
        sync.main()
    sys.argv.append("--allow-dirty")
    sync.main()
    preview = json.loads(capsys.readouterr().out)
    assert preview["download_bytes"] == 0 and preview["commit"] == commit
    assert preview["files"] == len(wanted) + 1 and preview["bytes"] == len(wanted) + 41
    assert not calls and (stage / "stale").exists()
    sys.argv.remove("--dry-run")
    sync.main()
    expected = set(wanted) | {"DEPLOYED_COMMIT.txt"}
    assert {str(p.relative_to(stage)) for p in stage.rglob("*") if p.is_file()} == expected
    assert (stage / "DEPLOYED_COMMIT.txt").read_text().strip() == commit
    (mkdir, _), (upload, options) = calls
    assert "ssh" in mkdir and "rsync" in upload and "--delete" not in upload
    assert upload[-1] == f"{sync.REMOTE}:{sync.REMOTE_ROOT}/"
    assert set(options["input"].rstrip("\0").split("\0")) == expected


@pytest.mark.parametrize("path", (
    "src/extra.py", "tests/test_extra.py", "docs/draft.md", "scripts/helper", "pyproject.toml",
))
def test_sync_rejects_untracked_deployment_files(tmp_path, monkeypatch, capsys, path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text("*.ignored\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "src/cache.ignored").touch()
    (tmp_path / "workflow").mkdir()
    (tmp_path / "workflow/notes.md").touch()
    monkeypatch.setattr(sync, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["sync", "--dry-run"])
    original_git, selections = sync._git, []

    def git(command, *args):
        if command == "rev-parse":
            return "a" * 40  # No commit is needed in the disposable repository.
        if command == "ls-files" and "--cached" in args:
            selections.append(args)
        return original_git(command, *args)

    monkeypatch.setattr(sync, "_git", git)
    sync.main()
    clean = json.loads(capsys.readouterr().out)
    assert clean["dirty"] is False and clean["files"] == 1  # The commit marker only.
    assert len(selections) == 1 and "--others" not in selections[0]
    extra = tmp_path / path
    extra.parent.mkdir(exist_ok=True)
    extra.write_text("untracked")
    with pytest.raises(SystemExit):
        sync.main()
    assert "--allow-dirty" in capsys.readouterr().err
    sys.argv.append("--allow-dirty")
    sync.main()
    dirty = json.loads(capsys.readouterr().out)
    assert dirty["dirty"] is True and dirty["files"] == 2


def _fixture_methods(cell, i, names, branch):
    """Small artificial histories with a common root effect and known differences."""
    panel = cell["panel"]
    if panel == "G":
        return {cell["test"]: dict(blocks=provenance._G_BLOCKS[cell["test"]],
                                  denominator=1, primary_fwer=i == 0,
                                  diagnostics=dict(invalid_uncorrected=True, moment_corrected=False))}
    if panel == "E":
        return {fn.__name__: dict(cost=10 + i, family_error=i == 0, blocks=10 + i,
                                  visits={"scalar": [10 + i] + [0] * 31}, group_visits={},
                                  joint_draws=0, physical_observations=10 + i) for fn in runner.VECTOR}
    methods = {}
    for name in names:
        sampling = 20 + i**2
        if name == analysis.POOLED:
            sampling += (2 if cell["flips"] else 8) - i
        elif name == analysis.CONTEXTUAL:
            sampling += 4
        error = int(name == analysis.CONTEXTUAL and cell["flips"] and i == 0)
        loss = error * float(Q(cell["x"]) / cell["M"])
        blocks = sampling * 25
        method = dict(sampling_cost=sampling, terminal_loss=loss, risk=sampling + loss,
                      mistakes=error, blocks=blocks, auxiliary=name in analysis.FORCED,
                      visits={"scalar": [blocks] + [0] * (cell["M"] - 1)}, group_visits={},
                      joint_draws=0, fit_correct=(i != 0 if name == analysis.TILT else None),
                      physical_observations=blocks * (2 if cell["noise"].startswith("pair") else 1))
        if name == runner.V1 and panel in "AB":
            method["branch"] = branch
        if name in analysis.GUARDS:
            bypass = branch == "bypass"
            status = "BYPASSED" if bypass else "OUTSIDE" if i == 0 else "LOCALIZED"
            method.update(guard=dict(status=status, plan=dict(admissible=not bypass)), bypassed=bypass,
                          cap_breach=False, accepted_mistake=False, outside=i == 0,
                          fallback_blocks=7 if i == 0 else 0)
        methods[name] = method
    return methods


def _fixture(directory, roots=8, *, all_ledgers=False):
    inputs = runner._provenance(runner._optional_solvers())
    for j, cell in enumerate(CELLS, 1):
        key = cell["id"]
        source = runner.tuning_cells(cell)
        tuning_id = runner._digest(source[0]["id"]) if source else None
        configs = {cls.__name__: asdict(cls()) for cls in runner._tunable_classes(source)} if source else {}
        manifest = dict(inputs, method_commit="a" * 40, namespace=prereg.DRY_NAMESPACE,
                        cell=cell, configs=configs, tuning_id=tuning_id, mode="dry")
        common = dict(method_commit=manifest["method_commit"], namespace=prereg.DRY_NAMESPACE,
                      base_commit=runner.BASE_COMMIT, tuning_id=tuning_id, run_id=runner._digest(manifest))
        names, branch = provenance.expected_arms(cell), runner.design_branch(cell)
        totals = runner._Totals()
        lines = []
        for i in range(roots):
            methods = _fixture_methods(cell, i, names, branch)
            for name, arm in methods.items():
                arm.update(status="complete", policy=name, tuning_id=tuning_id,
                           cpu_seconds=(j + i) / 1000, wall_seconds=j / 100)
            if cell["panel"] == "D" and cell["noise"] == "unequal":
                methods[runner.V1] = runner._analytical_v1(tuning_id)
            record = dict(**common, methods=methods, status="complete", root_id=i, cell_id=key,
                          host="fixture", replay=[prereg.DRY_NAMESPACE, key, i])
            totals.observe(record)
            if all_ledgers or (cell["panel"] == "A" and cell["M"] >= 64
                               and int(cell["x"]) == cell["M"]**3):
                lines.append(runner._encode(dict(record, checksum=runner._digest(record))) + b"\n")
        if lines:
            (directory / f"{key}.jsonl").write_bytes(b"".join(lines))
        summary = dict(**manifest, **totals.summarize(), run_id=common["run_id"],
                       status="complete", failures=0)
        (directory / f"{key}.json").write_bytes(runner._encode(summary))


def _assert_analytical_arms(report, markdown, roots):
    arms = report["analytical_nonterminating_arms"]
    assert [arm["cell_id"] for arm in arms] == ["P5-113", "P5-115"]
    assert "analytical_nonterminating_arms" in markdown and runner.V1 in markdown
    for arm in arms:
        assert arm["cell_id"] in markdown and arm["method"] == runner.V1
        assert arm["status"] == "analytically_nonterminating"
        assert arm["analytical_expected_risk"] == "inf" and arm["nonterminating_roots"] == roots
        assert arm["delta_true_min"] == "1/20"
        cert = arm["drift_certificate"]
        lo, hi = map(Q, cert["delta_crit"])
        assert Q(1, 20) < lo == Q(arm["delta_crit_lower_bound"]) <= hi
        for field in ("log_drift_plus", "log_drift_minus"):
            lo, hi = map(Q, cert[field])
            assert lo <= hi < 0


def test_complete_analysis_paired_bootstrap_and_panels(tmp_path):
    _fixture(tmp_path)
    target, md = tmp_path / "report.json", tmp_path / "report.md"
    args = ["--input-dir", str(tmp_path), "--output-json", str(target), "--output-md", str(md)]
    assert analysis.main(args) == 0
    before = target.read_bytes()
    report = json.loads(before)
    assert report["roots"] == 1200 and report["cell_count"] == 150
    assert report["bootstrap"]["reps"] == 20_000
    assert report["bootstrap"]["confidence"] == 0.9875
    assert report["bootstrap"]["quantiles"] == [0.00625, 0.99375]
    assert "98.75%" in md.read_text() and "3/128" in md.read_text()
    _assert_analytical_arms(report, md.read_text(), 8)
    assert analysis.main(args) == 0 and target.read_bytes() == before

    contrasts = report["contrasts"]
    assert [(c["M"], c["comparator"]) for c in contrasts.values()] == [
        (m, other) for m in (64, 128) for other in (analysis.POOLED, analysis.CONTEXTUAL)]
    c1 = contrasts["C1"]
    assert (c1["clean"], c1["one_flip"], c1["mean"], c1["worst"]) == (-4.5, 1.5, -1.5, 1.5)
    # Compute the reference in one draw per stratum, independent of chunking.
    rng = prereg.SeedChannel("P5-S1-bootstrap-v1", "C1", 0).rng()
    clean = rng.choice(np.arange(8) - 8, size=(20_000, 8)).mean(axis=1)
    flip = rng.choice(np.arange(8) - 2, size=(20_000, 8)).mean(axis=1)
    expected = np.quantile((clean + flip) / 2, [0.00625, 0.99375])
    np.testing.assert_array_equal(c1["ci"], expected)
    for name, contrast in contrasts.items():
        rare = contrast["rare_tail"]
        assert len(rare["events"]) == 4 and rare["tail"] == "1/320"
        assert rare["events"][-1]["k"] == int(name in ("C2", "C4"))
        for arm in rare["events"]:
            assert arm["upper"] == runner._upper(arm["k"], 8, Q(1, 320))
            u = arm["upper"] - arm["k"] / 8
            assert arm["unseen_coordinate_loss"] == u * contrast["x"] / contrast["M"]
            assert arm["unseen_vector_loss"] == u * contrast["x"]

    panels = report["panels"]
    assert [len(panels[k]["cells"]) for k in "ABCDEFG"] == [48, 36, 20, 12, 12, 18, 4]
    assert len(panels["A"]["anchors"]) == 8
    for row in panels["A"]["anchors"]:
        m = row["M"]
        assert set(row["methods"]) == set(analysis.ABLATIONS)
        assert row["methods"][analysis.TILT]["risk"] == 37.5
        for check in (exact_v1_survivor_risk, exact_tilt_wald_risk):
            kwargs = {"tail_tol": Q(1, 10**12)} if check is exact_v1_survivor_risk else {}
            expected = check(m, prereg.DELTA, m**3, flips=row["flips"], **kwargs)
            exact = row[check.__name__]
            assert exact["risk"] == expected.risk and exact["tail_bound"] < 1e-12
            assert exact["terminal_loss"] == float(expected.terminal_loss)
    for row in panels["C"]["cells"]:
        arm = row["methods"][analysis.TILT]
        assert arm["physical_observations"] == arm["blocks"] * (2 if row["correlation"] is not None else 1)
    for row in panels["D"]["cells"]:
        arm = row["methods"][runner.V1]
        if row["noise"] == "unequal":
            assert arm["status"] == "analytically_nonterminating"
            assert arm["analytical_expected_risk"] == "inf" and arm.get("risk") is None
            assert row["methods"][analysis.TILT]["risk"] == 37.5
        else:
            assert arm["risk"] == 37.5
    boundary = panels["D"]["boundary"]
    assert [r["y"] for r in boundary] == ["63/64"] * 2 + ["1"] * 2 + ["65/64"] * 2
    assert all(r["auxiliary"] and set(r["methods"]) == set(analysis.FORCED) for r in boundary)
    e = panels["E"]["cells"][0]
    menu = e["methods"]["panel_e_menu_choice"]
    assert menu["cost_to_lower_bound"] == 13.5 / e["lp_lower_bound"]
    assert menu["family_error"] == 1 / 8
    assert menu["family_error_ci95"] == [1 - runner._upper(7, 8, Q(1, 40)),
                                         runner._upper(1, 8, Q(1, 40))]
    for row in panels["F"]["cells"]:
        assert set(row["methods"]) == set(json.loads((tmp_path / f"{row['id']}.json").read_bytes())["methods"])
        assert {"FitOnly", "CleanOnly", "DirectBinaryMinimax", analysis.TILT} <= row["methods"].keys()
    guards = panels["F"]["cells"][2]["methods"]
    for name in analysis.GUARDS:
        assert guards[name]["guard_statuses"] == {"OUTSIDE": 1, "LOCALIZED": 7}
        assert guards[name]["fallback_blocks"] == 7
    screens = panels["G"]["cells"]
    assert screens[0]["exact"] == "3/128"
    assert screens[-1]["diagnostics"] == dict(invalid_uncorrected=8, moment_corrected=0)
    assert all(s["screen_pass"] is None and s["upper"] == runner._upper(1, 8) for s in screens)


def test_profile_and_snake_order_without_ledgers(tmp_path):
    _fixture(tmp_path, roots=2)
    for ledger in tmp_path.glob("*.jsonl"):
        ledger.unlink()  # The profile needs only summaries.
    target, order = tmp_path / "profile.json", tmp_path / "order.json"
    md = tmp_path / "profile.md"
    args = ["--input-dir", str(tmp_path), "--output-json", str(target), "--profile-only",
            "--order-out", str(order), "--cores", "24", "--output-md", str(md)]
    assert analysis.main(args) == 0
    report = json.loads(target.read_bytes())
    assert report["roots"] == 300 and "contrasts" not in report
    _assert_analytical_arms(report, md.read_text(), 2)
    assert report["branch_counts"] == {"A": [8, 24, 16], "B": [2, 22, 12], "F": [11, 7]}
    profile = report["profile"]
    assert profile["projected_roots"] == 125_952
    assert profile["cells"]["P5-001"]["mean_cpu_seconds"] == pytest.approx(0.018)
    assert profile["contextual_rs"]["max_cpu_seconds"] == 0.147
    ids = cluster.ordered_eval_cells(order)
    plan = json.loads(order.read_bytes())
    times = plan["projected_cpu_seconds"]
    assert len(ids) == len(times) == 150
    ranked = sorted(times, key=lambda k: (-times[k], k))
    assert [c["id"] for c in profile["slowest_15"]] == ranked[:15]
    for i in range(5):
        shard = ids[i * 30:(i + 1) * 30]
        assert list(shard) == [ranked[j * 5 + (4 - i if j % 2 else i)] for j in range(30)]
        assert plan["bucket_totals"][i] == fsum(times[k] for k in shard)
    hours = fsum(times.values()) / 3600
    assert profile["projected_cpu_hours"] == hours
    assert profile["projected_wall_hours"] == hours / 24
    path = tmp_path / "P5-113.json"
    row = json.loads(path.read_bytes())
    row["methods"][runner.V1]["nonterminating_roots"] -= 1
    path.write_bytes(runner._encode(row))
    with pytest.raises(ValueError, match="P5-113"):
        analysis.analyze(tmp_path, profile_only=True)


def test_registered_allocation_and_screen_without_scipy(tmp_path):
    # Repeat two fixed records at the registered allocation. This never
    # opens evaluation seed channels or simulates validation experiments.
    _fixture(tmp_path, roots=2)
    owners = {owner: runner._digest(owner) for owner in cluster.unique_dev_cells()}
    hashes = json.loads((tmp_path / "P5-001.json").read_bytes())["hashes"]
    digest = runner._digest([sorted(owners.items()), prereg.CELL_DIGEST, hashes])
    freeze = tmp_path / "verified.json"
    runner._save(freeze, dict(owners=owners, count=43, matrix_digest=prereg.CELL_DIGEST,
                              hashes=hashes, freeze_digest=digest))
    fields = (*provenance._RUN_FIELDS, "freeze_digest")
    for cell in CELLS:
        path = tmp_path / (cell["id"] + ".json")
        summary = json.loads(path.read_bytes())
        summary.update(mode="eval", namespace=prereg.EVAL_NAMESPACE, roots=cell["roots"])
        summary["freeze_digest"] = digest if summary["tuning_id"] else None
        summary["run_id"] = runner._digest({k: summary[k] for k in fields})
        scale = cell["roots"] // 2
        summary["minimum_ties"] *= scale
        summary["hosts"]["fixture"] *= scale
        for arm in summary["methods"].values():
            if "nonterminating_roots" in arm:
                arm["nonterminating_roots"] *= scale
            else:
                arm["roots"] *= scale
            for field in ("totals", "guard_statuses"):
                arm[field] = {key: value * scale for key, value in arm[field].items()}
        if cell["panel"] == "G":
            counts = summary["methods"][cell["test"]]["totals"]
            counts["primary_fwer"] = 444 if cell["test"] == "child" else 443
            summary["methods"][cell["test"]]["means"]["primary_fwer"] = counts["primary_fwer"] / 8192
            counts.update(denominator=8191)
            with pytest.raises(ValueError, match="denominator"):
                analysis._screen(summary)
            counts.update(denominator=8192)
        path.write_bytes(runner._encode(summary))
        ledger = path.with_suffix(".jsonl")
        if ledger.exists():
            pair = [json.loads(line) for line in ledger.read_bytes().splitlines()]
            for record in pair:
                record.pop("checksum")
                record["namespace"] = prereg.EVAL_NAMESPACE
                record["run_id"] = summary["run_id"]
            with ledger.open("wb") as stream:
                for i in range(cell["roots"]):
                    record = dict(pair[i % 2], root_id=i, replay=[prereg.EVAL_NAMESPACE, cell["id"], i])
                    stream.write(runner._encode(dict(record, checksum=runner._digest(record))) + b"\n")
    target = tmp_path / "eval.json"
    manifest = tmp_path / "provenance_manifest.json"
    command = ("import sys; sys.modules['scipy'] = None; "
               "from shared_rule_simopt.experiments.study1_analysis import main; "
               "raise SystemExit(main())")
    subprocess.run([sys.executable, "-W", "error", "-c", command, "--input-dir", str(tmp_path),
                    "--freeze-manifest", str(freeze), "--manifest-out", str(manifest),
                    "--output-json", str(target), "--bootstrap-reps", "31"], check=True)
    assert json.loads(manifest.read_bytes())["dev_freeze_digest"] == digest
    report = json.loads(target.read_bytes())
    assert report["roots"] == 125_952 and report["bootstrap"]["reps"] == 31
    screens = report["panels"]["G"]["cells"]
    assert [(s["k"], s["n"], s["screen_pass"]) for s in screens[:2]] == [
        (443, 8192, True), (444, 8192, False)]
    with pytest.raises(ValueError, match="freeze manifest"):
        analysis.analyze(tmp_path, profile_only=True)
    freeze.rename(tmp_path / "dev_freeze_manifest.json")
    transfer = tmp_path / "P5-113.json"
    original = transfer.read_bytes()
    for field in ("tuning_id", "freeze_digest"):
        row = json.loads(original)
        row[field] = owners["P5-001"]
        row["run_id"] = runner._digest({k: row[k] for k in fields})
        runner._save(transfer, row)
        with pytest.raises(ValueError, match=f"P5-113: .*{field}"):
            analysis.build_manifest(tmp_path, verify_ledgers=False)
    transfer.write_bytes(original)
    summary["roots"] -= 1
    path.write_bytes(runner._encode(summary))
    with pytest.raises(ValueError, match="root count"):
        analysis.analyze(tmp_path, profile_only=True)


def test_provenance_binds_reports_and_verified_owner_configs(tmp_path, synthetic_tuning):
    # Build only synthetic summaries and selector reports. No seed channels are needed.
    tuning = tmp_path / "tuning"
    tuning.mkdir()
    _fixture(tmp_path, roots=1)
    hashes = json.loads((tmp_path / "P5-001.json").read_bytes())["hashes"]
    configs = {}
    for owner, source in runner._dev_sources().items():
        path, key = runner._tuning_target(source, tuning, hashes)
        configs[owner], reports = synthetic_tuning(source, dry=False)
        token = runner._digest([key, configs[owner], reports])
        runner._save(path, dict(key=key, configs=configs[owner], reports=reports, id=token))
    freeze = cluster.verify_dev(tuning, write_manifest=True)
    manifest = tuning / runner.FREEZE_MANIFEST
    fields = (*provenance._RUN_FIELDS, "freeze_digest")
    transfers = []
    for cell in CELLS:
        path = tmp_path / (cell["id"] + ".json")
        row = json.loads(path.read_bytes())
        n = cell["roots"]
        row.update(mode="eval", namespace=prereg.EVAL_NAMESPACE, roots=n, hosts={"fixture": n},
                   freeze_digest=None)
        for arm in row["methods"].values():
            arm["nonterminating_roots" if "nonterminating_roots" in arm else "roots"] = n
        if source := runner.tuning_cells(cell):
            owner = source[0]["id"]
            row.update(configs=configs[owner], tuning_id=freeze["owners"][owner],
                       freeze_digest=freeze["freeze_digest"])
            if owner == "P5-035":
                transfers.append(path)
        row["run_id"] = runner._digest({k: row[k] for k in fields})
        runner._save(path, row)

    rows, evidence = provenance.read_campaign(tmp_path, freeze_manifest=manifest)
    # Reports may be emitted between reading the campaign and writing its manifest.
    for name in ("study1_eval_report.json", "study1_eval_report.md"):
        (tmp_path / name).write_bytes(name.encode())
        files = provenance.provenance_manifest(tmp_path, rows, evidence)["archive_sha256"]
        assert files[name] == sha256(name.encode()).hexdigest()

    # Reseal every summary for an owner, retaining the genuine ID and selector roster.
    assert len(transfers) == 26
    for value in (1, False):  # JSON false and numeric zero compare equal in Python.
        for path in transfers:
            row = json.loads(path.read_bytes())
            row["configs"]["BestDevFixed"]["index"] = value
            row["run_id"] = runner._digest({k: row[k] for k in fields})
            runner._save(path, row)
        with pytest.raises(ValueError, match="P5-035: .*configs"):
            provenance.read_campaign(tmp_path, freeze_manifest=tuning)

    # A partial tuning directory cannot silently downgrade to ID-only verification.
    (tuning / "P5-035.tuning.json").rename(tuning / "omitted.json")
    with pytest.raises(runner.FreezeError, match="Missing frozen development choices"):
        provenance.read_campaign(tmp_path, freeze_manifest=manifest)


def test_reject_incomplete_mixed_or_corrupt_inputs(tmp_path):
    _fixture(tmp_path, roots=2)
    path = tmp_path / "P5-002.json"
    original = path.read_bytes()
    for key, bad in (("status", "failed"), ("failures", 1), ("missing_solvers", ["TwoStageGapTilt"]),
                     ("matrix", "other"), ("method_commit", "b" * 40), ("namespace", "other"),
                     ("roots", 1), ("cell", CELLS[0])):
        path.write_bytes(runner._encode({**json.loads(original), key: bad}))
        with pytest.raises(ValueError, match="P5-002"):
            analysis.analyze(tmp_path, profile_only=True)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        analysis.analyze(tmp_path, profile_only=True)
    path.write_bytes(original)
    ledger = min(tmp_path.glob("*.jsonl"))
    first, second = ledger.read_bytes().splitlines(keepends=True)
    for damaged in (first, first + first, first + second.replace(b'"risk":21', b'"risk":22')):
        ledger.write_bytes(damaged)
        with pytest.raises(ValueError, match="ledger"):
            analysis.analyze(tmp_path, bootstrap_reps=10)


def test_manifest_reconciles_every_dry_root_and_binds_archived_files(tmp_path, monkeypatch):
    def forbid_draw(*args, **kwargs):
        pytest.fail("Archive verification must not draw worlds or open seed channels")

    for module in (analysis, runner, prereg):
        monkeypatch.setattr(module, "SeedChannel", forbid_draw)
    monkeypatch.setattr(runner, "generate_world", forbid_draw)
    _fixture(tmp_path, roots=8, all_ledgers=True)
    manifest = tmp_path / "provenance_manifest.json"
    args = ["--input-dir", str(tmp_path), "--manifest-out", str(manifest)]
    with pytest.raises(SystemExit):
        analysis.main(args)
    assert not manifest.exists()
    # Before per-arm completion counts were added, only the ledgers could
    # prove that all eleven controls ran in the two analytical cells.
    historical = tmp_path / "P5-113.json"
    row = json.loads(historical.read_bytes())
    for name, method in row["methods"].items():
        if name != runner.V1:
            del method["status"], method["roots"]
    runner._save(historical, row)
    assert analysis.main(args + [
        "--verify-ledgers", "--profile-only", "--output-json", str(tmp_path / "dry_profile.json"),
        "--output-md", str(tmp_path / "dry_profile.md"), "--order-out", str(tmp_path / "eval_cell_order.json"),
    ]) == 0
    data = json.loads(manifest.read_bytes())
    assert data["ledgers_verified"] is True and data["cell_count"] == 150 and data["roots"] == 1200
    assert data["branch_counts_verified"]["observed"] == data["branch_counts_verified"]["design"] == {
        "A": [8, 24, 16], "B": [2, 22, 12], "F": [11, 7]}
    assert data["seed_namespaces"].items() >= runner.NAMESPACES.items()
    assert data["seed_namespaces"]["bootstrap"] == prereg.BOOTSTRAP_NAMESPACE
    assert "--unlock-eval" in data["seed_namespaces"]["eval_lock_rule"]
    assert data["cell_run_ids"] == {p.stem: json.loads(p.read_bytes())["run_id"]
                                    for p in tmp_path.glob("P5-*.json")}
    assert data["file_hashes"] == row["hashes"] and data["method_hashes"] == row["method_hashes"]
    assert data["base_commit"] == runner.BASE_COMMIT and data["commit_sha"] == "a" * 40
    assert data["matrix_digest"] == prereg.CELL_DIGEST and data["hosts"] == {"fixture": 1200}
    assert data["python"] == row["python"] and data["numpy"] == row["numpy"]
    for name, suffix in (("preregistration", ""), ("amendment_v1_1", "_AMENDMENT_V1_1")):
        doc = Path(__file__).parents[1] / "docs" / f"PHASE1_STUDY1_PREREGISTRATION{suffix}.md"
        assert data[name + "_sha256"] == sha256(doc.read_bytes()).hexdigest()
    assert len(data["archive_sha256"]) == 303
    assert data["archive_sha256"] == {p.name: sha256(p.read_bytes()).hexdigest()
                                      for p in tmp_path.iterdir() if p != manifest}
    assert analysis.main(args + ["--verify-ledgers"]) == 0
    assert json.loads(manifest.read_bytes()) == data
    verify = ["--input-dir", str(tmp_path), "--verify-ledgers"]
    markdown = tmp_path / "dry_profile.md"
    markdown.write_bytes(markdown.read_bytes() + b"\n")
    with pytest.raises(SystemExit):
        analysis.main(verify)
    assert json.loads(manifest.read_bytes()) == data
    (tmp_path / "P5-150.failures.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="unexpected ledger"):
        analysis.build_manifest(tmp_path)
    (tmp_path / "P5-150.failures.jsonl").unlink()
    (tmp_path / "P5-113.jsonl").unlink()
    with pytest.raises(ValueError, match="Missing"):
        analysis.analyze(tmp_path, profile_only=True)


def test_manifest_checks_historical_deployment_without_imports(tmp_path):
    deployed = tmp_path / "deployment"
    src = deployed / "src"
    src.mkdir(parents=True)
    source = src / "policy.py"
    method = "@registered\nclass Policy:\n    pass\n"
    source.write_text("raise RuntimeError('never execute archived code')\n" + method)
    commit = "b" * 40
    (deployed / "DEPLOYED_COMMIT.txt").write_text(commit)
    row = dict(method_commit=commit, hashes={source.name: sha256(source.read_bytes()).hexdigest()},
               method_hashes={"Policy": sha256(method.encode()).hexdigest()})
    files = {}
    provenance._check_deployment(tmp_path, row, files)
    assert files["deployment/src/policy.py"] == row["hashes"][source.name]
    row["method_hashes"]["Policy"] = "0" * 64
    with pytest.raises(ValueError, match="method hashes"):
        provenance._check_deployment(tmp_path, row, {})
    source.write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        provenance._check_deployment(tmp_path, row, {})


def test_reject_resealed_bad_ledgers_and_disputed_totals(tmp_path):
    _fixture(tmp_path, roots=2, all_ledgers=True)

    def corrupt(key, change, error):
        ledger = tmp_path / (key + ".jsonl")
        summary = json.loads(ledger.with_suffix(".json").read_bytes())
        first, second = ledger.read_bytes().splitlines(keepends=True)
        record = json.loads(second)
        del record["checksum"]
        change(record)
        ledger.write_bytes(first + runner._encode(dict(record, checksum=runner._digest(record))) + b"\n")
        with pytest.raises(ValueError, match=error):
            provenance._verify_ledger(ledger, summary, False)
        ledger.write_bytes(first + second)

    for field in ("run_id", "root_id", "namespace", "method_commit", "tuning_id", "base_commit"):
        corrupt("P5-002", lambda r: r.update({field: "wrong"}), "incompatible")
    corrupt("P5-113", lambda r: r["methods"].pop("FitOnly"), "roster")
    corrupt("P5-115", lambda r: r["methods"][runner.V1].update(status="complete"), "analytical")
    corrupt("P5-113", lambda r: r["methods"][analysis.TILT].update(status="failed"), "sampled")
    corrupt("P5-085", lambda r: r["methods"][analysis.TILT].update(physical_observations=525),
            "physical observations")
    corrupt("P5-085", lambda r: r["methods"][analysis.TILT].pop("risk"), "risk")
    corrupt("P5-117", lambda r: r["methods"]["panel_e_menu_choice"].update(cost=12), "purchase")
    corrupt("P5-150", lambda r: r["methods"]["clip"].update(blocks=1), "Panel G")
    corrupt("P5-129", lambda r: r["methods"][analysis.GUARDS[0]].update(bypassed=False), "branch")
    corrupt("P5-049", lambda r: r["methods"][runner.V1].update(branch="other"), "branch")
    corrupt("P5-001", lambda r: r["methods"][analysis.TILT].update(group_visits={"abc": 1}),
            "observation ledger")
    corrupt("P5-001", lambda r: r["methods"][analysis.TILT].update(cpu_seconds=0), "differ")
    path = tmp_path / "P5-150.json"
    summary = json.loads(path.read_bytes())
    summary["methods"]["clip"]["totals"]["primary_fwer"] += 1
    runner._save(path, summary)
    with pytest.raises(ValueError, match="P5-150.jsonl.*differ"):
        analysis.build_manifest(tmp_path)


def test_reject_whole_owner_substitution_with_resealed_ledgers(tmp_path):
    _fixture(tmp_path, all_ledgers=True)
    replacement = json.loads((tmp_path / "P5-001.json").read_bytes())
    assert "TunedCUSUM" not in replacement["configs"]
    targets = [cell["id"] for cell in CELLS if (source := runner.tuning_cells(cell))
               and source[0]["id"] == "P5-035"]
    assert len(targets) == 26 and {"P5-113", "P5-115"} <= set(targets)
    for key in targets:
        path = tmp_path / f"{key}.json"
        row = json.loads(path.read_bytes())
        assert "TunedCUSUM" in row["configs"]
        row.update(configs=replacement["configs"], tuning_id=replacement["tuning_id"])
        row["run_id"] = runner._digest({k: row[k] for k in provenance._RUN_FIELDS})
        runner._save(path, row)
        ledger = path.with_suffix(".jsonl")
        records = [json.loads(line) for line in ledger.read_bytes().splitlines()]
        with ledger.open("wb") as stream:
            for record in records:
                del record["checksum"]
                record.update(tuning_id=row["tuning_id"], run_id=row["run_id"])
                for arm in record["methods"].values():
                    arm["tuning_id"] = row["tuning_id"]
                runner._append_record(stream, record)
        provenance._verify_ledger(ledger, row, False)
    with pytest.raises(ValueError, match="P5-035: incorrect selector roster"):
        analysis.build_manifest(tmp_path)


def test_analysis_rejects_incomplete_provenance_or_rosters_even_for_profiles(tmp_path):
    _fixture(tmp_path, roots=2)

    def reject(key, change, match):
        path = tmp_path / f"{key}.json"
        raw = path.read_bytes()
        row = json.loads(raw)
        change(row)
        row["run_id"] = runner._digest({k: row[k] for k in provenance._RUN_FIELDS})
        runner._save(path, row)
        with pytest.raises(ValueError, match=match):
            analysis.analyze(tmp_path, profile_only=True)
        path.write_bytes(raw)

    for commit in ("unavailable", "A" * 40, "f" * 39):
        reject("P5-001", lambda r: r.update(method_commit=commit), "method_commit")
    for field in ("hashes", "method_hashes"):
        reject("P5-001", lambda r: r.update({field: {}}), field)
        reject("P5-001", lambda r: r[field].popitem(), field)
        reject("P5-001", lambda r: r[field].update({next(iter(r[field])): "fake"}), field)
        reject("P5-002", lambda r: r[field].update({next(iter(r[field])): "b" * 64}), field)
    reject("P5-001", lambda r: r.update(tuning_id=None), "tuning_id")
    reject("P5-001", lambda r: r["configs"].update(TunedCUSUM={}), "selector roster")
    for key in ("P5-002", "P5-085", "P5-105", "P5-117", "P5-129", "P5-147"):
        reject(key, lambda r: r.update(tuning_id="different"), "tuning_id")
    reject("P5-011", lambda r: r["methods"].pop("TunedCUSUM"), "roster")
    reject("P5-001", lambda r: r["methods"].update(extra={}), "roster")
    reject("P5-113", lambda r: r["methods"].pop("FitOnly"), "roster")
    reject("P5-115", lambda r: r["methods"]["CleanOnly"].update(status="failed"), "sampled")
    reject("P5-115", lambda r: r["methods"][analysis.TILT].update(roots=0), "sampled")
    reject("P5-115", lambda r: r["methods"][runner.V1].update(status="complete"), "analytical")


def test_empirical_tail_shift_uses_observed_tilt_counts_and_only_adverse_arm():
    strata = []
    for k, other_k in ((2, 4), (1, 3)):
        strata.append({
            analysis.TILT: dict(risks=np.arange(8.0), errors=k, fits=8, fit_failures=k),
            analysis.POOLED: dict(risks=np.full(8, 5000.0), errors=other_k, fits=0, fit_failures=0),
        })
    result = analysis._contrast("C1", 64, analysis.POOLED, strata, 31)
    rare = result["rare_tail"]
    assert [event["k"] for event in rare["events"]] == [2, 4, 1, 3]
    for e in rare["events"]:
        assert e["upper"] == runner._upper(e["k"], 8, Q(1, 320))
        assert e["fit_failure"] == ({"k": e["k"], "n": 8} if e["method"] == analysis.TILT else None)
    shift = sum(runner._upper(k, 8, Q(1, 320)) - k / 8 for k in (2, 1)) / 2
    for case, loss in (("coordinate", 64**2), ("vector", 64**3)):
        assert rare[case]["allowance"] == shift * loss
        assert rare[case]["adjusted_upper"] == result["ci"][1] + shift * loss
    assert rare["coordinate"]["preserves_negative_sign"] is True
    assert result["sensitivity_preserves_negative_sign"] is False
    exact = result["exact_tilt"]
    target = sum(exact_tilt_wald_risk(64, prereg.DELTA, 64**3, flips=k).risk_lower
                 for k in (0, 1)) / 2
    assert exact["mean"] == float(target) - 5000
    assert exact["ci"] == pytest.approx([exact["mean"]] * 2)
