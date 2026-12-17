"""Read-only checks for Study 1 summaries and streamed root ledgers."""

from __future__ import annotations

import ast
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re

from shared_rule_simopt.audit.archive import sha256_file
from shared_rule_simopt.experiments import study1_runner as runner
from shared_rule_simopt.experiments.study1_prereg import (
    BOOTSTRAP_NAMESPACE, CELL_DIGEST, DELTA, generate_study1_cells,
)


GUARDS = ("CovariateGuardLocalizer", "RandomPartitionLocalizer",
          "SingletonPresenceSweep", "SingletonPresenceSweep-always")
FORCED = ("ForcedFitOnly", "ForcedInspection")
_RUN_FIELDS = ("cell", "mode", "namespace", "tuning_id", "configs", "base_commit",
               "method_commit", "matrix", "hashes", "method_hashes", "python", "numpy",
               "missing_solvers")
_G_BLOCKS = {"fair": 7, "child": 128 + 6, "select": 8 + 512, "clip": 256}


def expected_arms(cell: dict) -> set[str]:
    """Independent registration check using only the public cell design."""
    panel = cell["panel"]
    if panel == "G":
        return {cell["test"]}
    if panel == "E":
        return {fn.__name__ for fn in runner.VECTOR}
    names = {"ZeroSampleFirst", "ZeroSampleFair", "DirectAdaptiveRaceCRN",
             "DirectAdaptiveRaceCRN-unrounded", "BestDevFixed", "PooledPlusLocalOverride",
             "ContextualRS", runner.V1, "CleanOnly", "FitOnly", "DirectBinaryMinimax",
             "TwoStageGapTilt"}
    plan = runner._v1(cell).plan
    if panel in "AC" and plan.sample and plan.sweep is not None:
        names.add("TunedCUSUM")
    if panel == "A" and Q(cell["x"]) == cell["M"]**3:
        names.update(("TiltLevelsLinear", "V1LevelsExponential"))
    if cell["M"] == 64 and ((panel == "A" and plan.y == 1) or
                            (panel == "D" and plan.y in (Q(63, 64), Q(65, 64)))):
        names.update(FORCED)
    if panel == "F":
        names.update(GUARDS)
    return names


def _analytical(cell, name):
    return name == runner.V1 and cell["panel"] == "D" and cell["noise"] == "unequal"


def _check_arms(row: dict) -> bool:
    """Return whether the pre-count summary schema needs ledger verification."""
    cell, n = row["cell"], row["roots"]
    key = cell["id"]
    methods = row.get("methods")
    if not isinstance(methods, dict) or methods.keys() != expected_arms(cell):
        raise ValueError(f"{key}: incorrect arm roster")
    legacy = all("status" not in arm and "roots" not in arm for name, arm in methods.items()
                 if not _analytical(cell, name))
    for name, arm in methods.items():
        if _analytical(cell, name):
            if (arm.get("status") != runner.ANALYTICAL_STATUS
                    or arm.get("nonterminating_roots") != n):
                raise ValueError(f"{key}: incomplete analytical result for {name}")
            continue
        if not legacy and (arm.get("status") != "complete" or type(arm.get("roots")) is not int
                           or arm["roots"] != n):
            raise ValueError(f"{key}: incomplete sampled arm {name}")
        metric = {"G": "primary_fwer", "E": "cost"}.get(cell["panel"], "risk")
        for field in ("totals", "means"):
            value = arm[field].get(metric)
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f"{key}: invalid {metric} for {name}")
    return legacy


def _verified_freeze(directory, manifest, hashes):
    """Bind summaries to verified winners when the selection records are available."""
    if manifest.is_dir():
        manifest = manifest / runner.FREEZE_MANIFEST
    freeze = runner._read_freeze_manifest(manifest, hashes)
    owners = {}
    for tuning_dir in dict.fromkeys((manifest.parent, directory)):
        # A standalone historical freeze only binds IDs. When selections are
        # present, validate the complete set once, before checking transfers.
        if not any(tuning_dir.glob("*.tuning.json")):
            continue
        for owner, source in runner._dev_sources().items():
            configs, token = runner._configuration(
                source[0], "eval", tuning_dir, hashes, freeze=freeze)
            owners[owner] = token, runner._encode(configs)
    return freeze, owners


def _check_provenance(row, reference, owners, freeze):
    key = row["cell"]["id"]
    if (not isinstance(row.get("method_commit"), str)
            or not re.fullmatch("[0-9a-f]{40}", row["method_commit"])):
        raise ValueError(f"{key}: invalid method_commit")
    for field in ("hashes", "method_hashes"):
        hashes = row.get(field)
        if (not isinstance(hashes, dict) or not hashes or hashes.keys() != reference[field]
                or any(not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h)
                       for h in hashes.values())):
            raise ValueError(f"{key}: invalid {field}")
    hosts = row.get("hosts")
    if (not isinstance(hosts, dict) or not hosts or sum(hosts.values()) != row["roots"]
            or any(not host or type(n) is not int or n < 1 for host, n in hosts.items())
            or any(not isinstance(row.get(f), str) or not row[f].strip() for f in ("python", "numpy"))):
        raise ValueError(f"{key}: invalid environment or host counts")
    fields = _RUN_FIELDS + (("freeze_digest",) if row["mode"] == "eval" else ())
    if not set(fields) <= row.keys() or not isinstance(row.get("configs"), dict):
        raise ValueError(f"{key}: missing run provenance")
    source = runner.tuning_cells(row["cell"])
    token = row["tuning_id"]
    if source:
        owner = source[0]["id"]
        if row["configs"].keys() != {cls.__name__ for cls in runner._tunable_classes(source)}:
            raise ValueError(f"{key}: incorrect selector roster for {owner}")
        if freeze is not None:
            if token != freeze["owners"][owner]:
                raise ValueError(f"{key}: tuning_id differs from development freeze for {owner}")
            if row.get("freeze_digest") != freeze["freeze_digest"]:
                raise ValueError(f"{key}: incorrect freeze_digest")
        selection = token, runner._encode(row["configs"])
        if (not isinstance(token, str) or not token.strip()
                or owners.setdefault(owner, selection) != selection
                or (token.startswith("dry-defaults-") and (
                    row["mode"] != "dry" or token != "dry-defaults-" + runner._digest(row["configs"])))):
            raise ValueError(f"{key}: missing or inconsistent tuning_id or configs for {owner}")
    elif token is not None or row["configs"] or row.get("freeze_digest") is not None:
        raise ValueError(f"{key}: unexpected tuning_id, configurations or freeze_digest")
    if row.get("run_id") != runner._digest({k: row[k] for k in fields}):
        raise ValueError(f"{key}: run_id does not bind the campaign inputs")


def _check_charges(cell, method):
    """Reconstruct physical observations from stage, group and joint purchases."""
    panel = cell["panel"]
    blocks = method["blocks"]
    if type(blocks) is not int or blocks < 0:
        raise ValueError("invalid block count")
    if panel == "G":
        # Fixed tape, including the deterministic parent, at one observation per block.
        if (blocks != _G_BLOCKS[cell["test"]] or method["denominator"] != 1
                or type(method["primary_fwer"]) is not bool
                or method.get("physical_observations", blocks) != blocks):
            raise ValueError("invalid Panel G tape length or denominator")
        return
    m = cell["M"]
    visits, groups, joint = method["visits"], method["group_visits"], method["joint_draws"]
    if (not isinstance(visits, dict) or not isinstance(groups, dict)
            or any(not isinstance(v, list) or len(v) != m for v in visits.values())
            or any(type(q) is not int or q < 0 for v in visits.values() for q in v)
            or any(type(q) is not int or q < 0 for q in groups.values())
            or type(joint) is not int or joint < 0 or (joint and panel != "E")
            or (groups and panel != "F")
            or sum(map(sum, visits.values())) + sum(groups.values()) + joint != blocks):
        raise ValueError("inconsistent observation ledger")
    if panel == "E":
        physical = blocks + (m - 1) * joint
        if Q(method["cost"]) != blocks + (Q(cell["price"]) - 1) * joint:
            raise ValueError("inconsistent joint purchase cost")
    else:
        physical = blocks * (2 if cell["noise"].startswith("pair") else 1)
        if method["sampling_cost"] != float(blocks * DELTA**2):
            raise ValueError("inconsistent sampling cost")
        if (type(method["mistakes"]) is not int or not 0 <= method["mistakes"] <= m
                or any(type(method[k]) not in (int, float) or not isfinite(method[k])
                       or method[k] < 0 for k in ("risk", "terminal_loss"))):
            raise ValueError("invalid sampled outcome")
    if (type(method["physical_observations"]) is not int
            or method["physical_observations"] != physical):
        raise ValueError("inconsistent physical observations")


def _observed_branch(cell, methods):
    if cell["panel"] in "AB":
        return methods[runner.V1]["branch"]
    if cell["panel"] == "F":
        method = methods[GUARDS[0]]
        admitted = method["guard"]["plan"]["admissible"]
        if (type(admitted) is not bool or method["bypassed"] is not (not admitted)
                or (method["guard"]["status"] == "BYPASSED") == admitted):
            raise ValueError("inconsistent guard branch")
        return "admit" if admitted else "bypass"
    return None


def read_roots(path: Path, row: dict, *, digest=None):
    """Stream complete, checksum-verified roots without repair or seed access."""
    key, cell = row["cell"]["id"], row["cell"]
    count = 0
    with path.open("rb") as stream:
        for i, line in enumerate(stream):
            if digest is not None:
                digest.update(line)
            record = json.loads(line)
            checksum = record.pop("checksum", None)
            if (i >= row["roots"] or type(record.get("root_id")) is not int
                    or record["root_id"] != i or record.get("cell_id") != key
                    or record.get("replay") != [row["namespace"], key, i]
                    or record.get("status") != "complete" or not line.endswith(b"\n")
                    or any(k not in record or record[k] != row[k] for k in
                           ("namespace", "method_commit", "base_commit", "run_id", "tuning_id"))
                    or checksum != runner._digest(record)):
                raise ValueError(f"{key}: corrupt or incompatible ledger at root {i}")
            methods = record["methods"]
            if not isinstance(methods, dict) or methods.keys() != row["methods"].keys():
                raise ValueError(f"{key}: incorrect ledger arm roster at root {i}")
            for name, method in methods.items():
                try:
                    if _analytical(cell, name):
                        if runner._encode(method) != runner._encode(runner._analytical_v1(row["tuning_id"])):
                            raise ValueError("incorrect analytical certificate")
                    else:
                        if (method["status"] != "complete" or method["policy"] != name
                                or method["tuning_id"] != row["tuning_id"]):
                            raise ValueError("incomplete or incompatible sampled arm")
                        _check_charges(cell, method)
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{key}: ledger root {i}, {name}: {exc}") from exc
            count += 1
            yield record
    if count != row["roots"]:
        raise ValueError(f"{key}: ledger root count differs from summary")


def _verify_ledger(path, row, legacy):
    totals, digest = runner._Totals(), sha256()
    expected = runner.design_branch(row["cell"])
    for record in read_roots(path, row, digest=digest):
        observed = _observed_branch(row["cell"], record["methods"])
        if observed != expected:
            raise ValueError(f"{path}: wrong branch at root {record['root_id']}")
        totals.observe(record)
    replay = totals.summarize()
    if legacy:
        # Historical ledgers prove completion even though their summaries
        # predate per-arm counts. Compare in the original schema.
        for arm in replay["methods"].values():
            if arm["status"] == "complete":
                del arm["status"], arm["roots"]
    for field, value in replay.items():
        if runner._encode(row[field]) != runner._encode(value):
            raise ValueError(f"{path}: ledger {field} differ from summary")
    return observed, digest.hexdigest()


def read_campaign(directory: Path, verify_ledgers: bool = False, *, freeze_manifest: Path | None = None):
    """Read the locked matrix and, on request, reconcile every ledger."""
    rows, owners, hashes = [], {}, {}
    freeze = None
    files, policies = runner._provenance_sources(runner._optional_solvers())
    reference = dict(hashes={p.name for p in files}, method_hashes={p.__name__ for p in policies})
    legacy = set()
    for cell in generate_study1_cells():
        key = cell["id"]
        path = directory / (key + ".json")
        raw = path.read_bytes()
        hashes[path.name] = sha256(raw).hexdigest()
        row = json.loads(raw)
        expected = dict(cell=cell, status="complete", failures=0, matrix=CELL_DIGEST,
                        base_commit=runner.BASE_COMMIT, missing_solvers=[])
        for field, value in expected.items():
            if row.get(field) != value:
                raise ValueError(f"{path}: invalid {field}")
        mode, n = row.get("mode"), row.get("roots")
        if mode not in ("dry", "eval") or row.get("namespace") != runner.NAMESPACES[mode]:
            raise ValueError(f"{path}: invalid mode or namespace")
        if type(n) is not int or n <= 0 or (mode == "eval" and n != cell["roots"]):
            raise ValueError(f"{path}: invalid root count")
        if rows:
            for field in ("namespace", "method_commit", "hashes", "method_hashes", "python", "numpy"):
                if row.get(field) != rows[0].get(field):
                    raise ValueError(f"{path}: inconsistent {field}")
            if mode == "dry" and n != rows[0]["roots"]:
                raise ValueError(f"{path}: dry root override must be uniform")
        elif mode == "eval" or freeze_manifest is not None:
            freeze, owners = _verified_freeze(
                directory, freeze_manifest or directory / runner.FREEZE_MANIFEST, row.get("hashes"))
        _check_provenance(row, reference, owners, freeze)
        if _check_arms(row):
            legacy.add(key)
        rows.append(row)

    design = runner.verify_branch_counts()
    observed = None
    if verify_ledgers or legacy:
        expected = {directory / (row["cell"]["id"] + ".jsonl") for row in rows}
        difference = set(directory.rglob("*.jsonl")) ^ expected
        if difference:
            raise ValueError(f"Missing or unexpected ledger: {min(difference)}")
        counts = {panel: Counter() for panel in runner.BRANCHES}
        for row in rows:
            key, panel = row["cell"]["id"], row["cell"]["panel"]
            path = directory / (key + ".jsonl")
            branch, hashes[path.name] = _verify_ledger(path, row, key in legacy)
            if panel in counts:
                counts[panel][branch] += 1
        observed = {p: tuple(counts[p][k] for k in labels) for p, labels in runner.BRANCHES.items()}
        if observed != design:
            raise ValueError("Observed ledger branches differ from the frozen design")
    evidence = dict(archive_sha256=hashes, ledgers_verified=observed is not None,
                    branch_counts_verified=dict(design=design, observed=observed))
    if freeze is not None:
        evidence["dev_freeze_digest"] = freeze["freeze_digest"]
    return rows, evidence


def _check_deployment(directory, row, files):
    """Reproduce inspect.getsource hashes without importing archived code."""
    deployment = directory / "deployment"
    marker = (deployment / "DEPLOYED_COMMIT.txt").read_text(encoding="ascii").strip()
    if marker != row["method_commit"]:
        raise ValueError("Deployment commit differs from the campaign")
    for path in deployment.rglob("*"):
        if path.is_file():
            files[str(path.relative_to(directory))] = sha256_file(path)
    methods = {}
    for name, digest in row["hashes"].items():
        matches = list((deployment / "src").rglob(name))
        if len(matches) != 1 or files[str(matches[0].relative_to(directory))] != digest:
            raise ValueError(f"Deployment hash mismatch for {name}")
        source = matches[0].read_text(encoding="utf-8")
        lines = source.splitlines(keepends=True)
        for node in ast.parse(source).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in row["method_hashes"]:
                start = node.decorator_list[0].lineno if node.decorator_list else node.lineno
                body = "".join(lines[start - 1:node.end_lineno])
                methods[node.name] = sha256(body.encode()).hexdigest()
    if methods != row["method_hashes"]:
        raise ValueError("Deployment method hashes differ from the campaign")


def provenance_manifest(directory: Path, rows: list[dict], evidence: dict) -> dict:
    """Bind the checked files and the historical deployment when archived."""
    first = rows[0]
    if first["mode"] == "dry" and not evidence["ledgers_verified"]:
        raise ValueError("A dry preflight manifest requires --verify-ledgers")
    files = evidence["archive_sha256"].copy()
    for path in directory.rglob("*.jsonl"):
        name = str(path.relative_to(directory))
        if name not in files:
            files[name] = sha256_file(path)
    for path in (directory / "shards").glob("*.json"):
        files[str(path.relative_to(directory))] = sha256_file(path)
    for name in ("dry_profile.json", "dry_profile.md", "eval_cell_order.json",
                 "study1_eval_report.json", "study1_eval_report.md"):
        if (directory / name).exists():
            files[name] = sha256_file(directory / name)

    deployment = directory / "deployment"
    docs = Path(__file__).resolve().parents[3] / "docs"
    if deployment.exists():
        _check_deployment(directory, first, files)
        docs = deployment / "docs"
    hosts = Counter()
    for row in rows:
        hosts.update(row["hosts"])
    manifest = dict(
        commit_sha=first["method_commit"], base_commit=first["base_commit"],
        matrix_digest=CELL_DIGEST, mode=first["mode"], namespace=first["namespace"],
        seed_namespaces=dict(**runner.NAMESPACES, bootstrap=BOOTSTRAP_NAMESPACE,
                             eval_lock_rule="Locked unless --unlock-eval follows verified development freeze"),
        amendment_v1_1_sha256=sha256_file(docs / "PHASE1_STUDY1_PREREGISTRATION_AMENDMENT_V1_1.md"),
        preregistration_sha256=sha256_file(docs / "PHASE1_STUDY1_PREREGISTRATION.md"),
        document_source="deployment/docs" if deployment.exists() else "analysis checkout",
        python=first["python"], numpy=first["numpy"], hosts=hosts,
        file_hashes=first["hashes"], method_hashes=first["method_hashes"],
        cell_run_ids={row["cell"]["id"]: row["run_id"] for row in rows},
        cell_count=len(rows), roots=sum(hosts.values()), failures=0,
        minimum_ties=sum(row["minimum_ties"] for row in rows),
        ledgers_verified=evidence["ledgers_verified"],
        branch_counts_verified=evidence["branch_counts_verified"], archive_sha256=files,
    )
    if "dev_freeze_digest" in evidence:
        manifest["dev_freeze_digest"] = evidence["dev_freeze_digest"]
    return manifest
