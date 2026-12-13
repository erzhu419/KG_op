"""Study 3 deployments, independent decoder verification and atomic replay records."""
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np
import scipy

from . import controls as ctl
from . import protocol as p
from .protocol import protocol_sha256, study3_producer_digest
from .summary import archive_error_bound


def _truth(cell, draw, g, *, mode="smoke"):
    pair = p.generator(cell, draw, "target_pair", mode=mode).integers(p.D)
    sign = 2 * p.generator(cell, draw, "target_sign", mode=mode).integers(2) - 1
    return g[pair], sign


def _deployment(L, C, draw, *, mode="smoke"):
    cell = p.cell_id(L, C)
    if C == p.B_T:
        # Integrate the archive out via (7) *before* revealing the menu.
        def construct():
            return {m: archive_error_bound(m) for m in (p.M, p.REFERENCE_M)}

        _, menu = p.delayed_reveal(construct, L, draw, mode=mode)
    else:
        menu = p.make_menu(L, cell, draw, mode=mode)
    special, sign = _truth(cell, draw, menu.g, mode=mode)
    order = p.generator(cell, draw, "tie_order", mode=mode).permutation(menu.L)
    return menu, special, sign, order


class _MenuStreams:
    """Memoize addressed prefixes on the simulator side of the oracle.

    Most groups need few visits. Double a prefix only when a paid query
    reaches its end. Each policy has its own visit counts.
    """
    def __init__(self, cell, draws, L, C, *, mode):
        self.cell, self.draws, self.mode = cell, draws, mode
        self.rows = np.arange(len(draws))
        self.end = np.zeros((len(draws), L), dtype=int)
        self.values = np.empty((len(draws), L, C))
        self.initial = max(4, 2 * math.ceil(C / L))

    def __call__(self, groups, visits):
        for i in np.flatnonzero(visits >= self.end[self.rows, groups]):
            m, t = groups[i], visits[i]
            end = min(self.values.shape[-1], max(self.initial, 2 * t))
            self.values[i, m, t:end] = p.normals(
                self.cell, self.draws[i], f"menu_group_{m}", t, end - t, mode=self.mode)
            self.end[i, m] = end
        return self.values[self.rows, groups, visits]


def _bit_stream(rule):
    return "cube_iid_probes" if rule == "cube_iid_map" else "cube_greedy_tiebits"


def _scalar(cell, draw, C, deployment, rules, *, mode):
    menu, special, sign, order = deployment

    def normal(stream, t):
        return p.normals(cell, draw, stream, t, 1, mode=mode)[0]

    for rule in rules:
        cube = rule in p.CUBE_CONTROLS
        oracle = ctl.CostedTargetOracle(menu.L, C, order, special, sign, normal,
                                        menu_matrix=menu.matrix if cube else None)
        policy = getattr(ctl, rule)
        if cube:
            def bits(t):
                return p.probe_bits(cell, draw, _bit_stream(rule), t, 1, mode=mode)[0]
            choice = policy(oracle, bits)
        else:
            choice = policy(oracle)
        yield rule, np.array([choice]), oracle.calls_used


def _batched(cell, draws, C, deployments, rules, *, mode):
    menus, special, sign, order = map(list, zip(*deployments))
    L = menus[0].L
    if rules == p.CUBE_CONTROLS:
        matrix = np.stack([menu.matrix for menu in menus])
        shocks = np.stack([p.normals(cell, w, "cube_obs", 0, C, mode=mode) for w in draws])

        def normal(stream, t):
            if stream != "cube_obs":
                raise ValueError(stream)
            return shocks[:, t]
    else:
        matrix = None
        normal = _MenuStreams(cell, draws, L, C, mode=mode)
    for rule in rules:
        oracle = ctl.CostedTargetOracle(L, C, order, np.array(special), np.array(sign),
                                        normal, menu_matrix=matrix)
        bits = None
        if matrix is not None:
            coins = np.stack([p.probe_bits(cell, w, _bit_stream(rule), 0, C, mode=mode)
                              for w in draws])
            def bits(t):
                return coins[:, t]
        yield rule, ctl.run_batched(oracle, rule, bits), oracle.calls_used


def run_cell(L, C, draw_start, draw_end, *, cube=False, scalar=False, mode="smoke",
             on_complete=None):
    """Report block sizes only after all rules in the cell have finished."""
    p.validate_mode(mode)
    if (L, C) not in ((p.CUBE_CELL,) if cube else p.MENU_CELLS):
        raise ValueError("unregistered cell")
    if not 0 <= draw_start < draw_end <= p.N_DRAWS:
        raise ValueError("invalid draw range")
    rules = p.CUBE_CONTROLS if cube else p.MENU_CONTROLS
    cell = p.cell_id(L, C)
    n = draw_end - draw_start
    results = {name: dict(choices=np.empty(n, np.uint8), regrets=np.empty(n, np.int8), calls=0)
               for name in rules}
    block = 1 if scalar else 256
    for start in range(draw_start, draw_end, block):
        draws = range(start, min(draw_end, start + block))
        deployments = [_deployment(L, C, w, mode=mode) for w in draws]
        special, sign = np.array([row[1:3] for row in deployments]).T
        policies = (_scalar(cell, start, C, deployments[0], rules, mode=mode) if scalar
                    else _batched(cell, draws, C, deployments, rules, mode=mode))
        segment = slice(start - draw_start, draws.stop - draw_start)
        for rule, choice, used in policies:
            if used != C or np.any((choice < 0) | (choice >= L)):
                raise RuntimeError(f"invalid decision or call count for {rule}")
            results[rule]["choices"][segment] = choice
            results[rule]["regrets"][segment] = ctl.regret(choice, special, sign)
            results[rule]["calls"] += used * len(draws)
        if on_complete is not None:
            on_complete(len(draws))
    return results


def archive_scales(m):
    return np.exp(0.5 * (-1.) ** np.arange(m))


def archive_map_scores(design, variances):
    """Invariant log MAP scores, integrating one fair polarity per task (2)."""
    values = np.asarray(variances, dtype=np.longdouble)
    if (values.ndim != 2 or design.shape != (*values.shape, p.D)
            or not np.all(np.isfinite(values) & (values > 0))):
        raise ValueError("invalid archive")
    proportions = values / values.sum(axis=1, keepdims=True)
    # exp(-s b v) = cosh(b) - s v sinh(b). Accumulate in extended precision.
    column = (proportions[..., None] * design).sum(axis=1)
    b = np.longdouble(p.B)
    shift = p.A * b * design.sum(axis=1)
    total = p.A * values.shape[1]
    cosh, sinh = np.cosh(b), np.sinh(b)
    plus = -shift - total * np.log(cosh - sinh * column)
    minus = shift - total * np.log(cosh + sinh * column)
    return np.asarray((np.logaddexp(plus, minus) - np.log(np.longdouble(2))).sum(axis=0),
                      dtype=float)


def archive_sample(m, draw, *, mode="smoke"):
    """Sample unbiased Gaussian variances directly from their exact Gamma law."""
    cell = f"archive_check_M{m}"

    def rng(name):
        return p.generator(cell, draw, name, mode=mode)

    pair = rng("archive_pair").integers(p.D)
    signs = 2 * rng("archive_signs").integers(2, size=(m, 1)) - 1
    # The disjoint Walsh columns of iid observed cube rows are iid fair signs.
    design = 2 * rng("archive_design").integers(2, size=(m, p.N, p.D), dtype=np.int8) - 1
    ratio = rng("variance_ratio").gamma(p.A, 1 / p.A, size=(m, p.N))
    # Keep guard digits through task rescaling and normalization.
    scales = archive_scales(m).astype(np.longdouble)
    values = scales[:, None] * np.exp(signs * p.B * design[:, :, pair]) * ratio
    return pair, design, values


def _bit_string(bits):
    return (np.asarray(bits, dtype=np.uint8) + ord("0")).tobytes().decode("ascii")


def decoder_check(*, mode="smoke", on_complete=None):
    """Count a draw as complete only after checking both archive sizes."""
    p.validate_mode(mode)
    errors = {p.M: [], p.REFERENCE_M: []}
    for w in range(p.CHECK_DRAWS):
        for m, bits in errors.items():
            pair, design, values = archive_sample(m, w, mode=mode)
            scores = archive_map_scores(design, values)
            order = p.generator(f"archive_check_M{m}", w, "tie_order", mode=mode).permutation(p.D)
            bits.append(order[scores[order].argmax()] != pair)
        if on_complete is not None:
            on_complete(1)
    rows = [dict(M=m, errors=int(sum(bits)), regrets=_bit_string(bits))
            for m, bits in errors.items()]
    return dict(code_verification_only=True, n_draws=p.CHECK_DRAWS, results=rows)


def _encode(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True)


def _digest(value):
    return sha256(_encode(value).encode()).hexdigest()


def _unique_fields(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate JSON field")
    return obj


def _read(path):
    obj = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)
    if not isinstance(obj, dict):
        raise ValueError(f"expected JSON object in {path}")
    return obj


def atomic_write(path, text, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as f:
        try:
            f.write(text.rstrip() + "\n")
            f.close()
            if exclusive:
                # Atomic create-if-absent even when duplicate jobs finish together.
                os.link(f.name, path)
            else:
                os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def _sealed(record):
    return dict(record, checksum=_digest(record))


def write_record(path, record):
    atomic_write(path, _encode(_sealed(record)), exclusive=True)


def read_record(path):
    record = _read(Path(path))
    if record.pop("checksum", None) != _digest(record):
        raise ValueError(f"checksum mismatch in {path}")
    return record


def _valid_revision(commit, dirty):
    return (isinstance(commit, str) and re.fullmatch("(?:[0-9a-f]{40}|[0-9a-f]{64})", commit)
            and type(dirty) is bool)


def producer_provenance():
    """A source-only manifest can never override an actual checkout."""
    digest = study3_producer_digest()
    commit, dirty = "unknown", None
    has_git = any((dir_ / ".git").exists() for dir_ in (p.ROOT, *p.ROOT.parents))
    if has_git:
        def git(*args):
            return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=p.ROOT,
                                           stderr=subprocess.DEVNULL, timeout=10).strip()
        try:
            commit = git("rev-parse", "HEAD").decode("ascii")
            dirty = bool(git("status", "--porcelain", "--untracked-files=normal"))
        except (OSError, subprocess.SubprocessError):
            commit, dirty = "unknown", None
    else:
        path = p.ROOT / "src/metaprior_study3/PRODUCER_MANIFEST.json"
        if path.exists():
            manifest = _read(path)
            commit, dirty = manifest.get("git_commit"), manifest.get("git_dirty")
            if (manifest.get("study3_producer_digest") != digest
                    or not _valid_revision(commit, dirty)):
                raise ValueError("stale or invalid Study 3 PRODUCER_MANIFEST.json")
    return dict(study_id=p.STUDY_ID, protocol_sha256=protocol_sha256(),
                study3_producer_digest=digest, git_commit=commit, git_dirty=dirty,
                python_version=platform.python_version(), numpy_version=np.__version__,
                scipy_version=scipy.__version__)


_SOURCE = ("study_id", "protocol_sha256", "study3_producer_digest")
_VERSIONS = ("python_version", "numpy_version", "scipy_version")
_PROVENANCE = (*_SOURCE, "git_commit", "git_dirty", *_VERSIONS)
_HOSTS = tuple(f"node{i:03d}" for i in range(1, 7))


def _require_fields(record, expected, *, variable=()):
    """Exact schema, including JSON scalar types inside nested arrays."""
    for key, value in expected.items():
        if key not in record or _encode(record[key]) != _encode(value):
            raise ValueError(f"missing or inconsistent {key}")
    if set(record) != set(expected).union(variable):
        raise ValueError("unexpected or missing record fields")


def _run_spec(provenance, num_shards, smoke, hosts):
    n = p.SMOKE_DRAWS if smoke else p.N_DRAWS
    if type(num_shards) is not int or not 1 <= num_shards <= n:
        raise ValueError("invalid shard count")
    for name in _VERSIONS:
        version = provenance[name]
        if not isinstance(version, str) or not version.strip():
            raise ValueError(f"invalid {name}")
    if not smoke:
        if (provenance["git_dirty"] is not False
                or not _valid_revision(provenance["git_commit"], False)):
            raise ValueError("official freeze requires git_dirty=False and a full Git revision")
        if (not isinstance(hosts, list) or not hosts
                or not all(isinstance(h, str) and re.fullmatch("[A-Za-z0-9_-]+", h) for h in hosts)
                or len(set(hosts)) != len(hosts)):
            raise ValueError("invalid approved_hosts")
    spec = dict(provenance, mode="smoke" if smoke else "official", num_shards=num_shards,
                n_draws=n, check_draws=p.CHECK_DRAWS, risks=[list(row) for row in p.RISKS],
                alpha=p.ALPHA, materiality=p.MATERIALITY, family_size=p.FAMILY_SIZE,
                approved_hosts=hosts)
    return dict(spec, run_manifest_sha256=_digest(spec))


def build_freeze_manifest(num_shards, *, python_version=None, numpy_version=None,
                          scipy_version=None, approved_hosts=None):
    """Seal a clean producer and the intended cluster runtime before outcomes."""
    provenance = producer_provenance().copy()
    for key, override in zip(_VERSIONS, (python_version, numpy_version, scipy_version)):
        if override is not None:
            provenance[key] = override
    hosts = _HOSTS if approved_hosts is None else approved_hosts
    if isinstance(hosts, (tuple, list)):
        hosts = list(hosts)
    return _sealed(_run_spec(provenance, num_shards, False, hosts))


def write_freeze_manifest(path, num_shards, **kwargs):
    manifest = build_freeze_manifest(num_shards, **kwargs)
    atomic_write(path, _encode(manifest), exclusive=True)
    return Path(path)


def _run_plan(smoke, manifest_path, num_shards=None, *, replay=False):
    """Only the independent freeze can supply official revision and dependencies."""
    if type(smoke) is not bool:
        raise ValueError("smoke must be a boolean")
    if smoke:
        if manifest_path is not None:
            raise ValueError("smoke runs cannot use an official manifest")
        provenance = producer_provenance()
        spec = _run_spec(provenance, num_shards, True, [])
    else:
        if manifest_path is None or not Path(manifest_path).is_file():
            raise ValueError("official production and replay require --manifest")
        spec = read_record(manifest_path)
        provenance = {key: spec.get(key) for key in _PROVENANCE}
        expected = _run_spec(provenance, spec.get("num_shards"), False, spec.get("approved_hosts"))
        _require_fields(spec, expected)
        live = producer_provenance()
        for name in _SOURCE if replay else _PROVENANCE:
            if _encode(live.get(name)) != _encode(provenance[name]):
                raise ValueError(f"freeze manifest disagrees with live {name}")
        if not replay and socket.gethostname().split(".")[0] not in spec["approved_hosts"]:
            raise ValueError("unapproved host for official production")
        if num_shards is not None and (type(num_shards) is not int or num_shards != spec["num_shards"]):
            raise ValueError("num_shards disagrees with freeze manifest")
    return dict(provenance, mode=spec["mode"], smoke=smoke, n_draws=spec["n_draws"],
                num_shards=spec["num_shards"], run_manifest_sha256=spec["run_manifest_sha256"],
                freeze_manifest_sha256=None if smoke else _digest(spec))


def _range(plan, k):
    n, count = plan["n_draws"], plan["num_shards"]
    if type(k) is not int or not 0 <= k < count:
        raise ValueError("invalid shard index")
    return dict(shard_index=k, draw_start=k * n // count, draw_end=(k + 1) * n // count)


def shard_name(index, smoke):
    return ("smoke_" if smoke else "") + f"shard_{index:05d}.json"


def _check_name(smoke):
    return "smoke_code_check.json" if smoke else "code_check.json"


@contextmanager
def _attempt(path, record, size):
    """An exclusive reservation survives abrupt termination and bars all retries."""
    completed = 0

    def advance(count):
        nonlocal completed
        completed += count

    write_record(path, dict(record, status="in_progress", completed_draws=0, failed_draws=size))
    try:
        yield advance
        final = dict(record, status="completed", completed_draws=size, failed_draws=0)
        atomic_write(path, _encode(_sealed(final)))
    except BaseException as error:
        failed = dict(record, status="failed", completed_draws=completed,
                      failed_draws=size - completed, failure=repr(error))
        atomic_write(path, _encode(_sealed(failed)))
        raise


def run_shard(out_dir, shard_index, num_shards, *, smoke=False, manifest_path=None):
    if type(shard_index) is not int or type(num_shards) is not int:
        raise ValueError("invalid shard index or count")
    path = Path(out_dir) / shard_name(shard_index, smoke)
    if path.exists():
        raise FileExistsError(f"preserve existing run record: {path}")
    plan = _run_plan(smoke, manifest_path, num_shards)
    record = dict(plan, **_range(plan, shard_index), risks=[])
    start, end = record["draw_start"], record["draw_end"]
    with _attempt(path, record, end - start) as advance:
        for L, C, cube in [(*cell, False) for cell in p.MENU_CELLS] + [(*p.CUBE_CELL, True)]:
            # A draw is complete only when it has results for all 29 risks.
            results = run_cell(L, C, start, end, cube=cube, mode=plan["mode"],
                               on_complete=advance if cube else None)
            for rule, result in results.items():
                bits = _bit_string(result["regrets"])
                record["risks"].append(dict(L=L, C=C, control=rule, calls=result["calls"],
                                            choices=result["choices"].tobytes().hex(),
                                            errors=bits.count("1"), regrets=bits))
        record["total_calls"] = sum(r["calls"] for r in record["risks"])
    return path


def run_code_check(out_dir, *, smoke=False, manifest_path=None, num_shards=None):
    path = Path(out_dir) / _check_name(smoke)
    if path.exists():
        raise FileExistsError(f"preserve existing run record: {path}")
    if smoke and num_shards is None:
        num_shards = 1
    plan = _run_plan(smoke, manifest_path, num_shards)
    record = dict(plan, n_draws=p.CHECK_DRAWS, code_verification_only=True)
    with _attempt(path, record, p.CHECK_DRAWS) as advance:
        record.update(decoder_check(mode=plan["mode"], on_complete=advance))
    return path


def _verify_bits(row, size):
    bits = row.get("regrets")
    if (not isinstance(bits, str) or len(bits) != size or set(bits) - {"0", "1"}):
        raise ValueError("invalid regret bits")
    if type(row["errors"]) is not int or row["errors"] != bits.count("1"):
        raise ValueError("inconsistent errors")
    return bits


def _rows(record, name, length):
    rows = record.get(name)
    if (not isinstance(rows, list) or len(rows) != length
            or not all(isinstance(row, dict) for row in rows)):
        raise ValueError(f"invalid {name} table")
    return rows


def _read_check(path, plan):
    check = read_record(path)
    expected = dict(plan, code_verification_only=True, n_draws=p.CHECK_DRAWS,
                    failed_draws=0, completed_draws=p.CHECK_DRAWS, status="completed")
    _require_fields(check, expected, variable=("results",))
    for row, m in zip(_rows(check, "results", 2), (p.M, p.REFERENCE_M)):
        _require_fields(row, dict(M=m), variable=("errors", "regrets"))
        _verify_bits(row, p.CHECK_DRAWS)
    return check


def _replay_truth(L, C, start, end, *, mode="smoke"):
    cell = p.cell_id(L, C)
    return np.array([
        _truth(cell, w, np.arange(L) if L == p.D else p.pair_partition(L, cell, w, mode=mode),
               mode=mode)
        for w in range(start, end)
    ]).T


def _verify_risks(record, totals):
    start, end = record["draw_start"], record["draw_end"]
    size = end - start
    truths = {}
    calls = 0
    for row, total in zip(_rows(record, "risks", p.FAMILY_SIZE), totals):
        L, C, rule = total["L"], total["C"], total["control"]
        _require_fields(row, dict(L=L, C=C, control=rule, calls=size * C),
                        variable=("errors", "regrets", "choices"))
        bits = _verify_bits(row, size)
        encoded = row.get("choices")
        if (not isinstance(encoded, str) or len(encoded) != 2 * size
                or not re.fullmatch("[0-9a-f]+", encoded)):
            raise ValueError("invalid choice sequence")
        choices = np.frombuffer(bytes.fromhex(encoded), dtype=np.uint8)
        if (L, C) not in truths:
            truths[L, C] = _replay_truth(L, C, start, end, mode=record["mode"])
        special, sign = truths[L, C]
        # Independently evaluate the high-variance indicator in draw order.
        high = sign * (1 - 2 * (choices == special)) > 0
        if np.any(choices >= L) or bits != _bit_string(high):
            raise ValueError("choice, regret or draw pairing mismatch")
        total["errors"] += bits.count("1")
        total["calls"] += row["calls"]
        calls += row["calls"]
    if type(record["total_calls"]) is not int or record["total_calls"] != calls:
        raise ValueError("inconsistent total_calls")


def replay_shards(in_dir, *, smoke=False, manifest_path=None):
    """Verify complete input records against the selected run before reduction."""
    directory = Path(in_dir)
    check_path = directory / _check_name(smoke)
    files = sorted(path for path in directory.glob("*.json")
                   if path.name not in (check_path.name, "study3_summary.json")
                   and (manifest_path is None or path.absolute() != Path(manifest_path).absolute()))
    plan = _run_plan(smoke, manifest_path, len(files) if smoke else None, replay=True)
    count = plan["num_shards"]
    if [f.name for f in files] != [shard_name(k, smoke) for k in range(count)]:
        raise ValueError("missing, duplicate or unexpected shard")
    check = None
    if check_path.is_file():
        check = _read_check(check_path, plan)
    elif not smoke:
        raise ValueError("missing independent decoder code check")
    receipt = {} if check is None else {check_path.name: _digest(check)}
    totals = [dict(L=L, C=C, control=rule, errors=0, calls=0) for L, C, rule in p.RISKS]
    for k, path in enumerate(files):
        record = read_record(path)
        span = _range(plan, k)
        expected = dict(plan, **span, failed_draws=0, status="completed",
                        completed_draws=span["draw_end"] - span["draw_start"])
        _require_fields(record, expected, variable=("risks", "total_calls"))
        _verify_risks(record, totals)
        receipt[path.name] = _digest(record)
    return dict(provenance={name: plan[name] for name in _PROVENANCE}, n_draws=plan["n_draws"],
                mode=plan["mode"], num_shards=count, smoke=smoke,
                run_manifest_sha256=plan["run_manifest_sha256"],
                freeze_manifest_sha256=plan["freeze_manifest_sha256"],
                input_checksums=receipt, failed_draws=0, risks=totals, code_check=check)
