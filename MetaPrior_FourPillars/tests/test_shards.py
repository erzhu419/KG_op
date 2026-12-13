"""Regression checks for overlapping publishers and checksummed, invalid blocks."""
import hashlib
import json
import os
import re

import pytest

from metaprior_var import shards
from metaprior_var.benchmarks import run_block
from metaprior_var.summary import summarize


@pytest.fixture(scope="module")
def smoke():
    rows = run_block("sign_reversal", 0, smoke=True)
    return shards.encode(shards.pack("sign_reversal", 0, True, rows))


@pytest.fixture(scope="module")
def allocation_smoke():
    rows = run_block("allocation_sqrt2b", 0, smoke=True)
    return shards.encode(shards.pack("allocation_sqrt2b", 0, True, rows))


@pytest.fixture
def path(tmp_path):
    return tmp_path / shards.filename("sign_reversal", 0, True)


def test_complete_shard_and_duplicate_range(path, smoke):
    data = json.loads(smoke)
    fingerprint = data["config_fingerprint"]
    assert re.fullmatch("[a-f0-9]{64}", fingerprint)
    next_block = shards.pack("sign_reversal", 1, True, data["rows"][::-1])
    assert next_block["config_fingerprint"] == fingerprint
    assert shards.config_fingerprint("sign_reversal", False) != fingerprint
    shards.atomic_write(path, smoke)
    assert shards.completed(path)
    assert list(shards.load_shards(path.parent)) == [data]
    assert summarize([data])["shards"] == 1
    duplicate = path.parent / "retry" / path.name
    duplicate.parent.mkdir()
    duplicate.write_text(smoke)
    with pytest.raises(ValueError, match="duplicate"):
        list(shards.load_shards(path.parent))


@pytest.mark.parametrize("damage", [
    lambda s: s.update(config_fingerprint="0" * 64),
    lambda s: s.pop("config_fingerprint"),
    lambda s: s.update(version=1),
    lambda s: s["rows"].pop(),
    lambda s: s["rows"][1].update(cell=s["rows"][0]["cell"]),
    lambda s: s["rows"][1]["cell"].update(N=17),
    lambda s: s["rows"][1].update(archive_hash="0" * 64),
    lambda s: s["rows"][1]["mse"].pop("Signed1SlopeGammaReg"),
    lambda s: s["rows"][1]["mse_clipped"].pop("Signed2SlopeGammaReg"),
    lambda s: s["rows"][1]["mse_clipped"].update(Fake=0.0),
    lambda s: s["rows"][1].pop("mse_clipped"),
    lambda s: s["rows"][1]["protected"]["Protected"]["bounds"].pop(),
    lambda s: s["rows"][1]["mse"].update(GammaEB=-1.0),
], ids=["stale", "legacy", "version", "incomplete", "duplicate", "fabricated",
        "mismatched-archive", "missing-method", "missing-clipped-method", "extra-method", "missing-metric",
        "short-vector", "negative-loss"])
def test_reject_rechecksummed_shard(path, smoke, damage):
    data = json.loads(smoke)
    damage(data)
    del data["sha256"]
    data["sha256"] = hashlib.sha256(shards.encode(data).encode()).hexdigest()
    path.write_text(shards.encode(data))
    assert not shards.completed(path)
    with pytest.raises(ValueError):
        list(shards.load_shards(path.parent))
    with pytest.raises(ValueError):
        summarize([data])


@pytest.mark.parametrize("damage", [
    lambda row: row.pop("mse_clipped"),
    lambda row: row["mse_clipped"].pop("DecodedLog"),
    lambda row: row["mse_clipped"].update(Fake=0.0),
    lambda row: row["mse_clipped"].update(GammaEB=-1.0),
    lambda row: row["mse_clipped"].update(TargetOnlyOAK=False),
    lambda row: row["mse_clipped"].update(DecodedGamma=0),
    lambda row: row["mse_clipped"].update(DecodedLog=row["mse"]["DecodedLog"] + 0.01),
], ids=["missing-panel", "missing-method", "extra-method", "negative", "bool", "integer", "increased"])
def test_reject_rechecksummed_allocation_panel(tmp_path, allocation_smoke, damage):
    experiment = "allocation_sqrt2b"
    rows = json.loads(allocation_smoke)["rows"]
    damage(rows[0])
    data = shards.pack(experiment, 0, True, rows)
    path = tmp_path / shards.filename(experiment, 0, True)
    path.write_text(shards.encode(data))
    assert not shards.completed(path)
    with pytest.raises(ValueError):
        summarize([data])


def test_allocation_panel_integrity(tmp_path, allocation_smoke):
    data = json.loads(allocation_smoke)
    path = tmp_path / shards.filename("allocation_sqrt2b", 0, True)
    path.write_text(allocation_smoke)
    assert shards.completed(path)
    for value in (0.0, float("nan"), float("inf")):
        data["rows"][0]["mse_clipped"]["GammaEB"] = value
        path.write_text(json.dumps(data))
        assert not shards.completed(path)
        with pytest.raises(ValueError):
            shards.validate(data)


def test_invalid_json_checksum_and_filename(path, smoke):
    damaged = json.loads(smoke)
    damaged["rows"][0]["mse"]["GammaEB"] += 1
    with pytest.raises(ValueError, match="checksum"):
        summarize([damaged])
    for text in (smoke[:-1], '{"block":0,' + smoke[1:], shards.encode(damaged)):
        path.write_text(text)
        assert not shards.completed(path)
        with pytest.raises(ValueError):
            list(shards.load_shards(path.parent))
    wrong = path.with_name(shards.filename("sign_reversal", 1, True))
    wrong.write_text(smoke)
    assert not shards.completed(wrong)


def test_audit_forgery_with_correct_full_row_count(tmp_path):
    rows = [dict(cell={"fabricated": i}, mse={"GammaEB": 0.}) for i in range(16)]
    data = shards.pack("partial_transfer", 0, False, rows)
    path = tmp_path / shards.filename("partial_transfer", 0, False)
    path.write_text(shards.encode(data))
    assert not shards.completed(path)
    with pytest.raises(ValueError, match="cell"):
        list(shards.load_shards(tmp_path))
    with pytest.raises(ValueError, match="cell"):
        summarize([data])


@pytest.mark.parametrize("retry_host", ["host1", "host2"])
def test_interleaved_same_pid_publication(path, monkeypatch, retry_host):
    # Retry just before the first rename, with the first temporary file still open to races.
    hosts = iter(("host1", retry_host))
    monkeypatch.setattr(shards.socket, "gethostname", lambda: next(hosts))
    fsync, replace = os.fsync, os.replace
    synced, names = [], []

    def sync(fd):
        stat = os.fstat(fd)
        synced.append((stat.st_ino, stat.st_size))
        fsync(fd)

    def publish(tmp, dest):
        assert tmp.parent == path.parent and dest == path
        assert synced.pop() == (tmp.stat().st_ino, len(b"data1\n"))
        host = retry_host if names else "host1"
        prefix = re.escape(f".{path.name}.{host}.{os.getpid()}.")
        assert re.fullmatch(prefix + r"[0-9a-f]{32}\.tmp", tmp.name)
        names.append(tmp)
        if len(names) == 1:
            shards.atomic_write(path, "data2")
            assert path.read_text() == "data2\n"
        replace(tmp, dest)

    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(os, "replace", publish)
    shards.atomic_write(path, "data1")
    assert len(set(names)) == 2 and path.read_text() == "data1\n"
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("failure", ["fsync", "replace"])
def test_failed_write_preserves_old_file_and_cleans_temp(path, monkeypatch, failure):
    def fail(*args):
        raise OSError("interrupted")

    path.write_text("old")
    monkeypatch.setattr(os, failure, fail)
    with pytest.raises(OSError, match="interrupted"):
        shards.atomic_write(path, "new")
    assert path.read_text() == "old" and list(path.parent.iterdir()) == [path]


def test_exclusive_claim_blocks_retries_and_summary_until_release(path):
    with pytest.raises(OSError, match="interrupted"):
        with shards.claim(path):
            with pytest.raises(RuntimeError, match="claimed"):
                with shards.claim(path):
                    pytest.fail("two owners")
            with pytest.raises(RuntimeError, match="claim"):
                list(shards.load_shards(path.parent))
            raise OSError("interrupted")
    with shards.claim(path):
        pass
    assert not list(path.parent.iterdir())
