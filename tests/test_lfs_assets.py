import hashlib
import subprocess

import pytest

from src.utils.lfs_assets import ensure_lfs_assets, read_pointer

REAL = b"x" * 4096
OID = hashlib.sha256(REAL).hexdigest()
POINTER = (
    f"version https://git-lfs.github.com/spec/v1\noid sha256:{OID}\nsize {len(REAL)}\n"
).encode()


def _done(cmd, rc=0):
    return subprocess.CompletedProcess(cmd, rc, "", "")


def test_pointer_detected(tmp_path):
    f = tmp_path / "a.pt"
    f.write_bytes(POINTER)
    info = read_pointer(f)
    assert info is not None and info.oid == OID and info.size == len(REAL)


def test_real_file_not_pointer(tmp_path):
    f = tmp_path / "a.pt"
    f.write_bytes(REAL)
    assert read_pointer(f) is None


def test_disagreement_raises(tmp_path):
    f = tmp_path / "tiny.bin"
    f.write_bytes(b"hi")
    with pytest.raises(RuntimeError, match="disagree"):
        read_pointer(f)


def test_pull_replaces_pointer_and_verifies(tmp_path):
    f = tmp_path / "a.pt"
    f.write_bytes(POINTER)
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if cmd[:3] == ["git", "lfs", "pull"]:
            f.write_bytes(REAL)
        return _done(cmd)

    ensure_lfs_assets([f], tmp_path, run=fake_run, log=lambda *_: None)
    assert any(c[:3] == ["git", "lfs", "pull"] for c in calls)
    assert f.read_bytes() == REAL


def test_failed_pull_raises(tmp_path):
    f = tmp_path / "a.pt"
    f.write_bytes(POINTER)
    with pytest.raises(RuntimeError, match="mismatch"):
        ensure_lfs_assets([f], tmp_path, run=lambda c, **k: _done(c), log=lambda *_: None)


def test_real_file_skips_git(tmp_path):
    f = tmp_path / "a.pt"
    f.write_bytes(REAL)

    def boom(*a, **k):
        raise AssertionError("git must not run")

    ensure_lfs_assets([f], tmp_path, run=boom, log=lambda *_: None)
