import subprocess

import pytest

from src.utils.model_assets import MIN_WEIGHT_BYTES, ensure_model_assets, weight_ok

GOOD = b"PK\x03\x04" + b"0" * MIN_WEIGHT_BYTES


def _setup(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "ensure_models.py").write_text("")
    models = tmp_path / "data" / "models"
    models.mkdir(parents=True)
    return models


def _ok(cmd, **kw):
    return subprocess.CompletedProcess(cmd, 0)


def test_valid_weight_skips_download(tmp_path):
    w = _setup(tmp_path) / "yolo11n.pt"
    w.write_bytes(GOOD)

    def boom(*a, **k):
        raise AssertionError("must not run")

    ensure_model_assets([w], tmp_path, run=boom, log=lambda *_: None)


def test_missing_weight_triggers_setup(tmp_path):
    w = _setup(tmp_path) / "yolo11n.pt"
    calls = []

    def fake(cmd, **kw):
        calls.append(cmd)
        w.write_bytes(GOOD)
        return _ok(cmd)

    ensure_model_assets([w], tmp_path, run=fake, log=lambda *_: None)
    assert calls and w.read_bytes() == GOOD


def test_html_error_page_is_redownloaded(tmp_path):
    w = _setup(tmp_path) / "yolo11n.pt"
    w.write_bytes(b"<html>404</html>")
    assert weight_ok(w) is False


def test_setup_that_creates_nothing_raises(tmp_path):
    w = _setup(tmp_path) / "yolo11n.pt"
    with pytest.raises(RuntimeError, match="still unusable"):
        ensure_model_assets([w], tmp_path, run=lambda c, **k: _ok(c), log=lambda *_: None)


def test_failed_setup_raises(tmp_path):
    w = _setup(tmp_path) / "yolo11n.pt"

    def bad(c, **k):
        return subprocess.CompletedProcess(c, 3)

    with pytest.raises(RuntimeError, match="exit code 3"):
        ensure_model_assets([w], tmp_path, run=bad, log=lambda *_: None)


def test_check_disagreement_raises(tmp_path):
    w = _setup(tmp_path) / "odd.pt"
    w.write_bytes(b"x" * (MIN_WEIGHT_BYTES + 10))
    with pytest.raises(RuntimeError, match="disagree"):
        weight_ok(w)


def test_paths_outside_models_dir_are_ignored(tmp_path):
    _setup(tmp_path)
    other = tmp_path / "elsewhere.pt"

    def boom(*a, **k):
        raise AssertionError("must not run")

    ensure_model_assets([other], tmp_path, run=boom, log=lambda *_: None)
