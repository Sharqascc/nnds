"""Tests for the environment bootstrap in main.py."""

import sys

import pytest

import main


def _only_missing(*names):
    return lambda name: name not in names


def test_nothing_missing(monkeypatch):
    monkeypatch.setattr(main, "_importable", lambda name: True)
    assert main.missing_modules() == []


def test_reports_missing_core_and_dev(monkeypatch):
    monkeypatch.setattr(main, "_importable", _only_missing("ultralytics", "syrupy"))
    assert sorted(main.missing_modules()) == ["syrupy", "ultralytics"]


def test_dev_modules_ignored_without_dev(monkeypatch):
    monkeypatch.setattr(main, "_importable", _only_missing("syrupy", "groq", "reportlab"))
    assert main.missing_modules(install_dev=False) == []


def test_every_declared_check_is_a_string():
    assert all(isinstance(n, str) and n for n in main._IMPORT_CHECKS + main._DEV_IMPORT_CHECKS)


def test_ensure_environment_skips_install_when_ready(monkeypatch):
    calls = []
    monkeypatch.setattr(main, "missing_modules", lambda **kw: [])
    monkeypatch.setattr(main, "install_requirements", lambda **kw: calls.append(kw))
    main.ensure_environment()
    assert calls == []


def test_ensure_environment_installs_once_when_missing(monkeypatch):
    state = {"missing": ["ultralytics"]}
    calls = []

    def fake_install(**kw):
        calls.append(kw)
        state["missing"] = []

    monkeypatch.setattr(main, "missing_modules", lambda **kw: list(state["missing"]))
    monkeypatch.setattr(main, "install_requirements", fake_install)
    main.ensure_environment(install_dev=False)
    assert calls == [{"install_dev": False}]


def test_ensure_environment_raises_if_still_missing(monkeypatch):
    monkeypatch.setattr(main, "missing_modules", lambda **kw: ["groq"])
    monkeypatch.setattr(main, "install_requirements", lambda **kw: None)
    with pytest.raises(RuntimeError, match="groq"):
        main.ensure_environment()


@pytest.mark.parametrize("dev, extras", [(True, ".[dev]"), (False, ".")])
def test_install_requirements_honours_install_dev(monkeypatch, dev, extras):
    cmds = []
    monkeypatch.setattr(main.subprocess, "run", lambda cmd, **kw: cmds.append(cmd))
    main.install_requirements(install_dev=dev)
    assert cmds[-1][-2:] == ["-e", extras]


class _Done:
    returncode = 0


@pytest.mark.parametrize("flags, expected", [([], True), (["--no-install-dev"], False)])
def test_reproduce_paper_bootstraps_before_running(monkeypatch, flags, expected):
    order = []
    monkeypatch.chdir(main.REPO_ROOT)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("PYTHONPATH", "")
    monkeypatch.setattr(
        main, "ensure_environment", lambda **kw: order.append(("env", kw["install_dev"]))
    )
    monkeypatch.setattr(main.subprocess, "run", lambda cmd, **kw: (order.append("run"), _Done())[1])
    assert main.main(["--reproduce-paper", *flags]) == 0
    assert order == [("env", expected), "run"]
