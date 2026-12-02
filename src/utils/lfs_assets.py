"""Detect Git LFS pointer files and fetch the real assets."""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

POINTER_MARKER = b"git-lfs.github.com/spec"
MIN_REAL_BYTES = 1024
_OID = re.compile(rb"^oid sha256:([0-9a-f]{64})\s*$", re.M)
_SIZE = re.compile(rb"^size (\d+)\s*$", re.M)


@dataclass(frozen=True)
class PointerInfo:
    oid: str | None
    size: int | None


def read_pointer(path: str | Path) -> PointerInfo | None:
    """Return PointerInfo if path is an LFS pointer, None if a real file.

    Three independent checks must agree; disagreement raises.
    """
    p = Path(path)
    actual = p.stat().st_size
    with p.open("rb") as fh:
        head = fh.read(512)
    oid_m, size_m = _OID.search(head), _SIZE.search(head)
    declared = int(size_m.group(1)) if size_m else None
    votes = (
        actual < MIN_REAL_BYTES,
        POINTER_MARKER in head,
        declared is not None and declared != actual,
    )
    if all(votes):
        return PointerInfo(oid_m.group(1).decode() if oid_m else None, declared)
    if not any(votes):
        return None
    raise RuntimeError(
        f"LFS pointer checks disagree for {p} "
        f"(small={votes[0]}, marker={votes[1]}, size_mismatch={votes[2]})"
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run(run: Callable, cmd: list[str], cwd: Path, log: Callable) -> None:
    done = run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if done.stdout:
        log(done.stdout.rstrip())
    if done.returncode != 0:
        raise RuntimeError(
            f"command failed ({done.returncode}): {' '.join(cmd)}\n{done.stderr}"
        )


def _ensure_git_lfs(run: Callable, repo_root: Path, log: Callable) -> None:
    probe = run(["git", "lfs", "version"], cwd=str(repo_root),
                capture_output=True, text=True)
    if probe.returncode != 0:
        log("      git-lfs missing; installing")
        _run(run, ["apt-get", "update", "-qq"], repo_root, log)
        _run(run, ["apt-get", "install", "-y", "-qq", "git-lfs"], repo_root, log)
    _run(run, ["git", "lfs", "install"], repo_root, log)


def ensure_lfs_assets(
    paths: Iterable[str | Path],
    repo_root: str | Path,
    run: Callable = subprocess.run,
    log: Callable = print,
) -> None:
    """Pull any listed file that is still an LFS pointer, then verify it."""
    root = Path(repo_root).resolve()
    pointers: dict[Path, PointerInfo] = {}
    for raw in dict.fromkeys(Path(x).resolve() for x in paths):
        if raw.is_file():
            info = read_pointer(raw)
            if info is not None:
                pointers[raw] = info
    if not pointers:
        log("      LFS assets ready (no pointer files)")
        return

    rels = [str(p.relative_to(root)) for p in pointers]
    log(f"      LFS pointers found, pulling: {', '.join(rels)}")
    _ensure_git_lfs(run, root, log)
    _run(run, ["git", "lfs", "pull", "--include", ",".join(rels)], root, log)

    for path, info in pointers.items():
        size = path.stat().st_size
        if info.size is not None and size != info.size:
            raise RuntimeError(f"LFS pull size mismatch for {path}: {size} != {info.size}")
        if info.oid is not None and _sha256(path) != info.oid:
            raise RuntimeError(f"LFS pull sha256 mismatch for {path}")
        log(f"      Ready: {path.name} ({size / 1024 / 1024:.1f} MB)")
