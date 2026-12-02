"""Make sure required model weights exist as real files."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Callable, Iterable

MIN_WEIGHT_BYTES = 1 << 20
ZIP_MAGIC = b"PK\x03\x04"


def weight_ok(path: str | Path) -> bool:
    """True for a real weight file, False if missing/invalid.

    Three checks (exists, size, zip magic); size and magic must agree.
    """
    p = Path(path)
    if not p.is_file():
        return False
    big = p.stat().st_size >= MIN_WEIGHT_BYTES
    with p.open("rb") as fh:
        magic = fh.read(4) == ZIP_MAGIC
    if big and magic:
        return True
    if not big and not magic:
        return False
    raise RuntimeError(
        f"weight checks disagree for {p} (size_ok={big}, zip_magic={magic})"
    )


def ensure_model_assets(
    paths: Iterable[str | Path],
    repo_root: str | Path,
    run: Callable = subprocess.run,
    log: Callable = print,
    imgsz: int = 640,
) -> None:
    """Run scripts/ensure_models.py if any data/models/*.pt weight is unusable."""
    root = Path(repo_root).resolve()
    models_dir = root / "data" / "models"
    wanted = list(
        dict.fromkeys(
            q
            for q in (Path(p).resolve() for p in paths)
            if q.suffix == ".pt" and models_dir in q.parents
        )
    )
    bad = [p for p in wanted if not weight_ok(p)]
    if not bad:
        log("      Model weights ready")
        return

    script = root / "scripts" / "ensure_models.py"
    if not script.is_file():
        raise FileNotFoundError(f"Missing model setup script: {script}")
    log("      Preparing model weights: " + ", ".join(p.name for p in bad))
    done = run([sys.executable, str(script), "--imgsz", str(imgsz)], cwd=str(root))
    if done.returncode != 0:
        raise RuntimeError(f"ensure_models.py failed with exit code {done.returncode}")

    still_bad = [p.name for p in wanted if not weight_ok(p)]
    if still_bad:
        raise RuntimeError(f"Model weights still unusable after setup: {still_bad}")
    log("      Model weights ready")
