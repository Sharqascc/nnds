#!/usr/bin/env python3
"""Reproducible main entry point for NNDS in Colab."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parent

PROJECT_NAME = "nnds"
PROJECT_MODULE = "pipeline"
CLI_MODULE = "pipeline.traffic_analyzer"
CLI_COMMAND = "nnds"

RUNTIME_REQUIREMENTS = (
    "torch>=2.14.1,<2.15",
    "torchvision>=0.29.1,<0.30",
    "ultralytics>=8.4.178,<8.5",
    "opencv-python>=5.0.0,<5.1",
    "numpy>=2.5.4,<2.6",
    "pandas>=3.0.6,<3.1",
    "scipy>=1.18.1,<1.19",
    "matplotlib>=3.11.2,<3.12",
    "tqdm>=4.70.1,<4.71",
    "PyYAML>=6.0.3,<6.1",
    "openvino>=2026.4.1,<2026.5",
    "lap>=0.5.13,<0.6",
    "scikit-learn>=1.9.1,<1.10",
)


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _importable(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def install_requirements(*, install_dev: bool = True) -> None:
    extras = ".[dev]" if install_dev else "."

    print(f"[1/5] Installing requirements: pip install -e {extras}")

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--upgrade", "pip"],
        cwd=REPO_ROOT,
        check=True,
    )

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-e", extras],
        cwd=REPO_ROOT,
        check=True,
    )


# Import names (not pip names) that must be importable before any workflow runs.
_IMPORT_CHECKS = ("torch", "ultralytics", "scipy", "pandas", "matplotlib")
_DEV_IMPORT_CHECKS = ("pytest", "hypothesis", "syrupy", "groq", "reportlab")


def missing_modules(*, install_dev: bool = True) -> list[str]:
    """Names from the check lists that cannot be imported right now."""
    names = _IMPORT_CHECKS + (_DEV_IMPORT_CHECKS if install_dev else ())
    return [name for name in names if not _importable(name)]


def ensure_environment(*, install_dev: bool = True) -> None:
    """Install requirements only if something is missing; fail loudly if it stays missing."""
    missing = missing_modules(install_dev=install_dev)
    if not missing:
        return
    print(f"[0/5] Missing modules {missing}; installing requirements")
    install_requirements(install_dev=install_dev)
    importlib.invalidate_caches()
    still_missing = missing_modules(install_dev=install_dev)
    if still_missing:
        raise RuntimeError(f"Modules still missing after install: {still_missing}")


def verify_installation() -> None:
    print("[2/5] Verifying installation")

    missing = []

    for requirement in RUNTIME_REQUIREMENTS:
        package = requirement.split(">=")[0].strip()

        if _version(package) is None:
            missing.append(requirement)

    if missing:
        raise RuntimeError("Missing runtime requirements: " + ", ".join(missing))

    if _version(PROJECT_NAME) is None:
        raise RuntimeError(f"Project not installed: {PROJECT_NAME}")

    if not _importable(PROJECT_MODULE):
        raise RuntimeError(f"Module not importable: {PROJECT_MODULE}")

    if not _importable(CLI_MODULE):
        raise RuntimeError(f"CLI module not importable: {CLI_MODULE}")

    test_requirements = (
        "pytest",
        "pytest-cov",
        "pytest-xdist",
        "pytest-timeout",
        "pytest-mock",
        "hypothesis",
    )

    missing_test_requirements = [
        requirement for requirement in test_requirements if _version(requirement) is None
    ]

    if missing_test_requirements:
        raise RuntimeError("Missing test requirements: " + ", ".join(missing_test_requirements))

    print(
        f"      Verified {PROJECT_NAME} {_version(PROJECT_NAME)}; "
        "all runtime and test requirements installed."
    )


_INFORMATIONAL_FLAGS = {"-h", "--help", "--version", "--demo", "--self-check", "--dry-run"}


def _flag_value(args: Sequence[str], flag: str) -> str | None:
    for i, arg in enumerate(args):
        if arg == flag and i + 1 < len(args):
            return args[i + 1]
        if arg.startswith(flag + "="):
            return arg.split("=", 1)[1]
    return None


def required_asset_paths(args: Sequence[str]) -> list[Path]:
    """Video and model weights the chosen detector will need."""
    detector = _flag_value(args, "--detector") or "uvh-coco-fused"
    assets = [_flag_value(args, "--video")]
    if detector == "uvh-coco-fused":
        assets += [
            _flag_value(args, "--uvh-model") or "data/models/uvh26.pt",
            _flag_value(args, "--coco-person-model") or "data/models/yolo11n.pt",
        ]
    elif detector == "yolo-cpu":
        assets.append(_flag_value(args, "--yolo-weights") or "data/models/yolo11n.pt")
    return [(REPO_ROOT / a) if not Path(a).is_absolute() else Path(a) for a in assets if a]


def prepare_run_assets(args: Sequence[str]) -> None:
    """Ensure the video (Git LFS) and model weights are real files before a run."""
    if any(a in _INFORMATIONAL_FLAGS for a in args):
        return
    from src.utils.lfs_assets import ensure_lfs_assets
    from src.utils.model_assets import ensure_model_assets

    assets = required_asset_paths(args)
    ensure_lfs_assets(assets, REPO_ROOT)
    ensure_model_assets(assets, REPO_ROOT)


def run_main_task(forwarded_args: Sequence[str]) -> None:
    print("[3/5] Running nnds")

    if forwarded_args and forwarded_args[0] == "--":
        forwarded_args = forwarded_args[1:]

    if not forwarded_args:
        print(
            "      No task arguments supplied; the canonical GITI workflow "
            "will run in the remaining-workflow stage."
        )
        return

    prepare_run_assets(forwarded_args)

    command = [
        sys.executable,
        "-m",
        CLI_MODULE,
        *forwarded_args,
    ]

    print("      " + " ".join(command))

    completed = subprocess.run(command, cwd=REPO_ROOT, check=False)

    if completed.returncode != 0:
        raise RuntimeError(f"nnds failed with exit code {completed.returncode}.")


def run_stage(name: str, command: list[str], optional_inputs: Sequence[Path] = ()) -> dict:
    """Run one workflow stage with live output and elapsed-time updates."""

    missing = [path for path in optional_inputs if not path.exists()]
    if missing:
        print(
            f"      Skipping {name}: missing input(s): " + ", ".join(str(path) for path in missing)
        )
        return {
            "name": name,
            "status": "skipped",
            "missing_inputs": [str(path) for path in missing],
        }

    printable_command = " ".join(command)
    print(f"      Running {name}: {printable_command}")
    print(f"      Started: {time.strftime('%H:%M:%S')}")

    started = time.monotonic()
    process = subprocess.Popen(
        command,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    last_heartbeat = time.monotonic()

    assert process.stdout is not None
    for line in process.stdout:
        sys.stdout.write(f"      | {line}")
        sys.stdout.flush()

        now = time.monotonic()
        if now - last_heartbeat >= 30:
            elapsed = int(now - started)
            print(f"      [{elapsed // 60:02d}:{elapsed % 60:02d}] Still running: {name}")
            sys.stdout.flush()
            last_heartbeat = now

    return_code = process.wait()
    duration = time.monotonic() - started

    print(f"      Finished {name}: exit code {return_code}, duration {duration:.1f} seconds")

    if return_code != 0:
        raise RuntimeError(f"{name} failed with exit code {return_code}.")

    return {
        "name": name,
        "status": "completed",
        "command": command,
        "returncode": return_code,
        "duration_seconds": round(duration, 3),
    }


def ensure_lfs_video(video_path: Path) -> None:
    """Backward-compatible wrapper around the shared LFS helper."""
    if not video_path.exists():
        raise FileNotFoundError(f"Configured NNDS video does not exist: {video_path}")
    from src.utils.lfs_assets import ensure_lfs_assets

    ensure_lfs_assets([video_path], REPO_ROOT)


def run_remaining_tasks(forwarded_args: Sequence[str] | None = None) -> None:
    """Run the complete NNDS system and paper workflow."""

    print("[4/6] Running remaining project workflow stages")

    if forwarded_args is None:
        forwarded_args = []

    if forwarded_args and forwarded_args[0] == "--":
        forwarded_args = forwarded_args[1:]

    pipeline_args = list(forwarded_args)

    default_video = REPO_ROOT / "data" / "sample_data" / "GITI_traffic_video.mp4"

    if not pipeline_args:
        ensure_lfs_video(default_video)
        pipeline_args = [
            "--video",
            str(default_video),
            "--detector",
            "uvh-coco-fused",
            "--video-source",
            "GITI",
        ]

    pipeline_command = [
        sys.executable,
        "scripts/run_pipeline.py",
        *pipeline_args,
    ]

    pet_csv = REPO_ROOT / "outputs" / "pet_events" / "bev.csv"
    sample_video = default_video
    annotator_a = REPO_ROOT / "paper" / "annotations" / "workbook_annotator_A.csv"
    annotator_b = REPO_ROOT / "paper" / "annotations" / "workbook_annotator_B.csv"

    results: list[dict] = []

    results.append(
        run_stage(
            "Detection, tracking, BEV, gate counting, and PET extraction",
            pipeline_command,
        )
    )

    if pet_csv.exists():
        results.append(
            run_stage(
                "Validate NNDS pipeline outputs",
                [
                    sys.executable,
                    "scripts/validate_outputs.py",
                    "--pet",
                    str(pet_csv),
                    "--detections",
                    str(pet_csv.with_name(pet_csv.stem + "_detections.csv")),
                    "--video-frames",
                    "1837",
                ],
            )
        )
    else:
        print("      Skipping output validation: PET CSV was not produced.")
        results.append(
            {
                "name": "Validate NNDS pipeline outputs",
                "status": "skipped",
                "missing_inputs": [str(pet_csv)],
            }
        )

    paper_stages = [
        (
            "Paper pair analysis",
            [sys.executable, "paper/analysis/pair_analysis.py"],
            [],
        ),
        (
            "Paper statistical tests",
            [sys.executable, "paper/analysis/statistical_tests.py"],
            [],
        ),
        (
            "Generate paper figures and results section",
            [sys.executable, "paper/analysis/make_paper_figures.py"],
            [REPO_ROOT / "paper" / "results" / "stat_tests.json"],
        ),
        (
            "Generate false-positive taxonomy",
            [sys.executable, "paper/analysis/generate_fp_taxonomy.py"],
            [],
        ),
        (
            "Validate paper ground truth",
            [sys.executable, "paper/analysis/gt_validation.py"],
            [annotator_a, annotator_b],
        ),
        (
            "Build false-positive clips",
            [sys.executable, "paper/analysis/build_fp_clips.py"],
            [sample_video],
        ),
    ]

    for name, command, optional_inputs in paper_stages:
        results.append(
            run_stage(
                name,
                command,
                optional_inputs,
            )
        )

    output_path = REPO_ROOT / "outputs" / "workflow_stage_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2))

    print(f"      Wrote {output_path}")


def write_run_manifest() -> None:
    print("[5/5] Writing run manifest")

    manifest_path = REPO_ROOT / "outputs" / "run_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    manifest = {
        "project": PROJECT_NAME,
        "project_version": _version(PROJECT_NAME),
        "python": sys.version,
        "cli_command": CLI_COMMAND,
        "cli_module": CLI_MODULE,
    }

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"      Wrote {manifest_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_colab.py",
        description=(
            "Reproducible Colab entry point for NNDS. Installs requirements, "
            "verifies the environment, runs the nnds CLI, runs its built-in "
            "demo, and writes a run manifest."
        ),
    )

    parser.add_argument(
        "--install-dev",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Install development dependencies (default: enabled).",
    )
    parser.add_argument(
        "--scientific-tests",
        action="store_true",
        help="Run reproducible PET scientific-validation tests and exit.",
    )
    parser.add_argument(
        "--input",
        default="outputs/combined_screened_simplified.csv",
        help="PET CSV used by --scientific-tests.",
    )
    parser.add_argument(
        "--output-dir",
        default="paper/results",
        help="Output directory used by --scientific-tests.",
    )
    parser.add_argument(
        "--reproduce-paper",
        action="store_true",
        help="Check committed paper data against the current classifier and rebuild paper outputs.",
    )
    parser.add_argument(
        "--update-labels",
        action="store_true",
        help="With --reproduce-paper: rewrite stale conflict labels and summary counts.",
    )
    parser.add_argument(
        "cli_args",
        nargs="*",
        help="Arguments forwarded directly to the nnds CLI.",
    )

    return parser


def has_custom_run(forwarded_args: Sequence[str] | None) -> bool:
    """True when the user passed their own analyzer arguments after `--`."""
    args = list(forwarded_args or [])
    if args and args[0] == "--":
        args = args[1:]
    return bool(args)


INTERSECTIONS = ("GITI", "MRC")


def classify_intersection(name):
    """Capital-only prefix rule: GITI*, MRC*, anything else is UNCLASSIFIED."""
    base = Path(str(name)).name
    if base.startswith("GITI"):
        return "GITI"
    if base.startswith("MRC"):
        return "MRC"
    return "UNCLASSIFIED"


def add_video_source(args):
    """Add --video-source from the video filename when the user did not give one."""
    args = list(args)
    if any(a == "--video-source" or a.startswith("--video-source=") for a in args):
        return args
    video = None
    for i, a in enumerate(args):
        if a == "--video" and i + 1 < len(args):
            video = args[i + 1]
        elif a.startswith("--video="):
            video = a.split("=", 1)[1]
    if video is None:
        return args
    return [*args, "--video-source", classify_intersection(video)]


GRID_CONFIGS = {
    "GITI": "configs/GITI_grid_config.json",
    "MRC": "configs/MRC_grid_config.json",
}


def add_grid_config(args):
    """Add --grid-config from the video-source when the user did not give one.

    Spec: each intersection has its own grid config. If the config file for the
    detected site does not exist, raise instead of silently reusing another
    site's grid (which would produce invalid grid_cell values).
    """
    args = list(args)
    if any(a == "--grid-config" or a.startswith("--grid-config=") for a in args):
        return args
    source = None
    for i, a in enumerate(args):
        if a == "--video-source" and i + 1 < len(args):
            source = args[i + 1]
        elif a.startswith("--video-source="):
            source = a.split("=", 1)[1]
    if source not in GRID_CONFIGS:
        return args
    rel = GRID_CONFIGS[source]
    if not (REPO_ROOT / rel).exists():
        raise RuntimeError(
            f"grid config for {source} not found: {rel}; refusing to reuse another site's grid"
        )
    return [*args, "--grid-config", rel]


def gather_results_by_intersection(outputs_dir):
    """Split petevents_bev.csv by intersection; copy detections whole; 3-way checks.

    Detections CSV has no site column: one run processes one video, so the whole
    detections file belongs to one intersection. It is copied (not split) into
    the folder matching the petevents site, with a 3-way row-count check.
    """
    import csv
    import json
    import math
    import statistics
    from collections import Counter

    import numpy as np
    import pandas as pd

    outputs_dir = Path(outputs_dir)
    dest = outputs_dir / "by_intersection"
    dest.mkdir(parents=True, exist_ok=True)
    summary = {}

    def norm(site):
        return site if site in INTERSECTIONS else "UNCLASSIFIED"

    def three_way_counts(path, site_col):
        csv.field_size_limit(10**9)  # tolerate oversized fields
        df = pd.read_csv(path, keep_default_na=False)
        if site_col not in df.columns:
            raise RuntimeError(f"{path.name} has no '{site_col}' column")
        leg1 = Counter(norm(str(s)) for s in df[site_col])
        with open(path, newline="") as f:
            leg2 = Counter(norm(row.get(site_col, "")) for row in csv.DictReader(f))
        with open(path, newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            idx = header.index(site_col)
            leg3 = Counter(norm(row[idx]) for row in reader if row)
        if not (leg1 == leg2 == leg3):
            raise RuntimeError(
                f"3-way count disagreement for {path.name}: "
                f"pandas={dict(leg1)} dictreader={dict(leg2)} reader={dict(leg3)}"
            )
        return df, leg1

    src = outputs_dir / "petevents_bev.csv"
    if not src.exists():
        print("      No petevents_bev.csv found; skipping per-intersection gathering")
        return {}

    _cols = pd.read_csv(src, nrows=0).columns
    site_col = "site" if "site" in _cols else "video_source"
    df, counts = three_way_counts(src, site_col)
    for group, count in sorted(counts.items()):
        sub = df[df[site_col].astype(str).map(norm) == group]
        folder = dest / group
        folder.mkdir(parents=True, exist_ok=True)
        sub.to_csv(folder / "petevents.csv", index=False)
        entry = {"events": int(count)}
        if "pet" in sub.columns:
            vals = pd.to_numeric(sub["pet"], errors="coerce").dropna().tolist()
            if vals:
                m1 = statistics.mean(vals)
                m2 = sum(vals) / len(vals)
                m3 = float(np.mean(vals))
                if not (math.isclose(m1, m2, rel_tol=1e-9) and math.isclose(m1, m3, rel_tol=1e-9)):
                    raise RuntimeError(f"3-way mean PET disagreement for {group}: {[m1, m2, m3]}")
                entry["mean_pet"] = m1
        summary[group] = entry
        print(f"      {group}: {entry}")

    # Detections: whole file belongs to one intersection (single-video run).
    dsrc = outputs_dir / "petevents_bev_detections.csv"
    if dsrc.exists():
        sites = set(df[site_col].astype(str).map(norm))
        if len(sites) == 1:
            group = sites.pop()
            ddf = pd.read_csv(dsrc, keep_default_na=False)
            # Site-agnostic 3-way row count (all rows belong to one site)
            with open(dsrc, newline="") as f:
                leg2 = sum(1 for _ in csv.DictReader(f))
            with open(dsrc, newline="") as f:
                leg3 = sum(1 for _ in csv.reader(f)) - 1  # minus header
            if not (len(ddf) == leg2 == leg3):
                raise RuntimeError(
                    f"3-way detections count disagreement: pandas={len(ddf)} "
                    f"dictreader={leg2} reader={leg3}"
                )
            folder = dest / group
            folder.mkdir(parents=True, exist_ok=True)
            ddf.to_csv(folder / "detections.csv", index=False)
            summary.setdefault(group, {})["detections"] = len(ddf)
            print(f"      {group}: detections={len(ddf)}")
        else:
            print(
                "      Skipping detections gather: petevents site is ambiguous "
                f"({sorted(sites)}); refusing to guess"
            )

    (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


CONSOLIDATION_KEY = ("source_video", "frame", "track_a", "track_b", "conflict_type")


def consolidate_site_results(outputs_dir, video):
    """Merge this run's per-site PET events into a growing consolidated file.

    One run = one video = one site. The raw CSV has no per-video identity
    (video_source is only GITI/MRC), so we stamp `source_video` from the
    filename. Re-running the same video is idempotent: rows are de-duplicated
    on CONSOLIDATION_KEY (keep=last).
    """
    import json
    import math
    import statistics

    import numpy as np
    import pandas as pd

    outputs_dir = Path(outputs_dir)
    dest = outputs_dir / "by_intersection"
    if not dest.exists():
        return {}
    source_video = Path(str(video)).name
    consolidated = {}
    for site_dir in sorted(q for q in dest.iterdir() if q.is_dir()):
        run_csv = site_dir / "petevents.csv"
        if not run_csv.exists():
            continue
        run_df = pd.read_csv(run_csv, keep_default_na=False)
        run_df["source_video"] = source_video
        cons_path = site_dir / "consolidated_petevents.csv"
        cons_df = (
            pd.read_csv(cons_path, keep_default_na=False)
            if cons_path.exists()
            else run_df.iloc[0:0]
        )
        combined = pd.concat([cons_df, run_df], ignore_index=True)
        key = [c for c in CONSOLIDATION_KEY if c in combined.columns]
        if key:
            combined = (
                combined.drop_duplicates(subset=key, keep="last")
                .sort_values(key)
                .reset_index(drop=True)
            )
        combined.to_csv(cons_path, index=False)
        entry = {
            "site": site_dir.name,
            "events": len(combined),
            "videos": int(combined["source_video"].nunique()),
        }
        if "pet" in combined.columns:
            vals = pd.to_numeric(combined["pet"], errors="coerce").dropna().tolist()
            if vals:
                m1 = statistics.mean(vals)
                m2 = sum(vals) / len(vals)
                m3 = float(np.mean(vals))
                if not (math.isclose(m1, m2, rel_tol=1e-9) and math.isclose(m1, m3, rel_tol=1e-9)):
                    raise RuntimeError(
                        f"3-way consolidated mean PET disagreement for {site_dir.name}: {[m1, m2, m3]}"
                    )
                entry["mean_pet"] = m1
        (site_dir / "consolidated_summary.json").write_text(json.dumps(entry, indent=2) + "\n")
        consolidated[site_dir.name] = entry
        print(
            f"      {site_dir.name}: consolidated {entry['events']} events across {entry['videos']} video(s)"
        )
    return consolidated


def build_video_manifests(root="data", out="outputs"):
    """Build per-intersection video manifests (GITI/MRC) with 3-way validation."""
    import csv
    import hashlib
    from statistics import mean

    VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

    def classify(name):
        return classify_intersection(name)

    def scan_rglob(r):
        return sorted(p for p in r.rglob("*") if p.suffix.lower() in VIDEO_EXTS and p.is_file())

    def scan_walk(r):
        found = []
        for d, _, fs in os.walk(r):
            for f in fs:
                p = Path(d) / f
                if p.suffix.lower() in VIDEO_EXTS and p.is_file():
                    found.append(p)
        return sorted(found)

    def scan_find(r):
        cmd = ["find", str(r), "-type", "f"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"find failed: {res.stderr}")
        return sorted(
            Path(x) for x in res.stdout.splitlines() if x and Path(x).suffix.lower() in VIDEO_EXTS
        )

    def three_way(lists):
        sets = [set(map(str, l)) for l in lists]
        if not (sets[0] == sets[1] == sets[2]):
            raise RuntimeError("3-way video scan disagreement — possible bug.")
        return sorted(map(Path, sets[0]))

    def ffprobe_dur(p):
        try:
            r = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(p),
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if r.returncode == 0 and r.stdout.strip():
                return round(float(r.stdout.strip()), 3)
            return ""
        except Exception:
            return ""

    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    videos = three_way([scan_rglob(root), scan_walk(root), scan_find(root)])
    rows = [
        {
            "intersection": classify(p.name),
            "filename": p.name,
            "relative_path": str(p.relative_to(root)),
            "size_bytes": p.stat().st_size,
            "duration_seconds": ffprobe_dur(p),
        }
        for p in videos
    ]
    fields = ["intersection", "filename", "relative_path", "size_bytes", "duration_seconds"]
    for name, subset in [
        ("video_manifest_all.csv", rows),
        ("video_manifest_giti.csv", [r for r in rows if r["intersection"] == "GITI"]),
        ("video_manifest_mrc.csv", [r for r in rows if r["intersection"] == "MRC"]),
    ]:
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(subset)
    for inter in ("GITI", "MRC"):
        sizes = [r["size_bytes"] for r in rows if r["intersection"] == inter]
        durs = [
            float(r["duration_seconds"])
            for r in rows
            if r["intersection"] == inter and r["duration_seconds"]
        ]
        if not sizes:
            print(f"{inter}: 0 clips")
            continue
        line = f"{inter}: {len(sizes)} clips, mean size {mean(sizes):.0f} bytes"
        if durs:
            line += f", mean duration {mean(durs):.2f} s"
        print(line)
    unclassified = [r["filename"] for r in rows if r["intersection"] == "UNCLASSIFIED"]
    if unclassified:
        print(f"WARNING: {len(unclassified)} unclassified video(s): {unclassified}")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    src_root = REPO_ROOT / "src"

    for path in (str(REPO_ROOT), str(src_root)):
        if path not in sys.path:
            sys.path.insert(0, path)

    os.environ["PYTHONPATH"] = os.pathsep.join(
        path for path in (str(src_root), os.environ.get("PYTHONPATH", "")) if path
    )

    os.chdir(REPO_ROOT)

    if args.reproduce_paper:
        ensure_environment(install_dev=args.install_dev)
        cmd = [sys.executable, str(REPO_ROOT / "scripts" / "reproduce_paper.py")]
        if args.update_labels:
            cmd.append("--update-labels")
        return subprocess.run(cmd, check=False).returncode

    install_requirements(install_dev=args.install_dev)
    verify_installation()

    if args.scientific_tests:
        result = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "run_scientific_tests.py"),
                "--input",
                args.input,
                "--output-dir",
                args.output_dir,
            ],
            check=False,
        )
        return result.returncode

    forwarded_args = add_grid_config(add_video_source(args.cli_args))

    # A frame-limited invocation is a smoke test: run only the analyzer.
    if any(arg == "--max-frames" or arg.startswith("--max-frames=") for arg in forwarded_args):
        default_video = REPO_ROOT / "data" / "sample_data" / "GITI_traffic_video.mp4"
        if "--video" not in forwarded_args:
            ensure_lfs_video(default_video)
            forwarded_args = [
                *forwarded_args,
                "--video",
                str(default_video),
                "--detector",
                "uvh-coco-fused",
                "--video-source",
                "GITI",
            ]
        run_main_task(forwarded_args)
        # Self-validate the smoke run: 3-way stats on the analyzer outputs.
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "summarize_run.py"),
                str(REPO_ROOT / "outputs"),
                "--video",
                str(_flag_value(forwarded_args, "--video") or default_video),
            ],
            check=True,
        )
        gather_results_by_intersection(REPO_ROOT / "outputs")
        consolidate_site_results(
            REPO_ROOT / "outputs",
            _flag_value(forwarded_args, "--video") or default_video,
        )
        return 0

    run_main_task(forwarded_args)
    if has_custom_run(forwarded_args):
        print("[4/6] Skipping default workflow stages (custom run arguments given)")
    else:
        run_remaining_tasks()
    build_video_manifests(root=str(REPO_ROOT / "data"), out=str(args.output_dir))

    write_run_manifest()
    gather_results_by_intersection(REPO_ROOT / "outputs")
    consolidate_site_results(
        REPO_ROOT / "outputs",
        _flag_value(forwarded_args, "--video")
        or str(REPO_ROOT / "data" / "sample_data" / "GITI_traffic_video.mp4"),
    )

    summary_video = _flag_value(forwarded_args, "--video") or str(
        REPO_ROOT / "data" / "sample_data" / "GITI_traffic_video.mp4"
    )

    # Self-validate the run: compute key stats 3 independent ways, fail loudly on disagreement.
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "summarize_run.py"),
            str(REPO_ROOT / "outputs"),
            "--video",
            summary_video,
        ],
        check=True,
    )

    print("[done] Main entry-point workflow completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
