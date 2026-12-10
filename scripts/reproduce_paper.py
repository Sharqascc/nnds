#!/usr/bin/env python3
"""Check committed paper data against the current classifier, then rebuild paper outputs.

Exit code 0 only when every check passes. Stale conflict labels are reported
as a failure. They are only rewritten with --update-labels.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.conflict_classifier import classify_conflict_geometry

SITES = {"GITI": ("giti_raw", "giti_screened"), "MRC": ("mrc_raw", "mrc_screened")}
FULL = (
    "giti_raw",
    "giti_screened",
    "giti_screened_with_gates",
    "giti_ablation_intersection_bev",
    "mrc_raw",
    "mrc_screened",
    "mrc_screened_with_gates",
    "mrc_ablation_intersection_bev",
)
DERIVED = ("giti_screened_simplified", "mrc_screened_simplified", "combined_screened_simplified")


def _csv(root: Path, name: str) -> Path:
    return root / "outputs" / f"{name}.csv"


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _write(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, lineterminator="\n")


def relabel(df: pd.DataFrame) -> list[str]:
    return [
        classify_conflict_geometry(r.traj_a_json, r.traj_b_json, int(float(r.frame)))
        for r in df.itertuples()
    ]


def label_diff(df: pd.DataFrame) -> tuple[int, dict[str, int]]:
    new = relabel(df)
    saved = df["conflict_type"].astype(str).tolist()
    changed = sum(a != b for a, b in zip(saved, new, strict=True))
    return changed, pd.Series(new).value_counts().to_dict()


def screened_labels(root: Path, fresh: bool) -> dict:
    labels: dict = {}
    for _, scr in SITES.values():
        df = _read(_csv(root, scr))
        new = relabel(df) if fresh else df["conflict_type"].tolist()
        for r, label in zip(df.itertuples(), new, strict=True):
            key = (r.site, r.event_id)
            if key in labels:
                raise ValueError(f"duplicate event key {key}")
            labels[key] = (r.frame, label)
    return labels


def derived_expected(df: pd.DataFrame, labels: dict) -> list[str]:
    out = []
    for r in df.itertuples():
        hit = labels.get((r.site, r.event_id))
        if hit is None or hit[0] != r.frame:
            raise ValueError(f"no matching screened event for {(r.site, r.event_id, r.frame)}")
        out.append(hit[1])
    return out


def _close(a: float, b: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9)


def stats_match(summary: dict, pet: pd.Series) -> bool:
    for key, value in (
        ("mean_pet_s", pet.mean()),
        ("median_pet_s", pet.median()),
        ("min_pet_s", pet.min()),
        ("max_pet_s", pet.max()),
    ):
        if not _close(summary[key], value):
            return False
    return _close(summary["std_pet_s"], pet.std(ddof=1)) or _close(
        summary["std_pet_s"], pet.std(ddof=0)
    )


def update_labels(root: Path = ROOT, full=FULL, derived=DERIVED) -> None:
    # Rewrite conflict_type everywhere it is stored, then the summary counts.
    for name in full:
        path = _csv(root, name)
        df = _read(path)
        df["conflict_type"] = relabel(df)
        _write(df, path)
    labels = screened_labels(root, fresh=False) if derived else {}
    for name in derived:
        path = _csv(root, name)
        df = _read(path)
        df["conflict_type"] = derived_expected(df, labels)
        _write(df, path)
    summary_path = root / "outputs" / "final_screened_summary.json"
    summary = json.loads(summary_path.read_text())
    for site, (_, scr) in SITES.items():
        counts = _read(_csv(root, scr))["conflict_type"].value_counts().to_dict()
        old = summary[site]["conflict_types"]
        ordered = {k: counts[k] for k in old if k in counts}
        ordered.update({k: v for k, v in counts.items() if k not in ordered})
        summary[site]["conflict_types"] = ordered
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("[updated] conflict labels in CSVs and summary conflict_types")


def run_checks(root: Path = ROOT, full=FULL, derived=DERIVED) -> list[str]:
    problems: list[str] = []
    summary = json.loads((root / "outputs" / "final_screened_summary.json").read_text())
    for site, (raw_name, scr_name) in SITES.items():
        raw = pd.read_csv(_csv(root, raw_name))
        scr = pd.read_csv(_csv(root, scr_name))
        s = summary[site]
        if s["raw_events"] != len(raw):
            problems.append(f"{site}: raw_events {s['raw_events']} != {len(raw)} rows")
        if s["screened_events"] != len(scr):
            problems.append(f"{site}: screened_events {s['screened_events']} != {len(scr)} rows")
        if not (stats_match(s, scr["pet"]) or stats_match(s, raw["pet"])):
            problems.append(f"{site}: PET statistics do not match the CSVs")
        saved_counts = scr["conflict_type"].value_counts().to_dict()
        if s["conflict_types"] != saved_counts:
            problems.append(f"{site}: summary conflict_types differ from saved screened labels")
    for name in full:
        df = _read(_csv(root, name))
        changed, counts = label_diff(df)
        print(f"{name}: {len(df)} events, {changed} labels differ from current classifier")
        if changed:
            problems.append(f"{name}: {changed} stale labels (current classifier gives {counts})")
    if derived:
        fresh = screened_labels(root, fresh=True)
        for name in derived:
            df = _read(_csv(root, name))
            expected = derived_expected(df, fresh)
            changed = sum(a != b for a, b in zip(df["conflict_type"], expected, strict=True))
            print(f"{name}: {len(df)} events, {changed} labels differ from current classifier")
            if changed:
                problems.append(f"{name}: {changed} stale labels")
    stats_path = root / "paper" / "results" / "stat_tests.json"
    if stats_path.exists():
        table = json.loads(stats_path.read_text())["conflict_type_chi2"]["table"]
        for site in SITES:
            df = _read(_csv(root, f"{site.lower()}_screened_with_gates"))
            counts = df["conflict_type"].value_counts().to_dict()
            saved = {k: v for k, v in table[site].items() if v}
            if saved != counts:
                problems.append(f"stat_tests.json {site} conflict table {saved} != CSV {counts}")
    return problems


def _run_script(script: Path) -> int:
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]),
    }
    return subprocess.run(
        [sys.executable, str(script)], env=env, check=False, stdout=subprocess.DEVNULL
    ).returncode


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--update-labels",
        action="store_true",
        help="Rewrite stale conflict labels, summary counts and stat_tests.json first.",
    )
    p.add_argument("--skip-figures", action="store_true", help="Only run the data checks.")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    os.chdir(ROOT)
    problems: list[str] = []
    if args.update_labels:
        update_labels(ROOT)
        code = _run_script(ROOT / "paper" / "analysis" / "statistical_tests.py")
        if code != 0:
            problems.append(f"statistical_tests.py exited with {code}")
    problems += run_checks(ROOT)
    if not args.skip_figures:
        code = _run_script(ROOT / "paper" / "analysis" / "make_paper_figures.py")
        if code != 0:
            problems.append(f"make_paper_figures.py exited with {code}")
    if problems:
        print("\n[FAIL] reproduce-paper found problems:")
        for item in problems:
            print("  -", item)
        return 1
    print("\n[ok] committed paper data matches the current classifier and summary")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
