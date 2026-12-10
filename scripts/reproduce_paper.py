#!/usr/bin/env python3
"""Check committed paper data against the current classifier, then rebuild paper outputs.

Exit code 0 only when every check passes. Stale conflict labels are reported
as a failure, never silently fixed.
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


def run_checks(root: Path = ROOT) -> list[str]:
    problems: list[str] = []
    out = root / "outputs"
    summary = json.loads((out / "final_screened_summary.json").read_text())
    for site, (raw_name, scr_name) in SITES.items():
        raw = pd.read_csv(out / f"{raw_name}.csv")
        scr = pd.read_csv(out / f"{scr_name}.csv")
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
        for name, df in ((raw_name, raw), (scr_name, scr)):
            changed, counts = label_diff(df)
            print(f"{name}: {len(df)} events, {changed} labels differ from current classifier")
            if changed:
                problems.append(
                    f"{name}: {changed} stale labels (current classifier gives {counts})"
                )
    return problems


def update_labels(root: Path = ROOT) -> None:
    # Rewrite conflict_type in the four CSVs and the summary conflict_types.
    out = root / "outputs"
    summary_path = out / "final_screened_summary.json"
    summary = json.loads(summary_path.read_text())
    for site, (raw_name, scr_name) in SITES.items():
        for name in (raw_name, scr_name):
            path = out / f"{name}.csv"
            df = pd.read_csv(path, dtype=str, keep_default_na=False)
            df["conflict_type"] = relabel(df)
            df.to_csv(path, index=False, lineterminator="\n")
        counts = df["conflict_type"].value_counts().to_dict()
        old = summary[site]["conflict_types"]
        ordered = {k: counts[k] for k in old if k in counts}
        ordered.update({k: v for k, v in counts.items() if k not in ordered})
        summary[site]["conflict_types"] = ordered
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("[updated] conflict labels and summary conflict_types")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--update-labels",
        action="store_true",
        help="Rewrite stale conflict labels and summary counts before checking.",
    )
    p.add_argument("--skip-figures", action="store_true", help="Only run the data checks.")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    os.chdir(ROOT)
    if args.update_labels:
        update_labels(ROOT)
    problems = run_checks(ROOT)
    if not args.skip_figures:
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]),
        }
        done = subprocess.run(
            [sys.executable, str(ROOT / "paper" / "analysis" / "make_paper_figures.py")],
            env=env,
            check=False,
        )
        if done.returncode != 0:
            problems.append(f"make_paper_figures.py exited with {done.returncode}")
    if problems:
        print("\n[FAIL] reproduce-paper found problems:")
        for item in problems:
            print("  -", item)
        return 1
    print("\n[ok] committed paper data matches the current classifier and summary")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
