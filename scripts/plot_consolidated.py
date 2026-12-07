#!/usr/bin/env python3
"""Plot consolidated per-intersection PET results (GITI vs MRC side by side).

Default source is outputs/by_intersection/*/consolidated_petevents.csv.
Pass explicit per-site files with --csvs:

    python scripts/plot_consolidated.py --csvs GITI=outputs/giti_screened.csv MRC=outputs/mrc_screened.csv
    python scripts/plot_consolidated.py --csvs outputs/giti_screened.csv outputs/mrc_screened.csv

When a bare path is given, the site is inferred from a capital-only GITI/MRC
token in the filename.
"""

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SITE_RE = re.compile(r"(?<![A-Za-z])(GITI|MRC)(?![A-Za-z])", re.IGNORECASE)


def infer_site(path):
    """Return GITI/MRC token from a filename (underscore-safe), else the stem."""
    m = _SITE_RE.search(Path(path).name)
    return m.group(1).upper() if m else Path(path).stem


def pet_series(df):
    """Return numeric PET values if a pet-like column is present."""
    col = None
    if "pet" in df.columns:
        col = "pet"
    else:
        for c in df.columns:
            if "pet" in c.lower():
                col = c
                break
    if col is None:
        return []
    return pd.to_numeric(df[col], errors="coerce").dropna().tolist()


def three_way_events(path, df):
    """Count rows three independent ways (pandas, DictReader, reader)."""
    csv.field_size_limit(10**9)
    n1 = len(df)
    with open(path, newline="") as f:
        n2 = sum(1 for _ in csv.DictReader(f))
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        n3 = sum(1 for row in reader if row)
    if not (n1 == n2 == n3):
        raise RuntimeError(f"3-way event count disagreement for {path}: {[n1, n2, n3]}")
    return n1


def load_consolidated(root="outputs"):
    """Return {site: {'df': DataFrame, 'path': Path}} from root/by_intersection."""
    base = Path(root) / "by_intersection"
    loaded = {}
    if not base.exists():
        return loaded
    for path in sorted(base.glob("*/consolidated_petevents.csv")):
        loaded[path.parent.name] = {"df": pd.read_csv(path, keep_default_na=False), "path": path}
    return loaded


def load_from_csvs(csv_args):
    """Build the same structure from explicit 'SITE=path' or bare paths."""
    loaded = {}
    for arg in csv_args:
        if "=" in arg:
            site, raw = arg.split("=", 1)
        else:
            raw = arg
            site = infer_site(raw)
        path = Path(raw)
        loaded[site] = {"df": pd.read_csv(path, keep_default_na=False), "path": path}
    return loaded


def summarize(loaded):
    """Per-site event count (3-way) and mean PET (3-way checked)."""
    summary = {}
    for site, entry in loaded.items():
        df = entry["df"]
        out = {"events": three_way_events(entry["path"], df)}
        vals = pet_series(df)
        if vals:
            m1 = statistics.mean(vals)
            m2 = sum(vals) / len(vals)
            m3 = float(np.mean(vals))
            if not (math.isclose(m1, m2, rel_tol=1e-9) and math.isclose(m1, m3, rel_tol=1e-9)):
                raise RuntimeError(f"3-way mean PET disagreement for {site}: {[m1, m2, m3]}")
            out["mean_pet"] = m1
        summary[site] = out
    return summary


def plot_consolidated(loaded, summary, out_path="outputs/consolidated_pet.png"):
    order = [s for s in ("GITI", "MRC") if s in loaded]
    order += [s for s in loaded if s not in ("GITI", "MRC")]
    if not order:
        raise SystemExit("No consolidated files to plot")
    fig, axes = plt.subplots(1, len(order), figsize=(6 * len(order), 4), squeeze=False)
    for ax, site in zip(axes[0], order, strict=False):
        vals = pet_series(loaded[site]["df"])
        if vals:
            ax.hist(vals, bins=20, color="#3b7dd8", edgecolor="black")
        else:
            ax.text(0.5, 0.5, "no PET values", ha="center", va="center", transform=ax.transAxes)
        title = f"{site}: {summary[site]['events']} events"
        if "mean_pet" in summary[site]:
            title += f", mean {summary[site]['mean_pet']:.2f}s"
        ax.set_title(title)
        ax.set_xlabel("PET (s)")
        ax.set_ylabel("count")
    fig.suptitle("Consolidated PET by intersection")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs", help="root containing by_intersection/")
    ap.add_argument("--csvs", nargs="*", default=None, help="explicit SITE=path or bare CSV paths")
    ap.add_argument("--out", default="outputs/consolidated_pet.png")
    args = ap.parse_args()
    loaded = load_from_csvs(args.csvs) if args.csvs else load_consolidated(args.root)
    if not loaded:
        raise SystemExit(
            f"No consolidated files under {args.root}/by_intersection and no --csvs given"
        )
    summary = summarize(loaded)
    plot_consolidated(loaded, summary, args.out)
    print(json.dumps(summary, indent=2))
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
