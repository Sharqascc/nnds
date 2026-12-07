#!/usr/bin/env python3
"""Plot consolidated per-intersection PET results (GITI vs MRC side by side).

Reads outputs/by_intersection/*/consolidated_petevents.csv and draws one
PET-distribution panel per intersection in a single figure.

Usage:
    python scripts/plot_consolidated.py
    python scripts/plot_consolidated.py --root outputs --out outputs/consolidated_pet.png
"""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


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
    """Return {site: DataFrame} for every consolidated file under root/by_intersection."""
    base = Path(root) / "by_intersection"
    sites = {}
    if not base.exists():
        return sites
    for path in sorted(base.glob("*/consolidated_petevents.csv")):
        sites[path.parent.name] = pd.read_csv(path, keep_default_na=False)
    return sites


def summarize(sites, root="outputs"):
    """Per-site event count (3-way) and mean PET (3-way checked)."""
    base = Path(root) / "by_intersection"
    summary = {}
    for site, df in sites.items():
        path = base / site / "consolidated_petevents.csv"
        entry = {"events": three_way_events(path, df)}
        if "pet" in df.columns:
            vals = pd.to_numeric(df["pet"], errors="coerce").dropna().tolist()
            if vals:
                m1 = statistics.mean(vals)
                m2 = sum(vals) / len(vals)
                m3 = float(np.mean(vals))
                if not (math.isclose(m1, m2, rel_tol=1e-9) and math.isclose(m1, m3, rel_tol=1e-9)):
                    raise RuntimeError(f"3-way mean PET disagreement for {site}: {[m1, m2, m3]}")
                entry["mean_pet"] = m1
        summary[site] = entry
    return summary


def plot_consolidated(sites, summary, out_path="outputs/consolidated_pet.png"):
    order = [s for s in ("GITI", "MRC") if s in sites]
    order += [s for s in sites if s not in ("GITI", "MRC")]
    if not order:
        raise SystemExit("No consolidated files to plot")
    fig, axes = plt.subplots(1, len(order), figsize=(6 * len(order), 4), squeeze=False)
    for ax, site in zip(axes[0], order, strict=False):
        df = sites[site]
        vals = pd.to_numeric(df["pet"], errors="coerce").dropna().tolist() if "pet" in df.columns else []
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
    ap.add_argument("--root", default="outputs")
    ap.add_argument("--out", default="outputs/consolidated_pet.png")
    args = ap.parse_args()
    sites = load_consolidated(args.root)
    if not sites:
        raise SystemExit(f"No consolidated files under {args.root}/by_intersection")
    summary = summarize(sites, args.root)
    plot_consolidated(sites, summary, args.out)
    print(json.dumps(summary, indent=2))
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
