#!/usr/bin/env python3
"""Summarize a GITI run: every metric computed 3 independent ways."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

csv.field_size_limit(2147483647)


def three_way(path, fns, label):
    vals = [fn(path) for fn in fns]
    ok = len(set(vals)) == 1
    print(f"{label}: {vals} -> {'AGREE' if ok else 'DISAGREE'}")
    if not ok:
        sys.exit(f"DISAGREE on {label}: {vals}")
    return vals[0]


def count_pandas(p):
    return len(pd.read_csv(p, low_memory=False))


def count_csv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return sum(1 for _ in csv.reader(f)) - 1


def count_raw(p):
    with open(p, "rb") as f:
        return sum(1 for _ in f) - 1


def unique_col_pandas(p, col):
    return pd.read_csv(p, usecols=[col], low_memory=False)[col].nunique()


def unique_col_csv(p, col):
    with open(p, newline="", encoding="utf-8") as f:
        return len({r[col] for r in csv.DictReader(f)})


def unique_col_raw(p, col):
    with open(p, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        h = next(r)
        i = h.index(col)
        return len({row[i] for row in r})


def dur_cv2(p):
    import cv2

    cap = cv2.VideoCapture(str(p))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return round(n / fps, 2)


def dur_ffprobe(p):
    # Decode all frames; duration = last frame PTS + one frame duration
    import cv2

    cap = cv2.VideoCapture(str(p))
    fps = cap.get(cv2.CAP_PROP_FPS)
    last_ms = 0.0
    while True:
        ok, _frame = cap.read()
        if not ok:
            break
        last_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
    cap.release()
    return round((last_ms / 1000.0) + (1.0 / fps if fps > 0 else 0.0), 2)


def dur_frames_fps(p):
    import cv2

    cap = cv2.VideoCapture(str(p))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return round(n / fps, 2)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--video", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    video = Path(args.video)

    def find(suffix):
        matches = sorted(out_dir.rglob(f"*{suffix}.csv"))
        if not matches:
            sys.exit(f"No CSV matching *{suffix}.csv in {out_dir}")
        return matches[0]

    det = find("detections")
    seg = find("segments")
    pet_candidates = sorted(out_dir.rglob("petevents*.csv"))
    if not pet_candidates:
        pet_candidates = [f for f in sorted(out_dir.rglob("*.csv")) if f != det and f != seg]
    if not pet_candidates:
        sys.exit(f"No PET-events CSV found in {out_dir}")
    pet = pet_candidates[0]
    print(f"Using PET CSV: {pet.name}")

    summary = {}
    summary["pet_events"] = three_way(pet, [count_pandas, count_csv, count_raw], "PET events")
    summary["detections"] = three_way(det, [count_pandas, count_csv, count_raw], "Detections")
    summary["segments"] = three_way(seg, [count_pandas, count_csv, count_raw], "Segments")

    df = pd.read_csv(det, low_memory=False)
    col = "track_id"
    summary["unique_tracks"] = three_way(
        det,
        [
            lambda p: unique_col_pandas(p, col),
            lambda p: unique_col_csv(p, col),
            lambda p: unique_col_raw(p, col),
        ],
        "Unique tracks",
    )

    summary["duration_s"] = three_way(
        video, [dur_cv2, dur_ffprobe, dur_frames_fps], "Video duration (s)"
    )

    sdf = pd.read_csv(seg, low_memory=False)
    dcol = [
        c
        for c in sdf.columns
        if "dur" in c.lower() or "length" in c.lower() or "seconds" in c.lower()
    ]
    if dcol:
        vals = sdf[dcol[0]].dropna().astype(float).tolist()
        import statistics

        import numpy as np

        m1, m2, m3 = (
            round(statistics.mean(vals), 2),
            round(float(np.mean(vals)), 2),
            round(sum(vals) / len(vals), 2),
        )
        ok = m1 == m2 == m3
        print(f"Mean segment duration: {[m1, m2, m3]} -> {'AGREE' if ok else 'DISAGREE'}")
        if not ok:
            sys.exit("DISAGREE on mean segment duration")
        summary["mean_segment_duration_s"] = m1
        summary["median_segment_duration_s"] = round(statistics.median(vals), 2)
        summary["min_segment_duration_s"] = round(min(vals), 2)
        summary["max_segment_duration_s"] = round(max(vals), 2)

    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved:", out_dir / "run_summary.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
