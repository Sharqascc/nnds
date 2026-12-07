"""Tests for intersection classification and per-intersection result gathering."""

import importlib.util
import json
import statistics
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]


def _load_main():
    spec = importlib.util.spec_from_file_location("nnds_main_under_test", REPO / "main.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


main = _load_main()


@pytest.mark.parametrize(
    "name,expected",
    [
        ("GITI_traffic_video.mp4", "GITI"),
        ("MRC_clip_01.mov", "MRC"),
        ("data/sub/MRC_z.mp4", "MRC"),
        ("giti_a.mp4", "UNCLASSIFIED"),
        ("Giti_a.mp4", "UNCLASSIFIED"),
        ("mrc_a.mp4", "UNCLASSIFIED"),
        ("xGITI.mp4", "UNCLASSIFIED"),
        ("random.mp4", "UNCLASSIFIED"),
        ("", "UNCLASSIFIED"),
    ],
)
def test_classify_intersection(name, expected):
    assert main.classify_intersection(name) == expected


def test_add_video_source_from_filename():
    assert main.add_video_source(["--video", "data/MRC_x.mp4"]) == [
        "--video",
        "data/MRC_x.mp4",
        "--video-source",
        "MRC",
    ]
    assert main.add_video_source(["--video=GITI_a.mp4"])[-1] == "GITI"
    assert main.add_video_source(["--video", "other.mp4"])[-1] == "UNCLASSIFIED"


def test_add_video_source_keeps_explicit_and_noop():
    given = ["--video", "MRC_x.mp4", "--video-source", "GITI"]
    assert main.add_video_source(given) == given
    assert main.add_video_source(["--max-frames", "5"]) == ["--max-frames", "5"]


def test_gather_groups_results(tmp_path):
    df = pd.DataFrame(
        {
            "event_id": [1, 2, 3, 4],
            "site": ["GITI", "GITI", "MRC", "unknown"],
            "pet": [0.5, 1.5, 2.0, 1.0],
        }
    )
    df.to_csv(tmp_path / "petevents_bev.csv", index=False)
    summary = main.gather_results_by_intersection(tmp_path)
    assert summary["GITI"]["events"] == 2
    assert summary["GITI"]["mean_pet"] == pytest.approx(statistics.mean([0.5, 1.5]))
    assert summary["MRC"]["events"] == 1
    assert summary["UNCLASSIFIED"]["events"] == 1
    giti = pd.read_csv(tmp_path / "by_intersection" / "GITI" / "petevents.csv")
    assert list(giti["site"]) == ["GITI", "GITI"]
    saved = json.loads((tmp_path / "by_intersection" / "summary.json").read_text())
    assert saved["MRC"]["events"] == 1


def test_gather_without_results_is_noop(tmp_path):
    assert main.gather_results_by_intersection(tmp_path) == {}


def test_gather_handles_oversized_field(tmp_path):
    import csv

    from main import gather_results_by_intersection

    big = "x" * 200_000  # exceeds the default 131072 field limit
    p = tmp_path / "petevents_bev.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["site", "blob"])
        w.writerow(["GITI", big])
        w.writerow(["GITI", "small"])

    gather_results_by_intersection(tmp_path)

    giti = tmp_path / "by_intersection" / "GITI" / "petevents.csv"
    assert giti.exists()


def _write_run_events(site_dir, rows):
    site_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(site_dir / "petevents.csv", index=False)


def test_consolidation_three_way(tmp_path):
    import numpy as np

    out = tmp_path / "outputs"
    giti = out / "by_intersection" / "GITI"
    day1 = [
        {
            "pet": 2.0,
            "frame": 10,
            "track_a": 1,
            "track_b": 2,
            "conflict_type": "crossing",
            "video_source": "GITI",
        },
        {
            "pet": 4.0,
            "frame": 20,
            "track_a": 3,
            "track_b": 4,
            "conflict_type": "merging",
            "video_source": "GITI",
        },
    ]
    day2 = [
        {
            "pet": 6.0,
            "frame": 10,
            "track_a": 5,
            "track_b": 6,
            "conflict_type": "crossing",
            "video_source": "GITI",
        },
    ]

    _write_run_events(giti, day1)
    assert main.consolidate_site_results(out, "GITI_day1.mp4")["GITI"]["events"] == 2

    _write_run_events(giti, day2)
    assert main.consolidate_site_results(out, "GITI_day2.mp4")["GITI"]["events"] == 3

    # rerunning day1 must be idempotent (keep=last dedup)
    _write_run_events(giti, day1)
    s3 = main.consolidate_site_results(out, "GITI_day1.mp4")
    assert s3["GITI"]["events"] == 3
    assert s3["GITI"]["videos"] == 2

    df = pd.read_csv(giti / "consolidated_petevents.csv")
    key = [k for k in main.CONSOLIDATION_KEY if k in df.columns]

    leg1 = s3["GITI"]["events"]  # implementation under test
    leg2 = len({tuple(r[k] for k in key) for r in df.to_dict("records")})  # brute force
    leg3 = df.drop_duplicates(subset=key).shape[0]  # pandas answer key
    assert leg1 == leg2 == leg3 == 3

    vals = pd.to_numeric(df["pet"]).tolist()
    m_k = statistics.mean(vals)
    assert abs(m_k - sum(vals) / len(vals)) < 1e-12
    assert abs(m_k - float(np.mean(vals))) < 1e-12
    assert abs(m_k - s3["GITI"]["mean_pet"]) < 1e-12


def test_consolidation_skips_when_absent(tmp_path):
    assert main.consolidate_site_results(tmp_path / "nope", "GITI_x.mp4") == {}


def test_gather_real_schema_uses_video_source(tmp_path):
    """Faithful real schema: writer emits `video_source`, never `site`."""
    out = tmp_path / "outputs"
    out.mkdir()
    pet = pd.DataFrame(
        [
            {
                "pet": 2.0,
                "frame": 10,
                "track_a": 1,
                "track_b": 2,
                "conflict_type": "crossing",
                "video_source": "GITI",
            },
            {
                "pet": 3.0,
                "frame": 30,
                "track_a": 3,
                "track_b": 4,
                "conflict_type": "merging",
                "video_source": "GITI",
            },
        ]
    )
    pet.to_csv(out / "petevents_bev.csv", index=False)
    pd.DataFrame([{"frame": 1, "track_id": 1}, {"frame": 2, "track_id": 1}]).to_csv(
        out / "petevents_bev_detections.csv", index=False
    )

    summary = main.gather_results_by_intersection(out)
    assert summary["GITI"]["events"] == 2

    giti = out / "by_intersection" / "GITI"
    assert (giti / "petevents.csv").exists()
    assert (giti / "detections.csv").exists()

    cons = main.consolidate_site_results(out, "GITI_real.mp4")
    assert cons["GITI"]["events"] == 2
    df = pd.read_csv(giti / "consolidated_petevents.csv")
    assert set(df["source_video"]) == {"GITI_real.mp4"}
