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
