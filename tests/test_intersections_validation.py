"""Three-leg validation of intersection classification and result gathering.

Leg 1: the implementation in main.py.
Leg 2: a brute-force / slicing re-derivation written here, not copied from main.py.
Leg 3: answer key from the standard library (re, collections.Counter, math.fsum,
statistics.fmean).
Spec: a filename starting with capital "GITI" -> GITI, capital "MRC" -> MRC,
anything else -> UNCLASSIFIED. No library exists for this rule; the key is the spec.
PET values are binary-exact (0.25, 0.5, ...) so comparisons use == with no tolerance.
"""

import importlib.util
import json
import math
import os
import re
import statistics
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]


def _load_main():
    spec = importlib.util.spec_from_file_location("nnds_main_validation", REPO / "main.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


main = _load_main()

NAMES = [
    "GITI_a.mp4",
    "MRC_b.mov",
    "GITI",
    "MRC",
    "GIT",
    "MR",
    "giti_a",
    "Giti",
    "mrc_a",
    " GITI_a",
    "xGITI",
    "GITIX.mp4",
    "MRCGITI.mp4",
    "data/MRC_z.mp4",
    "dir/GITI_q.mp4",
    "GITI/MRC_x.mp4",
    "",
    ".mp4",
]
SPEC_ANCHORS = {
    "GITI_a.mp4": "GITI",
    "MRC_b.mov": "MRC",
    "giti_a": "UNCLASSIFIED",
    "": "UNCLASSIFIED",
}


def _classify_leg2(name):
    base = name.split("/")[-1]
    if base[:4] == "GITI":
        return "GITI"
    if base[:3] == "MRC":
        return "MRC"
    return "UNCLASSIFIED"


def _classify_leg3(name):
    m = re.match(r"(GITI|MRC)", os.path.basename(name))
    return m.group(1) if m else "UNCLASSIFIED"


@pytest.mark.parametrize("name", NAMES)
def test_classify_three_legs(name):
    leg1 = main.classify_intersection(name)
    assert leg1 == _classify_leg2(name) == _classify_leg3(name)


@pytest.mark.parametrize("name,expected", sorted(SPEC_ANCHORS.items()))
def test_classify_spec_anchors(name, expected):
    assert main.classify_intersection(name) == expected


CASES = {
    "single": [(1, "GITI", 0.5)],
    "all_equal": [(1, "MRC", 0.25), (2, "MRC", 0.25), (3, "MRC", 0.25)],
    "duplicates": [(1, "GITI", 1.5), (1, "GITI", 1.5)],
    "four_values": [(1, "GITI", 0.25), (2, "GITI", 0.5), (3, "GITI", 0.75), (4, "GITI", 1.0)],
    "case_sensitive_site": [(1, "giti", 0.5), (2, "GITI", 0.5)],
    "unsorted": [
        (4, "MRC", 2.0),
        (2, "GITI", 0.5),
        (3, "other", 1.0),
        (1, "GITI", 1.5),
        (5, "MRC", 0.0),
        (6, "", 0.25),
    ],
}


def _write(folder, rows, columns=("event_id", "site", "pet")):
    pd.DataFrame(list(rows), columns=list(columns)).to_csv(
        Path(folder) / "petevents_bev.csv", index=False
    )


def _expected_leg2(rows):
    out = {}
    for _eid, site, pet in rows:
        key = "UNCLASSIFIED"
        if site == "GITI":
            key = "GITI"
        elif site == "MRC":
            key = "MRC"
        entry = out.setdefault(key, {"n": 0, "total": 0.0})
        entry["n"] += 1
        entry["total"] += pet
    return {k: {"events": v["n"], "mean_pet": v["total"] / v["n"]} for k, v in out.items()}


def _expected_leg3(rows):
    key_of = {"GITI": "GITI", "MRC": "MRC"}
    counts = Counter(key_of.get(site, "UNCLASSIFIED") for _eid, site, _pet in rows)
    groups = {}
    for _eid, site, pet in rows:
        groups.setdefault(key_of.get(site, "UNCLASSIFIED"), []).append(pet)
    out = {}
    for key, vals in groups.items():
        mean = math.fsum(vals) / len(vals)
        assert statistics.fmean(vals) == mean
        out[key] = {"events": counts[key], "mean_pet": mean}
    return out


@pytest.mark.parametrize("case", sorted(CASES))
def test_gather_three_legs(tmp_path, case):
    rows = CASES[case]
    _write(tmp_path, rows)
    leg1 = main.gather_results_by_intersection(tmp_path)
    assert leg1 == _expected_leg2(rows)
    assert leg1 == _expected_leg3(rows)
    assert sum(v["events"] for v in leg1.values()) == len(rows)
    for key, entry in leg1.items():
        saved = pd.read_csv(tmp_path / "by_intersection" / key / "petevents.csv")
        assert len(saved) == entry["events"]


def test_gather_order_independent(tmp_path):
    rows = CASES["unsorted"]
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    _write(a, rows)
    _write(b, sorted(rows))
    assert main.gather_results_by_intersection(a) == main.gather_results_by_intersection(b)


def test_gather_header_only(tmp_path):
    _write(tmp_path, [])
    assert main.gather_results_by_intersection(tmp_path) == {}
    saved = json.loads((tmp_path / "by_intersection" / "summary.json").read_text())
    assert saved == {}


def test_gather_empty_file_raises_empty_data_error(tmp_path):
    (tmp_path / "petevents_bev.csv").write_text("")
    with pytest.raises(pd.errors.EmptyDataError):
        main.gather_results_by_intersection(tmp_path)


def test_gather_missing_site_column_raises(tmp_path):
    _write(tmp_path, [(1, 0.5)], columns=("event_id", "pet"))
    with pytest.raises(RuntimeError, match="no 'site' column"):
        main.gather_results_by_intersection(tmp_path)


def test_gather_nan_pet_counts_event_but_not_mean(tmp_path):
    rows = [(1, "GITI", 0.5), (2, "GITI", float("nan")), (3, "GITI", 1.5)]
    _write(tmp_path, rows)
    got = main.gather_results_by_intersection(tmp_path)
    assert got == {"GITI": {"events": 3, "mean_pet": math.fsum([0.5, 1.5]) / 2}}


def test_gather_all_nan_group_has_no_mean(tmp_path):
    _write(tmp_path, [(1, "MRC", float("nan"))])
    assert main.gather_results_by_intersection(tmp_path) == {"MRC": {"events": 1}}


def test_gather_inf_pet_expectation(tmp_path):
    # Expectation not yet confirmed against the source: checks inf passes all three means.
    _write(tmp_path, [(1, "GITI", math.inf), (2, "GITI", 1.0)])
    got = main.gather_results_by_intersection(tmp_path)
    assert got["GITI"]["events"] == 2
    assert got["GITI"]["mean_pet"] == math.inf


def test_gather_embedded_newline_is_reported_as_disagreement(tmp_path):
    # Documents a known limitation: the raw-line leg cannot parse a quoted newline,
    # so a legal CSV stops the run loudly instead of being counted silently.
    (tmp_path / "petevents_bev.csv").write_text('event_id,site,note\n1,GITI,"a\nb,c"\n')
    with pytest.raises(RuntimeError, match="3-way count disagreement"):
        main.gather_results_by_intersection(tmp_path)


def test_gather_without_results_file(tmp_path):
    assert main.gather_results_by_intersection(tmp_path) == {}


@pytest.mark.parametrize(
    "args,expected_tail",
    [
        (["--video", "GITI_a.mp4"], ["--video-source", "GITI"]),
        (["--video=MRC_b.mp4"], ["--video-source", "MRC"]),
        (["--video", "other.mp4"], ["--video-source", "UNCLASSIFIED"]),
        (["--video", "GITI_a.mp4", "--video", "MRC_b.mp4"], ["--video-source", "MRC"]),
    ],
)
def test_add_video_source_derives_label(args, expected_tail):
    assert main.add_video_source(args)[-2:] == expected_tail


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--video"],
        ["--max-frames", "5"],
        ["--video", "MRC_x.mp4", "--video-source", "GITI"],
        ["--video", "MRC_x.mp4", "--video-source=GITI"],
    ],
)
def test_add_video_source_leaves_args_alone(args):
    assert main.add_video_source(args) == args


def test_add_video_source_does_not_mutate_input():
    original = ["--video", "GITI_a.mp4"]
    snapshot = list(original)
    main.add_video_source(original)
    assert original == snapshot
