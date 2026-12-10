import subprocess
import sys
from pathlib import Path

import pandas as pd

from scripts import reproduce_paper as rp

ROOT = Path(__file__).resolve().parents[1]


def _df(labels):
    return pd.DataFrame(
        {"traj_a_json": "[]", "traj_b_json": "[]", "frame": 1, "conflict_type": labels}
    )


def test_label_diff_counts_stale_labels(monkeypatch):
    monkeypatch.setattr(rp, "classify_conflict_geometry", lambda a, b, f: "rear_end")
    changed, counts = rp.label_diff(_df(["side_swipe", "rear_end", "other"]))
    assert changed == 2
    assert counts == {"rear_end": 3}


def test_label_diff_zero_when_current(monkeypatch):
    monkeypatch.setattr(rp, "classify_conflict_geometry", lambda a, b, f: "other")
    assert rp.label_diff(_df(["other", "other"]))[0] == 0


def test_stats_match_accepts_either_ddof():
    pet = pd.Series([0.5, 1.0, 1.5, 2.0])
    base = {
        "mean_pet_s": pet.mean(),
        "median_pet_s": pet.median(),
        "min_pet_s": pet.min(),
        "max_pet_s": pet.max(),
    }
    assert rp.stats_match({**base, "std_pet_s": pet.std(ddof=1)}, pet)
    assert rp.stats_match({**base, "std_pet_s": pet.std(ddof=0)}, pet)
    assert not rp.stats_match({**base, "std_pet_s": 99.0}, pet)


def test_retired_results_table_fails_loudly():
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "generate_results_table.py")],
        capture_output=True,
        text=True,
    )
    assert done.returncode != 0
    assert "retired" in done.stderr


def test_main_exposes_reproduce_paper_flag():
    import main as entry

    assert entry.build_parser().parse_args(["--reproduce-paper"]).reproduce_paper is True


def test_update_labels_rewrites_only_conflict_type(tmp_path, monkeypatch):
    import json

    out = tmp_path / "outputs"
    out.mkdir()
    base = {"traj_a_json": "[]", "traj_b_json": "[]", "frame": "1", "pet": "0.5"}
    for name in ("giti_raw", "giti_screened", "mrc_raw", "mrc_screened"):
        pd.DataFrame([{**base, "conflict_type": "side_swipe"}] * 2).to_csv(
            out / f"{name}.csv", index=False
        )
    summary = {s: {"conflict_types": {"side_swipe": 2}} for s in ("GITI", "MRC")}
    (out / "final_screened_summary.json").write_text(json.dumps(summary))
    monkeypatch.setattr(rp, "classify_conflict_geometry", lambda a, b, f: "rear_end")
    rp.update_labels(
        tmp_path,
        full=("giti_raw", "giti_screened", "mrc_raw", "mrc_screened"),
        derived=(),
    )
    df = pd.read_csv(out / "giti_raw.csv")
    assert df["conflict_type"].tolist() == ["rear_end", "rear_end"]
    assert df["pet"].tolist() == [0.5, 0.5]
    new = json.loads((out / "final_screened_summary.json").read_text())
    assert new["MRC"]["conflict_types"] == {"rear_end": 2}


def test_derived_expected_requires_matching_event():
    import pytest

    df = pd.DataFrame({"site": ["GITI"], "event_id": ["1"], "frame": ["5"]})
    assert rp.derived_expected(df, {("GITI", "1"): ("5", "rear_end")}) == ["rear_end"]
    with pytest.raises(ValueError):
        rp.derived_expected(df, {("GITI", "1"): ("6", "rear_end")})
    with pytest.raises(ValueError):
        rp.derived_expected(df, {})
