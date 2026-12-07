"""Three-leg validation of consolidated PET loading and plotting."""

import csv
import importlib.util
import statistics
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def _load_mod():
    spec = importlib.util.spec_from_file_location(
        "plot_consolidated_under_test", REPO / "scripts" / "plot_consolidated.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pc = _load_mod()


def _write_site(root, site, rows):
    d = root / "by_intersection" / site
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(d / "consolidated_petevents.csv", index=False)


def _rows(site, pets):
    return [
        {
            "pet": p,
            "frame": i,
            "track_a": i,
            "track_b": i + 1,
            "conflict_type": "crossing",
            "video_source": site,
            "source_video": f"{site}_v.mp4",
        }
        for i, p in enumerate(pets)
    ]


def test_load_and_summarize_three_way(tmp_path):
    _write_site(tmp_path, "GITI", _rows("GITI", [2.0, 4.0, 6.0]))
    _write_site(tmp_path, "MRC", _rows("MRC", [1.0]))

    loaded = pc.load_consolidated(tmp_path)
    assert set(loaded) == {"GITI", "MRC"}

    summary = pc.summarize(loaded)
    leg1 = summary["GITI"]["events"]
    with open(
        tmp_path / "by_intersection" / "GITI" / "consolidated_petevents.csv", newline=""
    ) as f:
        leg2 = sum(1 for _ in csv.DictReader(f))
    leg3 = pd.read_csv(tmp_path / "by_intersection" / "GITI" / "consolidated_petevents.csv").shape[
        0
    ]
    assert leg1 == leg2 == leg3 == 3

    vals = [2.0, 4.0, 6.0]
    assert abs(summary["GITI"]["mean_pet"] - statistics.mean(vals)) < 1e-12
    assert abs(summary["GITI"]["mean_pet"] - sum(vals) / len(vals)) < 1e-12
    assert abs(summary["GITI"]["mean_pet"] - float(np.mean(vals))) < 1e-12


def test_empty_root_returns_no_sites(tmp_path):
    assert pc.load_consolidated(tmp_path) == {}


def test_plot_writes_file(tmp_path):
    _write_site(tmp_path, "GITI", _rows("GITI", [2.0, 3.0]))
    _write_site(tmp_path, "MRC", _rows("MRC", [1.5]))
    loaded = pc.load_consolidated(tmp_path)
    summary = pc.summarize(loaded)
    out = tmp_path / "fig.png"
    pc.plot_consolidated(loaded, summary, out)
    assert out.exists() and out.stat().st_size > 0


def test_csvs_explicit_site(tmp_path):
    p = tmp_path / "some_file.csv"
    pd.DataFrame(_rows("GITI", [1.0, 2.0, 3.0])).to_csv(p, index=False)
    loaded = pc.load_from_csvs([f"GITI={p}"])
    assert set(loaded) == {"GITI"}
    assert pc.summarize(loaded)["GITI"]["events"] == 3


def test_csvs_infers_site_from_filename(tmp_path):
    p = tmp_path / "mrc_screened.csv"
    pd.DataFrame(_rows("MRC", [1.0])).to_csv(p, index=False)
    loaded = pc.load_from_csvs([str(p)])
    assert set(loaded) == {"MRC"}
    assert pc.summarize(loaded)["MRC"]["events"] == 1
