import pandas as pd

from src.pipeline.traffic_analyzer import _events_to_dataframe

REQUIRED_COLUMNS = {
    "pet",
    "pet_time_based",
    "pet_s",
    "pet_status",
    "overlap_duration_s",
    "first_actor",
    "second_actor",
    "frame",
    "track_a",
    "track_b",
    "orig_track_a",
    "seg_a",
    "orig_track_b",
    "seg_b",
    "conflict_type",
    "grid_cell",
    "track_a_entry_frame",
    "track_a_exit_frame",
    "track_a_exit_time_sec",
    "track_b_entry_frame",
    "track_b_exit_frame",
    "track_b_entry_time_sec",
    "track_b_exit_time_sec",
    "world_traj_i",
    "world_traj_j",
    "traj_a_json",
    "traj_b_json",
    "video_source",
    "time_of_day_label",
    "gate_a_entry",
    "gate_b_entry",
}


def test_events_dataframe_has_full_schema():
    df = _events_to_dataframe([])
    assert set(df.columns) == REQUIRED_COLUMNS
