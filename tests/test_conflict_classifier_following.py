import json

from src.analysis.conflict_classifier import classify_conflict_geometry


def track(x0, y0, speed=1.0, frames=range(1, 11)):
    return json.dumps(
        [
            {"frame": i, "x_pixel": 0, "y_pixel": 0, "world_x": x0 + speed * i, "world_y": y0}
            for i in frames
        ]
    )


def test_follower_is_rear_end():
    assert classify_conflict_geometry(track(5, 0), track(0, 0.3), 10) == "rear_end"


def test_side_by_side_is_side_swipe():
    assert classify_conflict_geometry(track(0, 0), track(0, 3), 10) == "side_swipe"


def test_no_shared_frames_is_rear_end():
    b = track(0, 0, frames=range(20, 31))
    assert classify_conflict_geometry(track(0, 0), b, 31) == "rear_end"
