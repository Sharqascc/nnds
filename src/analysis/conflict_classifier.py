"""
Deterministic geometric conflict type classifier.

Classifies PET events into:
  - rear_end
  - head_on
  - crossing
  - side_swipe
  - other

based on velocity vector angles and relative motion derived from the trajectory JSON.

Trajectory JSON format: list of dicts with keys 'frame', 'x_pixel', 'y_pixel',
'world_x', 'world_y' (world coordinates optional).
"""

import math


def _get_velocity_vector(
    points: list[dict], before_frame: int, window: int = 5
) -> tuple[float, float]:
    """Compute average velocity vector from the last `window` points before `before_frame`."""
    # Validate input type: must be a sequence of dicts
    if not isinstance(points, (list, tuple)):
        return (0.0, 0.0)

    # Filter points before before_frame, sorted by frame
    try:
        pts = [p for p in points if isinstance(p, dict) and p.get("frame", 0) < before_frame]
    except Exception:
        return (0.0, 0.0)
    if len(pts) < 2:
        return (0.0, 0.0)
    pts = sorted(pts, key=lambda p: p["frame"])[-window:]
    if len(pts) < 2:
        return (0.0, 0.0)

    # Use last two points to estimate velocity (simplest robust approach)
    p1 = pts[0]
    p2 = pts[-1]
    dt = p2["frame"] - p1["frame"]
    if dt <= 0:
        return (0.0, 0.0)

    # Prefer world coordinates if available, else pixel
    if all(p1.get(k) is not None and p2.get(k) is not None for k in ["world_x", "world_y"]):
        vx = (p2["world_x"] - p1["world_x"]) / dt
        vy = (p2["world_y"] - p1["world_y"]) / dt
    else:
        vx = (p2["x_pixel"] - p1["x_pixel"]) / dt
        vy = (p2["y_pixel"] - p1["y_pixel"]) / dt

    return (vx, vy)


def _angle_between(v1: tuple[float, float], v2: tuple[float, float]) -> float:
    """Angle in degrees for finite 2D vectors; zero vectors return 0."""
    if not all(math.isfinite(value) for value in (*v1, *v2)):
        raise ValueError("Vectors must contain finite numbers.")
    scale1 = max(abs(v1[0]), abs(v1[1]))
    scale2 = max(abs(v2[0]), abs(v2[1]))
    if scale1 == 0 or scale2 == 0:
        return 0.0
    ax, ay = (v1[0] / scale1, v1[1] / scale1)
    bx, by = (v2[0] / scale2, v2[1] / scale2)
    cross = ax * by - ay * bx
    dot = ax * bx + ay * by
    return math.degrees(math.atan2(abs(cross), dot))


def _xy(p) -> tuple[float, float] | None:
    """World coordinates if both present, else pixel coordinates; None if unusable."""
    try:
        if p.get("world_x") is not None and p.get("world_y") is not None:
            x, y = float(p["world_x"]), float(p["world_y"])
        else:
            x, y = float(p["x_pixel"]), float(p["y_pixel"])
    except Exception:
        return None
    return (x, y) if math.isfinite(x) and math.isfinite(y) else None


def _same_direction_label(pts_a, pts_b, v_a, v_b) -> str:
    """Same-direction pair: rear_end if one track follows the other, else side_swipe.

    Uses the shared frame of closest approach. The offset between the tracks is split
    into a component along the travel direction (longitudinal) and across it (lateral).
    rear_end needs the longitudinal gap to be strictly larger; ties (including coincident
    tracks) and no shared frames are resolved as side_swipe and rear_end respectively.
    """
    sa, sb = math.hypot(*v_a), math.hypot(*v_b)
    ux, uy = v_a[0] / sa + v_b[0] / sb, v_a[1] / sa + v_b[1] / sb
    norm = math.hypot(ux, uy)
    if norm == 0:
        ux, uy, norm = v_a[0], v_a[1], sa
    ux, uy = ux / norm, uy / norm

    def by_frame(points):
        out = {}
        for p in points if isinstance(points, (list, tuple)) else []:
            if isinstance(p, dict) and "frame" in p:
                xy = _xy(p)
                if xy is not None:
                    out[p["frame"]] = xy
        return out

    fa, fb = by_frame(pts_a), by_frame(pts_b)
    best = None
    for frame in sorted(set(fa) & set(fb)):
        dx, dy = fb[frame][0] - fa[frame][0], fb[frame][1] - fa[frame][1]
        dist = math.hypot(dx, dy)
        if best is None or dist < best[0]:
            best = (dist, abs(dx * ux + dy * uy), abs(dx * uy - dy * ux))
    if best is None:
        return "rear_end"
    return "rear_end" if best[1] > best[2] else "side_swipe"


def classify_conflict_geometry(
    traj_a_json: str, traj_b_json: str, conflict_frame: int, fps: float = 30.0
) -> str:
    """
    Classify conflict type from trajectory JSONs and conflict frame.

    Returns one of: 'rear_end', 'head_on', 'crossing', 'side_swipe', 'other'
    """
    import json

    if not traj_a_json or not traj_b_json:
        return "other"

    try:
        pts_a = json.loads(traj_a_json)
        pts_b = json.loads(traj_b_json)
    except Exception:
        return "other"

    v_a = _get_velocity_vector(pts_a, conflict_frame, window=5)
    v_b = _get_velocity_vector(pts_b, conflict_frame, window=5)

    # Invalid velocity components cannot support a geometric label.
    if not all(math.isfinite(value) for value in (*v_a, *v_b)):
        return "other"

    if v_a == (0, 0) or v_b == (0, 0):
        return "other"

    angle = _angle_between(v_a, v_b)

    # Relative speed magnitude (for side-swipe criterion)
    speed_a = math.hypot(*v_a)
    speed_b = math.hypot(*v_b)
    speed_diff = abs(speed_a - speed_b)

    # Same direction if dot > 0 and angle small
    if angle < 30.0:
        # Could be rear-end or side-swipe depending on lateral offset
        # For simplicity, we'll classify as rear_end if speed difference is significant
        # and side_swipe if speeds similar (parallel)
        if speed_diff > 0.5 * max(speed_a, speed_b):
            return "rear_end"
        return _same_direction_label(pts_a, pts_b, v_a, v_b)
    elif angle > 150.0:
        return "head_on"
    elif 60.0 <= angle <= 120.0:
        return "crossing"
    else:
        return "other"
