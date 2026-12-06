import argparse
import csv

import cv2


def load_events(path):
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                r["_frame"] = int(float(r["frame"]))
                r["_pet"] = float(r["pet_s"])
            except (KeyError, ValueError):
                continue
            rows.append(r)
    rows.sort(key=lambda r: r["_frame"])
    return rows


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def put(img, text, org, scale=0.55, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="annotated_pet.mp4")
    ap.add_argument("--site", default="")
    ap.add_argument("--detector", default="")
    ap.add_argument("--window", type=float, default=3.0)
    a = ap.parse_args()

    events = load_events(a.csv)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = total / fps
    out = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        t = n / fps

        ov = frame.copy()
        cv2.rectangle(ov, (10, 10), (600, 82), (0, 0, 0), -1)
        frame = cv2.addWeighted(ov, 0.45, frame, 0.55, 0)
        put(frame, f"{a.site}  {a.detector}", (20, 40), 0.7, (0, 255, 255), 2)
        put(frame, f"t={t:6.2f}s   frame={n:4d}/{total}", (20, 70), 0.6)

        active = None
        for e in events:
            if abs(t - e["_frame"] / fps) <= a.window:
                active = e
                break

        if active is not None:
            et = active["_frame"] / fps
            y0 = h - 260
            ov = frame.copy()
            cv2.rectangle(ov, (10, y0), (720, h - 20), (0, 0, 0), -1)
            frame = cv2.addWeighted(ov, 0.45, frame, 0.55, 0)
            put(
                frame,
                f"EVENT {active['event_id']}   PET={active['_pet']:.3f}s  ({active['pet_status']})",
                (20, y0 + 30),
                0.62,
                (0, 255, 0),
                2,
            )
            lines = [
                f"tracks: {active['track_a']} <-> {active['track_b']}",
                f"conflict: {active['conflict_type']}   grid: {active['grid_cell']}",
                f"A  entry {fnum(active['track_a_entry_frame']) / fps:5.2f}s   exit {fnum(active['track_a_exit_frame']) / fps:5.2f}s",
                f"B  entry {fnum(active['track_b_entry_frame']) / fps:5.2f}s   exit {fnum(active['track_b_exit_frame']) / fps:5.2f}s",
                f"overlap: {fnum(active['overlap_duration_s']):.3f}s",
                f"event at t={et:.2f}s   now {t - et:+.2f}s",
            ]
            for i, ln in enumerate(lines):
                put(frame, ln, (20, y0 + 66 + i * 30), 0.52)
            if abs(t - et) <= 0.1:
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 6)

        ty = h - 6
        cv2.line(frame, (0, ty), (w, ty), (90, 90, 90), 2)
        for e in events:
            x = int(w * (e["_frame"] / fps) / dur)
            cv2.line(frame, (x, ty - 10), (x, ty), (0, 255, 0), 2)
        x = int(w * t / dur)
        cv2.line(frame, (x, ty - 14), (x, ty + 2), (255, 255, 255), 2)

        out.write(frame)

    cap.release()
    out.release()
    print("wrote", a.out, "| events:", len(events))


if __name__ == "__main__":
    main()
