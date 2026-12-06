import argparse
import csv
import json
import os

import cv2
import numpy as np


def load_events(path):
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                r["_frame"] = int(float(r["frame"]))
                r["_pet"] = float(r["pet_s"])
                r["_a"] = json.loads(r["traj_a_json"])
                r["_b"] = json.loads(r["traj_b_json"])
            except (KeyError, ValueError, json.JSONDecodeError):
                continue
            rows.append(r)
    rows.sort(key=lambda r: r["_frame"])
    return rows


def to_map(pts):
    return {int(p["frame"]): (float(p["x_pixel"]), float(p["y_pixel"])) for p in pts}


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def put(img, text, org, scale=0.55, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_box(img, xy, color, label):
    x, y = int(xy[0]), int(xy[1])
    hw, hh = 55, 72
    ov = img.copy()
    cv2.rectangle(ov, (x - hw, y - hh), (x + hw, y + hh), color, -1)
    img[:] = cv2.addWeighted(ov, 0.18, img, 0.82, 0)
    cv2.rectangle(img, (x - hw, y - hh), (x + hw, y + hh), color, 3)
    put(img, label, (x - hw, y - hh - 8), 0.6, color, 2)
    return (x, y)


def crossing(ma, mb, lo, hi):
    best = (1e18, None)
    for f in range(lo, hi + 1):
        if f in ma and f in mb:
            d = ((ma[f][0] - mb[f][0]) ** 2 + (ma[f][1] - mb[f][1]) ** 2) ** 0.5
            if d < best[0]:
                best = (d, ((ma[f][0] + mb[f][0]) / 2, (ma[f][1] + mb[f][1]) / 2, f))
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--outdir", default="outputs/clips")
    ap.add_argument("--site", default="")
    ap.add_argument("--detector", default="")
    ap.add_argument("--pad", type=int, default=25)
    a = ap.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    events = load_events(a.csv)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    for e in events:
        ma, mb = to_map(e["_a"]), to_map(e["_b"])

        if e["first_actor"] == "b":
            first, second = "B", "A"
            fx, sx = e["track_b_exit_frame"], e["track_a_entry_frame"]
            ft, st = e["track_b_exit_time_sec"], e["track_a_entry_time_sec"]
            f_id, s_id = e["track_b"], e["track_a"]
        else:
            first, second = "A", "B"
            fx, sx = e["track_a_exit_frame"], e["track_b_entry_frame"]
            ft, st = e["track_a_exit_time_sec"], e["track_b_entry_time_sec"]
            f_id, s_id = e["track_a"], e["track_b"]

        fx = int(fnum(fx))
        sx = int(fnum(sx))
        pet_calc = (sx - fx) / fps
        start = max(0, min(fx, sx) - a.pad)
        end = max(fx, sx) + a.pad
        cross = crossing(ma, mb, min(fx, sx), max(fx, sx))

        cap = cv2.VideoCapture(a.video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        outp = f"{a.outdir}/event_{e['event_id']}.mp4"
        out = cv2.VideoWriter(outp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

        for n in range(start, end + 1):
            ok, frame = cap.read()
            if not ok:
                break

            if cross:
                cv2.circle(frame, (int(cross[0]), int(cross[1])), 18, (0, 0, 255), 2)
                put(frame, "X", (int(cross[0]) - 9, int(cross[1]) + 7), 0.7, (0, 0, 255), 2)

            pos_a = pos_b = None
            if n in ma:
                pos_a = draw_box(frame, ma[n], (255, 130, 0), f"FOCUS A:{e['track_a']}")
            if n in mb:
                pos_b = draw_box(frame, mb[n], (0, 150, 255), f"FOCUS B:{e['track_b']}")
            if pos_a and pos_b:
                cv2.line(frame, pos_a, pos_b, (0, 255, 0), 1)

            ov = frame.copy()
            cv2.rectangle(ov, (0, 0), (W, 70), (0, 0, 0), -1)
            frame = cv2.addWeighted(ov, 0.5, frame, 0.5, 0)
            put(frame, f"FRAME {n:04d}", (20, 46), 1.2, (0, 255, 255), 3)
            put(frame, f"t={n / fps:6.2f}s", (W - 240, 46), 0.9, (255, 255, 255), 2)

            if n < fx:
                timer_txt, timer_col = f"WAIT  1st exits in {(fx - n) / fps:5.2f}s", (200, 200, 200)
            elif n < sx:
                timer_txt, timer_col = f"RUN   +{(n - fx) / fps:5.2f}s", (0, 255, 0)
            else:
                timer_txt, timer_col = f"STOP  PET = {(sx - fx) / fps:.2f}s", (0, 200, 255)
            ov = frame.copy()
            cv2.rectangle(ov, (W // 2 - 260, 84), (W // 2 + 260, 150), (0, 0, 0), -1)
            frame = cv2.addWeighted(ov, 0.55, frame, 0.45, 0)
            put(frame, timer_txt, (W // 2 - 230, 130), 1.0, timer_col, 3)

            y0 = H - 250
            ov = frame.copy()
            cv2.rectangle(ov, (10, y0), (820, H - 15), (0, 0, 0), -1)
            frame = cv2.addWeighted(ov, 0.55, frame, 0.45, 0)
            put(
                frame,
                f"EVENT {e['event_id']}   PET(csv)={e['_pet']:.3f}s   PET(calc)={pet_calc:.3f}s",
                (24, y0 + 32),
                0.6,
                (0, 255, 0),
                2,
            )
            lines = [
                f"FOCUS pair:  A={e['track_a']}   B={e['track_b']}",
                f"1st vehicle ({first}, id {f_id}) exits   t={fnum(ft):.2f}s  frame {fx}",
                f"2nd vehicle ({second}, id {s_id}) enters t={fnum(st):.2f}s  frame {sx}",
                f"PET = 2nd entry - 1st exit = {pet_calc:.3f}s",
                f"overlap {fnum(e['overlap_duration_s']):.3f}s   crossing frame {cross[2] if cross else '-'}",
                f"{a.site} | {a.detector}",
            ]
            for i, ln in enumerate(lines):
                put(frame, ln, (24, y0 + 70 + i * 30), 0.5)

            out.write(frame)
        cap.release()
        out.release()
        print(
            f"event {e['event_id']}: frames {end - start + 1}  PET={pet_calc:.3f}s  first={first}"
        )


if __name__ == "__main__":
    main()
