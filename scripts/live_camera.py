"""Show the detector working live on a webcam or a video file. Press q in the window to stop.

python scripts/live_camera.py
python scripts/live_camera.py --source my_video.mp4 --save result.mp4
"""
import argparse
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models/survivor_v2_yolo26s.pt"))
    ap.add_argument("--source", default="0", help="camera number or video file")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--save", help="also save the result to this video file")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.model)
    cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {a.source}. Is another app using the camera?")
    out, frames, seen, last = None, 0, 0, time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            r = model.predict(frame, imgsz=640, conf=a.conf, classes=[0], verbose=False, device=a.device)[0]
            frame = r.plot()
            now = time.time()
            cv2.putText(frame, f"{len(r.boxes)} found, {1 / max(now - last, 1e-3):.0f} per second", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            last, frames, seen = now, frames + 1, seen + (len(r.boxes) > 0)
            if a.save:
                if out is None:
                    fps = cap.get(cv2.CAP_PROP_FPS) or 25
                    out = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, frame.shape[1::-1])
                out.write(frame)
            if not a.no_window:
                cv2.imshow("Humanoid detection (q to stop)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except cv2.error as e:
        raise SystemExit("The video window could not open. See 'No video window' in README.md.\n" + str(e))
    finally:
        cap.release()
        if out is not None:
            out.release()
    if not a.no_window:
        cv2.destroyAllWindows()
    print(f"{frames} pictures, somebody found in {seen}")


if __name__ == "__main__":
    main()
