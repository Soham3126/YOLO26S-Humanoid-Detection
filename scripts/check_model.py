"""Compare models on the same photos: people found, and things wrongly taken for people.

python scripts/check_model.py models/yolo26s_pretrained.pt runs/survivor_v2_yolo26s/weights/best.pt
Add  --photos data/processed/coco_people/images/val   to test on everyday photos instead.
"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEVELS = (0.1, 0.25, 0.4, 0.6)


def overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def check(path, files, device):
    from ultralytics import YOLO
    model = YOLO(path)
    score = {c: {"lying": [0, 0], "upright": [0, 0], "object": 0, "loose": 0} for c in LEVELS}
    for f in files:
        # class 0 is a person in the ready-made models and in ours
        r = model.predict(str(f), imgsz=640, conf=min(LEVELS), classes=[0], verbose=False, device=device)[0]
        h, w = r.orig_shape
        found = sorted(zip(r.boxes.conf.tolist(), r.boxes.xyxy.tolist()), reverse=True)
        people = []
        for line in (Path(str(f.parent).replace("images", "labels")) / f"{f.stem}.txt").read_text().splitlines():
            _, x, y, bw, bh = map(float, line.split())
            people.append(((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h))
        for c in LEVELS:
            used = set()
            for conf, box in found:
                if conf < c:
                    continue
                shared = [overlap(box, p) for p in people]
                free = max(((s, i) for i, s in enumerate(shared) if i not in used), default=(0, -1))
                if free[0] >= 0.5:
                    used.add(free[1])
                elif max(shared, default=0) > 0.1:
                    score[c]["loose"] += 1
                else:
                    score[c]["object"] += 1
            for i, p in enumerate(people):
                kind = "lying" if p[2] - p[0] > p[3] - p[1] else "upright"
                score[c][kind][1] += 1
                score[c][kind][0] += i in used
    print(f"\n{path}: {len(files)} photos")
    print(f"{'confidence':<12}{'lying found':<18}{'upright found':<18}{'objects taken for people':<27}loose or double boxes")
    for c, s in score.items():
        t = [f"{x}/{n} ({100 * x / n:.0f}%)" if n else "none" for x, n in (s["lying"], s["upright"])]
        print(f"{c:<12}{t[0]:<18}{t[1]:<18}{s['object']:<27}{s['loose']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--photos", default=str(ROOT / "data/processed/efpds_detection/images/val"))
    ap.add_argument("--limit", type=int, default=0, help="only use this many photos")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    files = sorted(p for p in Path(a.photos).glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not files:
        raise SystemExit(f"No photos in {a.photos}")
    if a.limit and a.limit < len(files):
        files = [files[int(i * len(files) / a.limit)] for i in range(a.limit)]
    for m in a.models:
        check(m, files, a.device)


if __name__ == "__main__":
    main()
