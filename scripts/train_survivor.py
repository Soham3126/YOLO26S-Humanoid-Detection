"""Train the survivor detector on E-FPDS, COCO everyday photos, and our own photos if labelled.

It starts from a model that already knows people and changes it gently, so that it does not forget
what ordinary objects look like. docs/experiments.md explains why this matters.

Run from anywhere:   python scripts/train_survivor.py
Try it first:        python scripts/train_survivor.py --quick     (1 short round, only checks that it works)
Carry on after a stop:  python scripts/train_survivor.py --resume runs/<name>/weights/last.pt
"""
import argparse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
STARTING_MODELS = "https://github.com/ultralytics/assets/releases/download/v8.4.0"


def photos(folder):
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


def evenly(items, n):
    return items if n >= len(items) else [items[int(i * len(items) / n)] for i in range(n)]


def build_lists(quick):
    """Write the photo lists YOLO reads. Labels are found by swapping 'images' for 'labels' in each path."""
    efpds, coco, own = DATA / "efpds_detection", DATA / "coco_people", DATA / "own_photos_detection"
    train = photos(efpds / "images/train")
    if not train:
        raise SystemExit("No E-FPDS photos found. Run scripts/convert_efpds_to_yolo.py first.")
    everyday = photos(coco / "images/train")
    if not everyday:
        raise SystemExit("No COCO photos found. Run scripts/prepare_coco.py first.")
    parts = {"E-FPDS": train, "COCO": everyday, "own photos": photos(own / "images/train")}
    val = photos(efpds / "images/val") + photos(coco / "images/val") + photos(own / "images/val")
    if quick:
        parts = {k: evenly(v, 48) for k, v in parts.items()}
        val = evenly(val, 32)
    print("Training photos:", {k: len(v) for k, v in parts.items()}, "| checking photos:", len(val))
    out = DATA / "survivor"
    out.mkdir(parents=True, exist_ok=True)
    for name, items in (("train", sum(parts.values(), [])), ("val", val)):
        (out / f"{name}.txt").write_text("\n".join(p.as_posix() for p in items) + "\n", encoding="utf-8")
    # The class must be called 'person': that is how YOLO keeps what the ready-made model knows about people
    yaml = out / "data.yaml"
    yaml.write_text(f'path: "{out.as_posix()}"\ntrain: train.txt\nval: val.txt\nnames:\n  0: person\n', encoding="utf-8")
    return yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=["n", "s"], default="s", help="s = more accurate (default), n = faster")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16, help="use 8 if you get an 'out of memory' error")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--resume")
    ap.add_argument("--device", default="0")
    a = ap.parse_args()

    import torch
    from ultralytics import YOLO
    if a.device != "cpu" and not torch.cuda.is_available():
        raise SystemExit("The graphics card was not found. Did you activate .venv first?")
    if a.resume:
        YOLO(a.resume).train(resume=True)
        return

    start = ROOT / f"models/yolo26{a.size}_pretrained.pt"
    if not start.exists():
        print("Downloading the starting model...")
        start.parent.mkdir(exist_ok=True)
        part = start.with_suffix(".part")
        urllib.request.urlretrieve(f"{STARTING_MODELS}/yolo26{a.size}.pt", part)
        part.replace(start)     # renamed only when complete
    name = f"survivor_v2_yolo26{a.size}" + ("_quick" if a.quick else "")
    model = YOLO(str(start))
    model.train(
        data=str(build_lists(a.quick)), epochs=1 if a.quick else a.epochs, patience=10,
        imgsz=640, batch=a.batch, device=a.device, workers=4, seed=0,
        project=str(ROOT / "runs"), name=name,
        # Gentle changes: small steps, and the first layers (general vision) stay as they are
        optimizer="AdamW", lr0=0.0002, lrf=0.1, warmup_epochs=1, warmup_bias_lr=0.0, freeze=10,
        # Dark rooms and small tilts. Large tilts made the boxes loose
        degrees=5, scale=0.5, hsv_v=0.6, fliplr=0.5,
    )
    print(f"\nFinished. Best model: {model.trainer.best}")


if __name__ == "__main__":
    main()
