"""Turn the downloaded E-FPDS archives into a dataset YOLO can train on.

Reads   data/raw/efpds/{train,valid,test}.tar.gz   (no need to unpack them)
Writes  data/processed/efpds_detection/{images,labels}/{train,val,test}

Every person, lying or not, becomes one class: survivor.
Safe to stop and run again: photos that are already done are skipped.
"""
import io
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/efpds"
OUT = ROOT / "data/processed/efpds_detection"
SETS = {"train": "train", "valid": "val", "test": "test"}
MAX_SIDE = 1280      # a few photos are 4K, far bigger than needed
SMALL_SLIP = 20      # boxes this many pixels outside the photo are trimmed, others are rejected


def to_yolo(text, w, h):
    """E-FPDS line: pose left right top bottom (pixels). Returns YOLO lines, or None if a box is broken."""
    lines = []
    for raw in text.splitlines():
        if not raw.strip():
            continue
        _, left, right, top, bottom = map(int, raw.split())
        if min(left, top) < -SMALL_SLIP or right > w + SMALL_SLIP or bottom > h + SMALL_SLIP:
            return None
        left, right = max(0, left), min(w, right)
        top, bottom = max(0, top), min(h, bottom)
        if right - left < 2 or bottom - top < 2:
            return None
        lines.append(f"0 {(left + right) / 2 / w:.6f} {(top + bottom) / 2 / h:.6f} "
                     f"{(right - left) / w:.6f} {(bottom - top) / h:.6f}")
    return lines


def save(png, label, img_out, lbl_out):
    img = Image.open(io.BytesIO(png)).convert("RGB")
    lines = to_yolo(label, *img.size)
    if lines is None:
        return "broken box"
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    lbl_out.write_text("\n".join(lines) + ("\n" if lines else ""))
    img.save(img_out, quality=92)   # saved last, so a finished photo always has its label
    return "saved"


def convert(src, dst, stop_at):
    img_dir, lbl_dir = OUT / "images" / dst, OUT / "labels" / dst
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    done = {p.stem for p in img_dir.glob("*.jpg")}
    waiting, jobs, counts = {}, [], {"already done": len(done)}
    finished = True
    with tarfile.open(RAW / f"{src}.tar.gz") as tar, ThreadPoolExecutor(8) as pool:
        for m in tar:
            name = PurePosixPath(m.name)
            if not m.isfile() or name.suffix not in (".png", ".txt") or name.stem in done:
                continue
            waiting.setdefault(name.stem, {})[name.suffix] = tar.extractfile(m).read()
            if len(waiting[name.stem]) == 2:
                pair = waiting.pop(name.stem)
                jobs.append(pool.submit(save, pair[".png"], pair[".txt"].decode(),
                                        img_dir / f"{name.stem}.jpg", lbl_dir / f"{name.stem}.txt"))
                if len(jobs) % 64 == 0:
                    jobs[-32].result()      # keep memory use low
            if time.time() > stop_at:
                finished = False
                break
        for j in jobs:
            counts[j.result()] = counts.get(j.result(), 0) + 1
    if finished:
        counts["label without a photo"] = sum(".png" not in v for v in waiting.values())
    print(f"{dst}: {counts}" + ("" if finished else "  (time limit reached, run again)"), flush=True)
    return finished


if __name__ == "__main__":
    limit = float(sys.argv[1]) if len(sys.argv) > 1 else float("inf")   # optional time limit, seconds
    stop = time.time() + limit
    ok = all([convert(s, d, stop) for s, d in SETS.items() if time.time() < stop])
    print("All done." if ok and time.time() < stop else "Not finished yet.")
