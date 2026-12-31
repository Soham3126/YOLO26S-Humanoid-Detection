"""Get COCO's everyday photos ready: people in all poses, plus rooms and objects with nobody there.

Needs  data/raw/coco/val2017.zip                        (download from images.cocodataset.org/zips/val2017.zip)
       data/raw/coco/coco_val2017_person_labels.zip     (already in the folder)
Writes data/processed/coco_people. Every 10th photo is kept aside for checking.
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/coco"
OUT = ROOT / "data/processed/coco_people"


def main():
    pics = RAW / "val2017.zip"
    if not pics.exists():
        raise SystemExit(f"Missing {pics}\nDownload http://images.cocodataset.org/zips/val2017.zip into that folder.")
    if not zipfile.is_zipfile(pics):
        raise SystemExit(f"{pics} is incomplete or damaged. Delete it and download it again.")
    for s in ("train", "val"):
        for k in ("images", "labels"):
            (OUT / k / s).mkdir(parents=True, exist_ok=True)
    count = {"train": 0, "val": 0, "with people": 0}
    with zipfile.ZipFile(pics) as p, zipfile.ZipFile(RAW / "coco_val2017_person_labels.zip") as lab:
        labelled = set(lab.namelist())
        names = sorted(n for n in p.namelist() if n.endswith(".jpg"))
        for i, n in enumerate(names):
            stem, part = Path(n).stem, "val" if i % 10 == 0 else "train"
            # COCO photos with no labels at all may hide unlabelled crowds, so they are left out
            if f"{stem}.txt" not in labelled:
                continue
            text = lab.read(f"{stem}.txt")
            (OUT / "labels" / part / f"{stem}.txt").write_bytes(text)
            (OUT / "images" / part / f"{stem}.jpg").write_bytes(p.read(n))
            count[part] += 1
            count["with people"] += bool(text.strip())
            if (i + 1) % 1000 == 0:
                print(f"{i + 1} of {len(names)} done", flush=True)
    print("Finished:", count)


if __name__ == "__main__":
    main()
