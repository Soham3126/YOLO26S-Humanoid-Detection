# YOLO26S Humanoid Detection

Finds people and human-like figures from a small indoor drone, **including people lying on the floor**, and works out
which 1 m x 1 m square of the map each one is in.

It was built for the survivor search in the NIDAR AirMouse challenge, where a drone explores a maze-like building
without GPS and tags up to 6 survivors, who may be real people or dummies.

## Results

On 1,175 indoor photos not used for training, at confidence 0.4:

| Model | Lying people found | Upright people found | Objects taken for people |
|---|---|---|---|
| YOLO26-S, ready-made | 80% | 92% | 16 |
| **This model** | **90%** | **98%** | **6** |

[How the model got here, including what went wrong](docs/experiments.md)

### Not tested yet

- Dummies or mannequins, rubble, and pictures from the drone itself
- Speed on the Raspberry Pi 5 with AI HAT+. The model has not been converted for it yet
- Map tagging on a real flight. It has only been tested on simulated missions, with ideal detections plus noise
- The final E-FPDS test photos, which are being saved for the last score

## How it works

```mermaid
flowchart LR
    cam[Camera picture] --> det[YOLO26-S<br/>finds people]
    det --> floor[Follow the line of sight<br/>down to the floor]
    pose[Drone position,<br/>height and tilt] --> floor
    floor --> merge[Join repeat sightings,<br/>drop one-off mistakes]
    merge --> tag[Survivor tagged in<br/>a 1 m square]
```

## Quick start

You need Python 3.10 to 3.12. An NVIDIA graphics card is needed for training, but not for trying the model.

```bat
git clone https://github.com/Soham3126/YOLO26S-Humanoid-Detection.git
cd YOLO26S-Humanoid-Detection
python -m venv .venv
.venv\Scripts\activate
```

Install [PyTorch](https://pytorch.org/get-started/locally/) for your computer, then:

```bat
pip install -r requirements.txt
python scripts\live_camera.py
```

A window opens with your webcam and a box around each person. Press **q** to stop. For a video file, add
`--source my_video.mp4`.

These are Windows commands. On Linux, use `source .venv/bin/activate` and `/` instead of `\`.

## Train it yourself

Download the photos listed in [data/raw/README.md](data/raw/README.md) first (about 3.5 GB). Times are for an RTX 5060
laptop.

| Step | Command | Time |
|---|---|---|
| 1. Prepare E-FPDS | `python scripts\convert_efpds_to_yolo.py` | about 5 min |
| 2. Prepare COCO | `python scripts\prepare_coco.py` | 1-3 min |
| 3. Check that training works | `python scripts\train_survivor.py --quick` | 1 min |
| 4. Train | `python scripts\train_survivor.py` | 46 min |
| 5. Compare with the ready-made model | `python scripts\check_model.py models\yolo26s_pretrained.pt runs\survivor_v2_yolo26s\weights\best.pt` | 1-2 min |

If you run out of graphics memory, add `--batch 8` to step 4. To carry on after a stop, use
`--resume runs\survivor_v2_yolo26s\weights\last.pt`.

## Place survivors on a map

`scripts/survivor_map.py` needs only numpy, so it can run inside any drone software.

```python
from survivor_map import Camera, Grid, Pose, SurvivorMap

finder = SurvivorMap(Camera(tilt_deg=35), Grid(x0=0, y0=0, size=1.0))

# For every picture: the time, the boxes, and where the drone was
finder.add_frame(12.4, [(0.82, (210, 140, 430, 260))], Pose(x=3.1, y=1.0, yaw=0.0, height=1.2))

finder.survivors()   # empty until somebody has been seen in at least 5 pictures
```

In simulated missions at 1.2 m height and 35° tilt, it found 99% of survivors and put 65% in exactly the right square,
with a middle error of 24 cm. The rest were tagged in the square next to it.

```bat
python scripts\test_survivor_map.py
```

This repeats the simulation (about 10 seconds, or 1 minute with `--full`).

**What the drone must do for this to work**

- Tilt the camera about 35° down. A level camera misses people on the floor.
- Point the camera into every room, starting from outside the door.
- Know the camera tilt to within about 2°, and line the grid up with the real arena.

## What is where

| Path | What it is |
|---|---|
| `models/survivor_v2_yolo26s.pt` | The trained model (20 MB) |
| `scripts/live_camera.py` | Try the model on a webcam or video |
| `scripts/convert_efpds_to_yolo.py`, `prepare_coco.py` | Prepare the training photos |
| `scripts/train_survivor.py` | Train the model |
| `scripts/check_model.py` | Compare models fairly on the same photos |
| `scripts/survivor_map.py`, `test_survivor_map.py` | Place survivors on the map, and test it |
| `results/` | Log and curves of the final training |
| `docs/experiments.md` | What was tried and what it taught |

## No video window?

Some packages install a version of OpenCV that cannot open windows. Replace it with the normal one:

```bat
python -m pip uninstall -y opencv-python opencv-python-headless
python -m pip install --no-deps opencv-python
```

## Next steps

- [ ] Record videos from the drone's height, with people and dummies, then test and retrain
- [ ] Convert the model for the AI HAT+ and measure its speed
- [ ] Connect the map part to the drone's navigation software
- [ ] Run the final E-FPDS test

## Credits and licence

- [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics), AGPL-3.0
- [E-FPDS](https://gram.web.uah.es/data/datasets/fpds/index.html): S. Maldonado-Bascón, C. Iglesias-Iglesias,
  P. Martín-Martín, S. Lafuente-Arroyo, *Fallen People Detection Capabilities Using Assistive Robot*, Electronics, 2019
- [COCO 2017](https://cocodataset.org), annotations under CC BY 4.0

This project builds on Ultralytics YOLO, so it uses the same licence, [AGPL-3.0](LICENSE). The photos themselves are not
included.

Made by Soham Majhi ([@Soham3126](https://github.com/Soham3126)).
