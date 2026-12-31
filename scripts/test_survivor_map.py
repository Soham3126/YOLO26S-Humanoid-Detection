"""Practice missions for survivor_map.py: known survivors, a noisy drone, and random false alarms.

python scripts/test_survivor_map.py          (quick)
python scripts/test_survivor_map.py --full   (every height and tilt)
"""
import math
import sys

import numpy as np

from survivor_map import Camera, Grid, Pose, SurvivorMap, floor_hit


def body(kind, x, y, turn):
    """Points on a simple body: lying 1.7 m long, sitting 0.9 m high, standing 1.7 m high."""
    size = {"lying": (1.7, 0.5, 0.25), "sitting": (0.7, 0.5, 0.9), "standing": (0.4, 0.5, 1.7)}[kind]
    a, b, c = np.meshgrid(*[np.linspace(-s / 2, s / 2, 7) for s in size])
    p = np.stack([a.ravel(), b.ravel(), c.ravel() + size[2] / 2], 1)
    r = np.array([[math.cos(turn), -math.sin(turn), 0], [math.sin(turn), math.cos(turn), 0], [0, 0, 1]])
    return p @ r.T + [x, y, 0]


def see(cam, pose, pts):
    """The box a perfect detector would draw, or None if too little of the body is in view."""
    rot = pose.rotation()
    d = (pts - (np.array([pose.x, pose.y, pose.height]) + rot @ [cam.forward, 0, cam.up])) @ rot
    t = math.radians(cam.tilt_deg)
    fwd = d[:, 0] * math.cos(t) - d[:, 2] * math.sin(t)
    down = -d[:, 0] * math.sin(t) - d[:, 2] * math.cos(t)
    ok = fwd > 0.15
    if ok.mean() < 0.5:
        return None
    u = cam.width * (0.5 - d[ok, 1] / fwd[ok] / 2 / math.tan(math.radians(cam.hfov_deg / 2)))
    v = cam.height * (0.5 + down[ok] / fwd[ok] / 2 / math.tan(math.radians(cam.vfov_deg / 2)))
    inside = (u > 0) & (u < cam.width) & (v > 0) & (v < cam.height)
    if inside.sum() < 0.35 * len(pts):
        return None
    return (max(0, u.min()), max(0, v.min()), min(cam.width, u.max()), min(cam.height, v.max()))


LENS = {"standard": (66, 41), "wide": (102, 67)}


def mission(rng, tilt, height, tilt_error=0.0, lens="standard", rooms=6):
    """Survivors in 2 x 2 m rooms. The drone looks in from the corridor, moves in 0.5 m and looks around."""
    h, v = LENS[lens]
    true_cam = Camera(tilt_deg=tilt + tilt_error, hfov_deg=h, vfov_deg=v)
    finder = SurvivorMap(Camera(tilt_deg=tilt, hfov_deg=h, vfov_deg=v), Grid(),
                         wall_between=lambda p, q: math.floor((p[0] + 1) / 4) != math.floor((q[0] + 1) / 4))
    people, t = [], 0.0
    for r in range(rooms):
        kind = rng.choice(["lying", "lying", "sitting", "standing"])
        turn = rng.uniform(0, math.pi)
        # keep the body inside its room
        m = 0.3 if kind != "lying" else 0.0
        half = (abs(math.cos(turn)) * 0.85 + abs(math.sin(turn)) * 0.25, abs(math.sin(turn)) * 0.85 + abs(math.cos(turn)) * 0.25)
        lim = [max(0.0, 1 - max(h, m)) for h in half] if kind == "lying" else [0.7, 0.7]
        x, y = 4 * r + 1 + rng.uniform(-lim[0], lim[0]), 1 + rng.uniform(-lim[1], lim[1])
        people.append((kind, x, y))
        pts = body(kind, x, y, turn)
        bias = rng.normal(0, 0.05, 2)           # the map itself is a few cm off
        for step in range(70):                  # 7 seconds at 10 pictures a second
            t += 0.1
            true = Pose(4 * r - 0.8 + 1.3 * min(1, step / 30), 1 + rng.normal(0, 0.03),
                        math.radians(60) * math.sin(max(0, step - 30) / 40 * 2 * math.pi), height + rng.normal(0, 0.03),
                        rng.normal(0, 0.03), rng.normal(0, 0.03))
            told = Pose(true.x + bias[0] + rng.normal(0, 0.02), true.y + bias[1] + rng.normal(0, 0.02),
                        true.yaw + rng.normal(0, 0.02), true.height + rng.normal(0, 0.03),
                        true.roll + rng.normal(0, 0.01), true.pitch + rng.normal(0, 0.015))
            boxes = []
            box = see(true_cam, true, pts)
            if box and rng.random() < 0.8:
                boxes.append((rng.uniform(0.45, 0.9), tuple(np.array(box) + rng.normal(0, 5, 4))))
            if rng.random() < 0.05:             # a false alarm that does not last
                u, v = rng.uniform(50, 590), rng.uniform(50, 330)
                boxes.append((rng.uniform(0.4, 0.6), (u - 30, v - 30, u + 30, v + 30)))
            finder.add_frame(t, boxes, told)
    return people, finder.survivors()


def score(tilt, height, tilt_error=0.0, lens="standard", runs=25):
    rng = np.random.default_rng(1)
    total = found = right = false = 0
    errors = []
    for _ in range(runs):
        people, tags = mission(rng, tilt, height, tilt_error, lens)
        left = list(tags)
        for _, x, y in people:
            total += 1
            near = min(left, key=lambda s: math.hypot(s["x"] - x, s["y"] - y), default=None)
            if near is None or math.hypot(near["x"] - x, near["y"] - y) > 1.5:
                continue
            left.remove(near)
            found += 1
            errors.append(math.hypot(near["x"] - x, near["y"] - y))
            right += near["cell"] == Grid().cell(x, y)
        false += len(left)
    return found / total, right / total, float(np.median(errors)) if errors else float("nan"), false / runs


def basics():
    cam = Camera(tilt_deg=30)
    hit = floor_hit(cam, Pose(0, 0, 0, 1.0), cam.width / 2, cam.height / 2)
    assert abs(hit[0] - (0.1 + 1 / math.tan(math.radians(30)))) < 1e-6 and abs(hit[1]) < 1e-9
    hit = floor_hit(cam, Pose(2, 3, math.pi / 2, 1.0), cam.width / 2, cam.height / 2)
    assert abs(hit[0] - 2) < 1e-6 and hit[1] > 4        # turned left, so it looks along +y
    assert floor_hit(cam, Pose(0, 0, 0, 1.0), cam.width * 0.9, cam.height / 2)[1] < 0   # right of picture = -y
    level = Camera(tilt_deg=0)
    assert floor_hit(level, Pose(0, 0, 0, 1.0), 320, 180) is None
    nose_down = floor_hit(level, Pose(0, 0, 0, 1.0, pitch=math.radians(30)), 320, 180)
    assert abs(nose_down[0] - (0.1 * math.cos(math.radians(30)) + (1 - 0.05) / math.tan(math.radians(30)))) < 1e-6
    assert Grid().cell(-0.1, 2.3) == (-1, 2)
    m = SurvivorMap()
    m.add_frame(0, [(0.9, (250, 150, 400, 220))], Pose(0, 0, 0, 1.2))
    assert m.survivors() == []                          # one frame is never enough
    print("Basic checks passed.\n")


if __name__ == "__main__":
    basics()
    full = "--full" in sys.argv
    print("25 practice missions per line, 6 survivors each")
    print("lens      height  tilt   found   right square   middle error   false tags per mission")
    for lens in LENS:
        for h in ((0.9, 1.2, 1.5) if full else (1.2,)):
            for tilt in ((0, 25, 35, 45) if full else (35,)):
                f, r, e, x = score(tilt, h, lens=lens)
                print(f"{lens:<9} {h:<7} {tilt:<6} {100 * f:3.0f}%    {100 * r:3.0f}%           {100 * e:3.0f} cm         {x:.2f}",
                      flush=True)
    print("\nIf the camera is really tilted differently from what the software believes (standard, 1.2 m, 35):")
    for d in (0, 2, 5):
        f, r, e, x = score(35, 1.2, d)
        print(f"  wrong by {d} degrees: right square {100 * r:.0f}%, middle error {100 * e:.0f} cm")
