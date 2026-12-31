"""Turn survivor boxes from the camera into tagged 1 m x 1 m squares on the drone's map.

    places = SurvivorMap(Camera(tilt_deg=35), Grid())
    places.add_frame(time_s, boxes, Pose(x, y, yaw, height, roll, pitch))
    places.survivors()      -> best places, strongest first, at most 6

How it works
  1. The box edges become lines of sight from the camera, which are followed down to the floor.
  2. Sightings close together (and not separated by a wall) are treated as the same person.
  3. A survivor only counts after being seen in several frames, so one-off mistakes disappear.

Directions: x forward, y left, z up, in metres and radians (the ROS convention).
Pitch is positive when the nose points down. This file needs only numpy, not ROS.
"""
import math
from dataclasses import dataclass, field

import numpy as np

BODY_Z = 0.12           # a lying body is seen slightly above the floor
LONGEST_BODY = 2.3      # floor length above this means the person is upright, not lying


@dataclass
class Camera:
    """Arducam IMX708, standard lens. Replace fov with measured values after calibrating."""
    width: int = 640
    height: int = 360
    hfov_deg: float = 66.0
    vfov_deg: float = 41.0
    tilt_deg: float = 35.0      # how far the camera points below level
    forward: float = 0.10       # camera position relative to the drone's centre
    up: float = 0.0

    def ray(self, u, v):
        """Direction of a pixel, in the drone's own frame."""
        right = (u / self.width - 0.5) * 2 * math.tan(math.radians(self.hfov_deg / 2))
        down = (v / self.height - 0.5) * 2 * math.tan(math.radians(self.vfov_deg / 2))
        t = math.radians(self.tilt_deg)
        return np.array([math.cos(t) - down * math.sin(t), -right, -math.sin(t) - down * math.cos(t)])


@dataclass
class Pose:
    x: float
    y: float
    yaw: float
    height: float               # above the floor
    roll: float = 0.0
    pitch: float = 0.0

    def rotation(self):
        cr, sr, cp, sp = math.cos(self.roll), math.sin(self.roll), math.cos(self.pitch), math.sin(self.pitch)
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
                @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
                @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


@dataclass
class Grid:
    """The arena's squares. Set the corner and angle so the lines match the real arena."""
    x0: float = 0.0
    y0: float = 0.0
    yaw: float = 0.0
    size: float = 1.0

    def local(self, x, y):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = x - self.x0, y - self.y0
        return (c * dx + s * dy) / self.size, (-s * dx + c * dy) / self.size

    def cell(self, x, y):
        a, b = self.local(x, y)
        return math.floor(a), math.floor(b)

    def edge_distance(self, x, y):
        """Metres to the nearest grid line. Near zero means the neighbouring square is also possible."""
        return min(min(v - math.floor(v), math.ceil(v) - v) for v in self.local(x, y)) * self.size


def floor_hit(cam, pose, u, v, z=0.0):
    """Where the line of sight through a pixel meets height z. None if it never comes down."""
    rot = pose.rotation()
    start = np.array([pose.x, pose.y, pose.height]) + rot @ np.array([cam.forward, 0, cam.up])
    d = rot @ cam.ray(u, v)
    if d[2] > -0.02 or start[2] <= z:
        return None
    return (start + d * (start[2] - z) / -d[2])[:2]


def locate(cam, pose, box, max_range=5.0):
    """Floor position (x, y) and expected error in metres for one box, or None if it can't be trusted."""
    x1, y1, x2, y2 = box
    if y2 >= cam.height - 2 and (y2 - y1) < 0.25 * cam.height:
        return None             # only a sliver at the bottom edge: the rest of the body is out of view
    mid = (x1 + x2) / 2
    near = floor_hit(cam, pose, mid, min(y2, cam.height), BODY_Z)
    if near is None:
        return None
    far = floor_hit(cam, pose, mid, y1, BODY_Z)
    if far is not None and np.linalg.norm(far - near) < LONGEST_BODY:
        spot = (near + far) / 2                                     # lying: middle of the body
    else:
        feet = floor_hit(cam, pose, mid, min(y2, cam.height), 0.0)  # sitting or standing: at the feet
        away = feet - np.array([pose.x, pose.y])
        spot = feet + away / max(np.linalg.norm(away), 1e-6) * 0.25
    dist = float(np.linalg.norm(spot - np.array([pose.x, pose.y])))
    if dist > max_range:
        return None
    # A small angle error matters more the further away the person is
    err = 0.10 + math.radians(1.5) * (dist ** 2 + pose.height ** 2) / max(pose.height, 0.3)
    # When part of the body is out of the picture, its middle is a guess. Whole views should win.
    if y2 >= cam.height - 2:
        err *= 4
    if x1 <= 2 or x2 >= cam.width - 2:
        err *= 3
    return spot, err


@dataclass
class Track:
    spots: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    confs: list = field(default_factory=list)
    times: list = field(default_factory=list)
    _known: object = None       # last worked-out position, cleared when a sighting is added

    def position(self):
        if self._known is not None:
            return self._known
        p, w = np.array(self.spots), 1 / np.array(self.errors) ** 2
        c = np.average(p, axis=0, weights=w)
        for _ in range(3):      # pull less on sightings that disagree with the rest
            w2 = w / (1 + (np.linalg.norm(p - c, axis=1) / 0.3) ** 2)
            c = np.average(p, axis=0, weights=w2)
        self._known = c
        return c


class SurvivorMap:
    def __init__(self, camera=None, grid=None, min_conf=0.4, min_frames=5, min_seconds=0.5,
                 same_person=1.0, max_survivors=6, wall_between=None):
        """wall_between(p, q) -> True if a wall lies between two points. Optional, from the drone's map."""
        self.cam, self.grid = camera or Camera(), grid or Grid()
        self.min_conf, self.min_frames, self.min_seconds = min_conf, min_frames, min_seconds
        self.same_person, self.max_survivors = same_person, max_survivors
        self.wall_between = wall_between or (lambda p, q: False)
        self.tracks = []

    def add_frame(self, time_s, boxes, pose):
        """boxes: list of (confidence, (x1, y1, x2, y2)) in pixels."""
        used = set()
        for conf, box in sorted(boxes, key=lambda b: -b[0]):
            if conf < self.min_conf:
                continue
            got = locate(self.cam, pose, box)
            if got is None or self.wall_between((pose.x, pose.y), got[0]):
                continue
            spot, err = got
            best = min(((np.linalg.norm(t.position() - spot), i) for i, t in enumerate(self.tracks)
                        if i not in used and not self.wall_between(t.position(), spot)), default=(9e9, -1))
            if best[0] < self.same_person:
                track, i = self.tracks[best[1]], best[1]
            else:
                track, i = Track(), len(self.tracks)
                self.tracks.append(track)
            used.add(i)
            for store, value in ((track.spots, spot), (track.errors, err), (track.confs, conf), (track.times, time_s)):
                store.append(value)
                del store[:-300]
            track._known = None
        self._join()

    def _join(self):
        """Two tracks that have drifted together are the same person."""
        i = 0
        while i < len(self.tracks):
            j = i + 1
            while j < len(self.tracks):
                a, b = self.tracks[i], self.tracks[j]
                p, q = a.position(), b.position()
                if np.linalg.norm(p - q) < 0.6 * self.same_person and not self.wall_between(p, q):
                    for name in ("spots", "errors", "confs", "times"):
                        getattr(a, name).extend(getattr(b, name))
                    a._known = None
                    self.tracks.pop(j)
                else:
                    j += 1
            i += 1

    def survivors(self):
        out = []
        for t in self.tracks:
            if len(t.times) < self.min_frames or max(t.times) - min(t.times) < self.min_seconds:
                continue
            x, y = t.position()
            out.append({"x": round(float(x), 2), "y": round(float(y), 2), "cell": self.grid.cell(x, y),
                        "to_grid_line": round(float(self.grid.edge_distance(x, y)), 2),
                        "frames": len(t.times), "confidence": round(float(np.mean(t.confs)), 2)})
        out.sort(key=lambda s: -s["frames"] * s["confidence"])
        return out[:self.max_survivors]
