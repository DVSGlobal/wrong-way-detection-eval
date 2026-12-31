"""The tracker we wrote first. It links each box to the path whose expected position is closest.

The distance is measured in box diagonals, so two boxes don't have to touch. We used it, on the
boxes of five detectors, to collect the alarms that every vision model answered. BoT-SORT catches
the same vehicles once it's less strict, so the final system uses that one.

We chose these values on the first day of video, with the boxes of YOLO26 s.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from wrongway.trackers.common import drop_repeated

START, CONTINUE = 0.25, 0.10  # confidence needed to start a path, and to continue one
# How far the next box can be, in diagonals
NEW = 1.1  # for a path with a single box
MOVING = 0.65
PARKED = 0.35
WAITING = 0.5  # how much further it can be for each second without a box
MAX_RESIZE = 2.6  # the largest change of area between two boxes
FORGET = 1.0  # seconds without a box before a path ends
NEWEST = 0.5  # weight of the latest speed
REPEATED = 0.7  # when two boxes overlap by more than this, only the most confident one stays
MAX_GAP = 2  # seconds without pictures before it starts over
MIN_BOXES = 4  # shorter paths are dropped
JOIN_GAP = 1.6  # seconds between two pieces of the same path
WIDTH, HEIGHT = 16, 9  # shape of the picture
IMPOSSIBLE = 99.0


def middle(b):
    x, y = (b[..., 0] + b[..., 2]) * WIDTH / 2, (b[..., 1] + b[..., 3]) * HEIGHT / 2
    return np.stack([x, y], -1)


def size(b):
    return (b[..., 2] - b[..., 0]) * WIDTH, (b[..., 3] - b[..., 1]) * HEIGHT


class Path:
    def __init__(self, t, b):
        self.t, self.b, self.speed, self.still = [t], [b], np.zeros(2), 0
        self.look(b)

    def look(self, b):
        w, h = size(b)
        self.at, self.diagonal, self.area = middle(b), float(np.hypot(w, h)), w * h

    def add(self, t, b):
        before, seconds = self.at, max(t - self.t[-1], 0.05)
        self.look(b)
        speed = (self.at - before) / seconds
        first = len(self.t) == 1
        self.speed = speed if first else (1 - NEWEST) * self.speed + NEWEST * speed
        self.t.append(t)
        self.b.append(b)
        self.still = self.still + 1 if np.hypot(*self.speed) < 0.25 * self.diagonal else 0

    @property
    def parked(self):
        return self.still >= 5

    @property
    def reach(self):
        return PARKED if self.parked else NEW if len(self.t) == 1 else MOVING

    def extend(self, other):
        self.t += other.t
        self.b += other.b
        self.speed, self.at, self.still = other.speed, other.at, other.still
        self.diagonal, self.area = other.diagonal, other.area


def link(live, t, b, conf):
    """Adds each box to a live path, or starts a new one with it."""
    free = np.ones(len(conf), bool)
    if live and len(conf):
        cost = costs(live, t, b, conf)
        for confident in (True, False):  # the confident boxes first, then the rest
            columns = np.flatnonzero(free & ((conf >= START) == confident))
            rows = np.array([k for k, path in enumerate(live) if path.t[-1] < t], int)
            if not len(rows) or not len(columns):
                continue
            for r, c in zip(*linear_sum_assignment(cost[np.ix_(rows, columns)])):
                if cost[rows[r], columns[c]] < IMPOSSIBLE:
                    live[rows[r]].add(t, b[columns[c]])
                    free[columns[c]] = False
    live.extend(Path(t, b[k]) for k in np.flatnonzero(free & (conf >= START)))


def costs(live, t, b, conf):
    """How badly each box (column) fits each live path (row)."""
    w, h = size(b)
    diagonal, area = np.hypot(w, h), w * h
    wait = np.array([t - path.t[-1] for path in live])
    expected = np.array([path.at + path.speed * min(s, 0.8) for path, s in zip(live, wait)])
    diagonals = np.array([path.diagonal for path in live])[:, None]
    distance = np.linalg.norm(middle(b)[None] - expected[:, None], axis=2)
    distance = distance / ((diagonals + diagonal[None]) / 2)
    areas = np.array([path.area for path in live])[:, None]
    resize = np.abs(np.log(np.maximum(area[None], 1e-6) / np.maximum(areas, 1e-6)))
    reach = np.array([path.reach for path in live]) * (1 + WAITING * np.clip(wait - 0.25, 0, 1.5))
    possible = (distance < reach[:, None]) & (resize < np.log(MAX_RESIZE))
    return np.where(possible, distance + 0.35 * resize + 0.15 * (1 - conf[None]), IMPOSSIBLE)


def join(paths):
    """Joins the pieces of a path that broke when something covered the vehicle for a moment."""
    paths, used, joined = sorted(paths, key=lambda path: path.t[0]), set(), []
    for i, path in enumerate(paths):
        if i in used:
            continue
        while not path.parked:
            following = next_piece(path, paths, i, used)
            if following is None:
                break
            used.add(following)
            path.extend(paths[following])
        joined.append(path)
    return joined


def next_piece(path, paths, i, used):
    """The path that seems to continue this one, if there is any."""
    best = None
    for j in range(i + 1, len(paths)):
        other = paths[j]
        wait = other.t[0] - path.t[-1]
        if wait > JOIN_GAP:
            break
        if j in used or wait <= 0:
            continue
        first = middle(other.b[0])
        w, h = size(other.b[0])
        distance = np.hypot(*(path.at + path.speed * wait - first))
        distance = distance / ((path.diagonal + np.hypot(w, h)) / 2)
        k = min(6, len(other.t) - 1)
        speed = (middle(other.b[k]) - first) / max(other.t[k] - other.t[0], 0.1)
        same_way = path.speed @ speed > 0.3 * np.hypot(*path.speed) * np.hypot(*speed)
        resize = abs(np.log(max(w * h, 1e-6) / max(path.area, 1e-6)))
        if distance < 0.9 and same_way and resize < np.log(3):
            if best is None or distance < best[0]:
                best = distance, j
    return best and best[1]


def follow(frames):
    live, done, paths, last = [], [], [], None

    def close():
        done.extend(path for path in live if len(path.t) >= MIN_BOXES)
        for path in join(done):
            paths.append({"t": np.array(path.t), "b": np.array(path.b, np.float32)})
        live.clear()
        done.clear()

    for t, b, conf in frames:
        if last is not None and (t - last > MAX_GAP or t < last):
            close()
        last = t
        lost = [path for path in live if t - path.t[-1] > FORGET]
        done.extend(path for path in lost if len(path.t) >= MIN_BOXES)
        live[:] = [path for path in live if t - path.t[-1] <= FORGET]
        keep = conf >= CONTINUE
        b, conf = b[keep], conf[keep]
        if len(b):
            keep = drop_repeated(b, conf, REPEATED)
            b, conf = b[keep], conf[keep]
        link(live, t, b, conf)
    close()
    return paths
