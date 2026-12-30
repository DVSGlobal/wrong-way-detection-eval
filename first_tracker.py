"""The tracker we wrote first. It links each box to the path whose expected position is closest, measured in box diagonals, so two boxes don't have to touch.

We used it, on the boxes of five detectors, to collect the alarms that every vision model answered. BoT-SORT catches the same vehicles once it is loosened, so the final system uses that one.
We chose these values on October 21's video, with the boxes of YOLO26 s.

paths = follow(frames), the same as in tracking.py. You can use this file as a template to test your own tracker: python evaluate.py --tracker first_tracker.py"""
import numpy as np
from scipy.optimize import linear_sum_assignment

START, CONTINUE = 0.25, 0.10     # confidence needed to start a path, and to continue one
NEW, MOVING, STILL = 1.1, 0.65, 0.35   # how far the next box can be, in diagonals: for a path with one box, a moving vehicle and a parked one
WAITING = 0.5                    # how much further it can be for each second without a box
AREA = 2.6                       # the largest change of size between two boxes
FORGET = 1.0                     # seconds without a box before a path ends
NEWEST = 0.5                     # weight of the latest speed
REPEATED = 0.7                   # when two boxes overlap by more than this, only the most confident one stays
W, H = 16, 9                     # shape of the picture


def middle(b): return np.stack([(b[..., 0] + b[..., 2]) * W / 2, (b[..., 1] + b[..., 3]) * H / 2], -1)
def size(b): return (b[..., 2] - b[..., 0]) * W, (b[..., 3] - b[..., 1]) * H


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
        self.speed = speed if len(self.t) == 1 else (1 - NEWEST) * self.speed + NEWEST * speed
        self.t.append(t); self.b.append(b)
        self.still = self.still + 1 if np.hypot(*self.speed) < 0.25 * self.diagonal else 0


def drop_repeated(b, conf):
    order, keep = np.argsort(-conf), []
    while len(order):
        i, rest = order[0], order[1:]; keep.append(i)
        inter = np.clip(np.minimum(b[i, 2:], b[rest, 2:]) - np.maximum(b[i, :2], b[rest, :2]), 0, None).prod(1)
        union = (b[i, 2:] - b[i, :2]).prod() + (b[rest, 2:] - b[rest, :2]).prod(1) - inter
        order = rest[inter / np.maximum(union, 1e-9) < REPEATED]
    return np.array(keep, int)


def link(live, t, b, conf):
    """Adds each box to a live path, or starts a new one with it."""
    free = np.ones(len(conf), bool)
    if live and len(conf):
        w, h = size(b); diagonal, area = np.hypot(w, h), w * h
        wait = np.array([t - p.t[-1] for p in live])
        expected = np.array([p.at + p.speed * min(s, 0.8) for p, s in zip(live, wait)])
        far = np.linalg.norm(middle(b)[None] - expected[:, None], axis=2) / ((np.array([p.diagonal for p in live])[:, None] + diagonal[None]) / 2)
        resize = np.abs(np.log(np.maximum(area[None], 1e-6) / np.maximum(np.array([p.area for p in live])[:, None], 1e-6)))
        limit = np.array([STILL if p.still >= 5 else NEW if len(p.t) == 1 else MOVING for p in live]) * (1 + WAITING * np.clip(wait - 0.25, 0, 1.5))
        allowed = (far < limit[:, None]) & (resize < np.log(AREA))
        cost = np.where(allowed, far + 0.35 * resize + 0.15 * (1 - conf[None]), 99.0)
        for sure in (True, False):   # the confident boxes first, then the rest
            j = np.flatnonzero(free & ((conf >= START) == sure))
            i = np.array([k for k, p in enumerate(live) if p.t[-1] < t], int)
            if not len(i) or not len(j): continue
            for r, c in zip(*linear_sum_assignment(cost[np.ix_(i, j)])):
                if cost[i[r], j[c]] < 99: live[i[r]].add(t, b[j[c]]); free[j[c]] = False
    live.extend(Path(t, b[k]) for k in np.flatnonzero(free & (conf >= START)))


def join(paths, gap=1.6):
    """Joins the pieces of a path that broke when something covered the vehicle for a moment."""
    paths, used, out = sorted(paths, key=lambda p: p.t[0]), set(), []
    for i, p in enumerate(paths):
        if i in used: continue
        while p.still < 5:
            best = None
            for j in range(i + 1, len(paths)):
                q = paths[j]; wait = q.t[0] - p.t[-1]
                if wait > gap: break
                if j in used or wait <= 0: continue
                first = middle(q.b[0]); w, h = size(q.b[0])
                far = np.hypot(*(p.at + p.speed * wait - first)) / ((p.diagonal + np.hypot(w, h)) / 2)
                k = min(6, len(q.t) - 1); speed = (middle(q.b[k]) - first) / max(q.t[k] - q.t[0], 0.1)
                same_way = p.speed @ speed > 0.3 * np.hypot(*p.speed) * np.hypot(*speed)
                if far < 0.9 and same_way and abs(np.log(max(w * h, 1e-6) / max(p.area, 1e-6))) < np.log(3) and (best is None or far < best[0]): best = far, j
            if best is None: break
            q = paths[best[1]]; used.add(best[1]); p.t += q.t; p.b += q.b
            p.speed, p.at, p.diagonal, p.area, p.still = q.speed, q.at, q.diagonal, q.area, q.still
        out.append(p)
    return out


def follow(frames):
    live, done, paths, last = [], [], [], None
    def close():
        done.extend(p for p in live if len(p.t) >= 4); live.clear()
        paths.extend({'t': np.array(p.t), 'b': np.array(p.b, np.float32)} for p in join(done)); done.clear()
    for t, b, conf in frames:
        if last is not None and (t - last > 2 or t < last): close()
        last = t
        done.extend(p for p in live if t - p.t[-1] > FORGET and len(p.t) >= 4)
        live[:] = [p for p in live if t - p.t[-1] <= FORGET]
        k = conf >= CONTINUE; b, conf = b[k], conf[k]
        if len(b): k = drop_repeated(b, conf); b, conf = b[k], conf[k]
        link(live, t, b, conf)
    close(); return paths
