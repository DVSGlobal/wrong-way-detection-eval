"""The tracking step of the final system: BoT-SORT from Ultralytics (pip install ultralytics==8.4.69) with its AI off, loosened on October 21's video.

paths = follow(frames)
  frames: (time in seconds, boxes, confidences) for each picture, in order, five a second. Boxes are x1, y1, x2, y2 as a share of the picture: vehicles only, confidence of at least 0.1.
  paths: [{'t': times, 'b': boxes}]. alarm(path), in rule.py, tells you if the alarm goes off for one of them."""
import numpy as np
from types import SimpleNamespace
from ultralytics.trackers.bot_sort import BOTSORT

BIGGER = 2.0      # every box 200% bigger, that is, three times as wide and tall
REPEATED = 0.35   # when two boxes overlap by more than this, only the most confident one stays
SETTINGS = dict(
    match_thresh=0.985,   # accept almost any overlap (default 0.8, which asks for 20%)
    fuse_score=False,     # ignore how sure the detector was (default True)
    track_buffer=3,       # forget a lost vehicle after 3 pictures (default 30)
    # from here on, the library's defaults
    track_high_thresh=0.25, track_low_thresh=0.1, new_track_thresh=0.25, gmc_method='sparseOptFlow', proximity_thresh=0.5, appearance_thresh=0.8, with_reid=False, model='auto')
SIZE = np.array([960, 540, 960, 540], np.float32)


class Boxes:
    """The minimum BoT-SORT reads from a detector's result."""
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = xyxy, conf, cls
        self.xywh = np.concatenate([(xyxy[:, :2] + xyxy[:, 2:]) / 2, xyxy[:, 2:] - xyxy[:, :2]], 1)
    def __len__(self): return len(self.conf)
    def __getitem__(self, k): return Boxes(self.xyxy[k], self.conf[k], self.cls[k])


def drop_repeated(b, conf, limit=REPEATED):
    order, keep = np.argsort(-conf), []
    while len(order):
        i, rest = order[0], order[1:]; keep.append(i)
        inter = np.clip(np.minimum(b[i, 2:], b[rest, 2:]) - np.maximum(b[i, :2], b[rest, :2]), 0, None).prod(1)
        union = (b[i, 2:] - b[i, :2]).prod() + (b[rest, 2:] - b[rest, :2]).prod(1) - inter
        order = rest[inter / np.maximum(union, 1e-9) < limit]
    return np.array(keep, int)


def follow(frames):
    tracker, last, live, paths = None, None, {}, []
    def close():
        paths.extend({'t': np.array([t for t, _ in v]), 'b': np.array([b for _, b in v], np.float32)} for v in live.values() if len(v) >= 4); live.clear()
    for t, b, conf in frames:
        if tracker is None or t - last > 1.2 or t < last: close(); tracker = BOTSORT(args=SimpleNamespace(**SETTINGS))   # start over after a gap in the video
        last = t
        if len(b): k = drop_repeated(b, conf); b, conf = b[k], conf[k]
        x = b * SIZE if len(b) else np.zeros((0, 4), np.float32)
        half = (x[:, 2:] - x[:, :2]) * BIGGER / 2; x = np.concatenate([x[:, :2] - half, x[:, 2:] + half], 1)
        for q in tracker.update(Boxes(x, conf, np.arange(len(conf))), None): live.setdefault(int(q[4]), []).append((t, b[int(q[-2])]))   # the class slot carries the number of the box, to keep its real size
    close(); return paths
