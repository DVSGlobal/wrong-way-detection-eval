"""The tracker of the final system: BoT-SORT from Ultralytics, with its AI off and less strict.

At five frames a second, a fast motorcycle barely overlaps itself from one picture to the next. So
we make every box three times as wide and tall before comparing, accept almost any overlap, and
ignore how sure the detector was. We chose these settings on the first day of video.
"""

from types import SimpleNamespace

import numpy as np
from ultralytics.trackers.bot_sort import BOTSORT

from wrongway.trackers.common import drop_repeated

BIGGER = 2.0  # every box grows by 200%, that is, three times as wide and tall
REPEATED = 0.35  # when two boxes overlap by more than this, only the most confident one stays
MAX_GAP = 1.2  # seconds without pictures before it starts over
MIN_BOXES = 4  # shorter paths are dropped
SIZE = np.array([960, 540, 960, 540], np.float32)  # BoT-SORT works in pixels
SETTINGS = {
    "match_thresh": 0.985,  # accept almost any overlap (default: 0.8, which asks for 20%)
    "fuse_score": False,  # ignore how sure the detector was (default: True)
    "track_buffer": 3,  # forget a lost vehicle after 3 pictures (default: 30)
    # from here on, the library's defaults
    "track_high_thresh": 0.25,
    "track_low_thresh": 0.1,
    "new_track_thresh": 0.25,
    "gmc_method": "sparseOptFlow",
    "proximity_thresh": 0.5,
    "appearance_thresh": 0.8,
    "with_reid": False,
    "model": "auto",
}


class Boxes:
    """The minimum that BoT-SORT reads from a detector's result."""

    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = xyxy, conf, cls
        self.xywh = np.concatenate(
            [(xyxy[:, :2] + xyxy[:, 2:]) / 2, xyxy[:, 2:] - xyxy[:, :2]], axis=1
        )

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, keep):
        return Boxes(self.xyxy[keep], self.conf[keep], self.cls[keep])


def enlarge(boxes):
    """The boxes in pixels, bigger."""
    if not len(boxes):
        return np.zeros((0, 4), np.float32)
    pixels = boxes * SIZE
    margin = (pixels[:, 2:] - pixels[:, :2]) * BIGGER / 2
    return np.concatenate([pixels[:, :2] - margin, pixels[:, 2:] + margin], axis=1)


def follow(frames):
    paths, live, tracker, last = [], {}, None, None

    def close():
        for steps in live.values():
            if len(steps) >= MIN_BOXES:
                t, b = zip(*steps)
                paths.append({"t": np.array(t), "b": np.array(b, np.float32)})
        live.clear()

    for t, boxes, confidence in frames:
        if tracker is None or t - last > MAX_GAP or t < last:
            close()
            tracker = BOTSORT(args=SimpleNamespace(**SETTINGS))
        last = t
        if len(boxes):
            keep = drop_repeated(boxes, confidence, REPEATED)
            boxes, confidence = boxes[keep], confidence[keep]
        # The class slot carries the number of the box, so we can get its real size back
        numbers = np.arange(len(confidence))
        for track in tracker.update(Boxes(enlarge(boxes), confidence, numbers), None):
            live.setdefault(int(track[4]), []).append((t, boxes[int(track[-2])]))
    close()
    return paths
