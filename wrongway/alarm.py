"""Step 3: decides when the alarm goes off.

A vehicle sets it off when it moves against traffic by at least 15% of the picture's width. On our
street, against traffic means to the left. The path also has to look like one vehicle driving: at
least 4 boxes and 0.8 seconds, 75% of the movement to the left, and no jump between two boxes longer
than 40% of the whole distance. Only the last 15 seconds count.

We chose these values on the first day of video, which isn't part of the test.

A path is {"t": times in seconds, "b": boxes}. Boxes are x1, y1, x2, y2 as a share of the picture.
"""

import numpy as np

SHIFT = 0.15  # how far it has to move, as a share of the picture's width
MIN_BOXES = 4
MIN_SECONDS = 0.8
MIN_MOVE = 0.03  # less than this doesn't count as moving
LEFTWARD = 0.75  # share of the movement that has to go to the left
MAX_JUMP = 0.4  # longest step between two boxes, as a share of the whole distance
WINDOW = 15.0  # seconds


def center(path):
    """The horizontal center of each box."""
    return (path["b"][:, 0] + path["b"][:, 2]) / 2


def shifts(path):
    """For each point: how far the vehicle moved to the left, and where that movement started."""
    t, x = path["t"], center(path)
    step = np.diff(x)
    leftward = np.concatenate([[0], np.cumsum(np.clip(-step, 0, None))])
    total = np.concatenate([[0], np.cumsum(np.abs(step))])
    shift, start = np.zeros(len(t)), np.zeros(len(t), int)
    for i in range(MIN_BOXES - 1, len(t)):
        first = np.searchsorted(t, t[i] - WINDOW)
        j = first + int(np.argmax(x[first : i + 1]))  # where it was furthest to the right
        moved = x[j] - x[i]
        if moved < MIN_MOVE or i - j + 1 < MIN_BOXES or t[i] - t[j] < MIN_SECONDS:
            continue
        mostly_left = (leftward[i] - leftward[j]) / max(total[i] - total[j], 1e-9) >= LEFTWARD
        if mostly_left and (-step[j:i]).max() <= MAX_JUMP * moved:
            shift[i], start[i] = moved, j
    return shift, start


def alarm(path, minimum=SHIFT):
    """The point where the alarm goes off and the one where the movement started, or None."""
    shift, start = shifts(path)
    over = np.flatnonzero(shift >= minimum)
    return (int(over[0]), int(start[over[0]])) if len(over) else None


def furthest(path):
    """Where the vehicle went furthest against traffic: how far, and the first and last points."""
    shift, start = shifts(path)
    last = int(np.argmax(shift))
    return shift[last], int(start[last]), last


def stretch(path, first, last):
    """The part of a path between two points, both included."""
    return {key: values[first : last + 1] for key, values in path.items()}
