"""The alarm: a vehicle moved against traffic by at least 15% of the picture's width. On our street that means to the left.

The path also has to look like one vehicle driving: at least 4 boxes and 0.8 seconds, 75% of the movement to the left,
and no jump between two boxes longer than 40% of the whole distance. Only the last 15 seconds count.
We chose these values on October 21's video.

A path is {'t': times in seconds, 'b': boxes}. Boxes are x1, y1, x2, y2 as a share of the picture."""
import numpy as np

SHIFT = 0.15      # how far it has to move, as a share of the picture's width
BOXES = 4
SECONDS = 0.8
LEFTWARD = 0.75
JUMP = 0.4
WINDOW = 15.0


def center(path):
    return (path['b'][:, 0] + path['b'][:, 2]) / 2


def shifts(path):
    """For each point: how far the vehicle has moved to the left, and the point where that movement started."""
    t, x = path['t'], center(path)
    step = np.diff(x)
    left = np.concatenate([[0], np.cumsum(np.clip(-step, 0, None))])
    both = np.concatenate([[0], np.cumsum(np.abs(step))])
    shift, start = np.zeros(len(t)), np.zeros(len(t), int)
    for i in range(BOXES - 1, len(t)):
        first = np.searchsorted(t, t[i] - WINDOW)
        j = first + int(np.argmax(x[first:i + 1]))   # where it was furthest to the right
        moved = x[j] - x[i]
        if moved < 0.03 or i - j + 1 < BOXES or t[i] - t[j] < SECONDS:
            continue
        if (left[i] - left[j]) / max(both[i] - both[j], 1e-9) >= LEFTWARD and (-step[j:i]).max() <= JUMP * moved:
            shift[i], start[i] = moved, j
    return shift, start


def alarm(path, minimum=SHIFT):
    """The point where the alarm goes off and the point where the movement started, or None if there is no alarm."""
    shift, start = shifts(path)
    i = np.flatnonzero(shift >= minimum)
    return (int(i[0]), int(start[i[0]])) if len(i) else None
