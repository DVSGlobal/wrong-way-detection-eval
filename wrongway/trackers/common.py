import numpy as np


def drop_repeated(boxes, confidence, limit):
    """Of the boxes that overlap by more than the limit, keeps the most confident one.

    Returns the positions of the boxes that stay.
    """
    order, keep = np.argsort(-confidence), []
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(i)
        top_left = np.maximum(boxes[i, :2], boxes[rest, :2])
        bottom_right = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        shared = np.clip(bottom_right - top_left, 0, None).prod(1)
        area = (boxes[i, 2:] - boxes[i, :2]).prod()
        areas = (boxes[rest, 2:] - boxes[rest, :2]).prod(1)
        order = rest[shared / np.maximum(area + areas - shared, 1e-9) < limit]
    return np.array(keep, int)
