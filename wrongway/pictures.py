"""Step 4: prepares what a vision model sees for each alarm, one photo and six frames."""

import cv2
import numpy as np

BACKGROUND = (24, 30, 38)
MAGENTA = (255, 0, 255)


def moments(path):
    """When to take the photo and the six frames.

    The photo is for the biggest box that doesn't touch the edges of the picture.
    """
    t, b = path["t"], path["b"]
    whole = (b[:, 0] > 0.01) & (b[:, 2] < 0.985) & (b[:, 3] < 0.985)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return t[np.argmax(np.where(whole, area, area / 1000))], np.linspace(t[0], t[-1], 6)


def box_at(path, t, picture):
    """Where the vehicle is at some moment, in pixels."""
    height, width = picture.shape[:2]
    box = np.array([np.interp(t, path["t"], path["b"][:, k]) for k in range(4)])
    return box * [width, height, width, height]


def close_up(picture, box, side=448, margin=1.35):
    """A square with the vehicle in the middle."""
    half = max(box[2] - box[0], box[3] - box[1], picture.shape[1] / 32) * margin / 2
    edge = int(half) + 2
    picture = cv2.copyMakeBorder(
        picture, edge, edge, edge, edge, cv2.BORDER_CONSTANT, value=BACKGROUND
    )
    x = int((box[0] + box[2]) / 2 - half + edge)
    y = int((box[1] + box[3]) / 2 - half + edge)
    size = int(2 * half)
    smooth = cv2.INTER_CUBIC if size < side else cv2.INTER_AREA
    return cv2.resize(picture[y : y + size, x : x + size], (side, side), interpolation=smooth)


def marked(picture, box, width=896):
    """The whole picture, with a magenta box around the vehicle."""
    scale = width / picture.shape[1]
    height = round(picture.shape[0] * scale)
    picture = cv2.resize(picture, (width, height), interpolation=cv2.INTER_AREA)
    x1, y1, x2, y2 = np.round(box * scale).astype(int).tolist()
    top_left = max(1, x1 - 3), max(1, y1 - 3)
    bottom_right = min(width - 2, x2 + 3), min(height - 2, y2 + 3)
    return cv2.rectangle(picture, top_left, bottom_right, MAGENTA, 2)


def jpeg(picture, quality):
    bgr = cv2.cvtColor(picture, cv2.COLOR_RGB2BGR)
    return cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
