"""The whole system on a video file."""

from pathlib import Path

import cv2
import numpy as np

from wrongway import pictures
from wrongway.alarm import SHIFT, furthest, stretch
from wrongway.checker import Checker
from wrongway.detector import detect
from wrongway.trackers.bot_sort import follow
from wrongway.video import pictures as read_pictures
from wrongway.video import pictures_at


def mirrored(path):
    """The same path, as if someone had flipped the picture."""
    x1, y1, x2, y2 = path["b"].T
    return {"t": path["t"], "b": np.stack([1 - x2, y1, 1 - x1, y2], axis=1)}


def find_alarms(video, wrong_way):
    """How far each vehicle went against traffic, and that part of its path, if it's far enough."""
    for path in follow(detect(read_pictures(video))):
        moved, first, last = furthest(path if wrong_way == "left" else mirrored(path))
        if moved >= SHIFT:
            yield moved, stretch(path, first, last)


def what_the_model_sees(alarms, video, wrong_way):
    """The photo and the six frames of each alarm, and when the frames were taken."""
    times = [pictures.moments(path) for _, path in alarms]
    picture = pictures_at(video, [float(t) for one, six in times for t in (one, *six)])
    for (_, path), (one, six) in zip(alarms, times):
        photo = pictures.close_up(picture[one], pictures.box_at(path, one, picture[one]))
        if wrong_way == "right":  # the question is always about the left side
            photo = photo[:, ::-1].copy()
        frames = [pictures.marked(picture[t], pictures.box_at(path, t, picture[t])) for t in six]
        yield photo, frames, six


def save_pictures(folder, number, photo, frames):
    Path(folder).mkdir(parents=True, exist_ok=True)
    named = {"photo": photo} | {f"frame{k}": frame for k, frame in enumerate(frames, 1)}
    for name, picture in named.items():
        cv2.imwrite(f"{folder}/{number:03}-{name}.jpg", picture[:, :, ::-1])


def run(video, wrong_way="left", check=None, url=None, street=None, save=None):
    alarms = sorted(find_alarms(video, wrong_way), key=lambda alarm: alarm[1]["t"][0])
    print(f"{len(alarms)} alarm" + "s" * (len(alarms) != 1))
    seen = what_the_model_sees(alarms, video, wrong_way) if check or save else None
    if check:
        legal = "right" if wrong_way == "left" else "left"
        default = f"Legal traffic always drives toward the {legal} side of the picture."
        checker = Checker(check, street or default, url)
    for number, (moved, path) in enumerate(alarms, 1):
        start, seconds = path["t"][0], path["t"][-1] - path["t"][0]
        line = f"{number}. {int(start // 60)}:{start % 60:04.1f}"
        line += f"  moved {moved:.0%} of the picture in {seconds:.1f} s"
        if seen:
            photo, frames, times = next(seen)
        if save:
            save_pictures(save, number, photo, frames)
        if check:
            jpegs = [pictures.jpeg(frame, 90) for frame in frames]
            wrong, answers = checker(pictures.jpeg(photo, 92), jpegs, times)
            line += f"  ->  {'WRONG WAY' if wrong else 'false alarm'}  {answers[-1]}"
        print(line)
