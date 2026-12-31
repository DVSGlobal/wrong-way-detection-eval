"""How many wrong-way vehicles set off the alarm with a tracker, and how many false alarms."""

import collections
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow.parquet as pq

from wrongway import trackers
from wrongway.alarm import SHIFT, center, furthest, stretch
from wrongway.evaluation.dataset import days_of_video, read

CORNERS = ("x1", "y1", "x2", "y2")
NEAR = 0.12  # how far an alarm can be from the event it belongs to, as a share of the picture


def alarms(job):
    """The alarms of a tracker on some of the clips in a file, as (clip, path)."""
    name, file, part, parts = job
    tracker = trackers.load(name)
    table = pq.read_table(file, columns=["clip", "time", *CORNERS, "confidence"])
    table = table.filter(table["clip"].to_numpy() % parts == part)
    clip, t, confidence = (table[c].to_numpy() for c in ("clip", "time", "confidence"))
    boxes = np.stack([table[c].to_numpy() for c in CORNERS], axis=1)
    new_picture = np.flatnonzero((np.diff(clip) != 0) | (np.diff(t) != 0)) + 1
    pictures = itertools.pairwise([0, *new_picture, len(t)])
    found = []
    for number, group in itertools.groupby(pictures, key=lambda p: clip[p[0]]):
        for path in tracker.follow((t[i], boxes[i:j], confidence[i:j]) for i, j in group):
            moved, first, last = furthest(path)
            if moved >= SHIFT:
                found.append((int(number), stretch(path, first, last)))
    return found


def event_of(alarm, paths):
    """The labelled event that an alarm belongs to: the nearest one of its clip in time and place.

    We first matched them by how much their boxes overlap. This is simpler and gives the counts in
    results/trackers.csv, except for FastTracker once tuned: one false alarm less.
    """
    t, x, y = alarm["t"], center(alarm), (alarm["b"][:, 1] + alarm["b"][:, 3]) / 2
    nearest, best = None, NEAR
    for event, u, v, w in paths:
        if u[0] > t[-1] + 3 or u[-1] < t[0] - 3:
            continue
        start, end = max(t[0], u[0]), min(t[-1], u[-1])
        if end - start >= 0.3:  # both at the same time: the usual distance between them
            when = np.linspace(start, end, 9)
            across = np.interp(when, t, x) - np.interp(when, u, v)
            down = np.interp(when, t, y) - np.interp(when, u, w)
            distance = np.median(np.hypot(across, down))
        else:  # one after the other: from the end of one to the start of the other
            before = np.hypot(x[0] - v[-1], y[0] - w[-1])
            after = np.hypot(x[-1] - v[0], y[-1] - w[0])
            distance = 0.02 + min(before, after)
        if distance < best:
            nearest, best = event, distance
    return nearest


def event_paths(data, events):
    """Where each event was at each moment, by clip."""
    steps, paths = collections.defaultdict(list), collections.defaultdict(list)
    for row in read(data, "event_paths"):
        if row["event"] in events:
            x, y = (row["x1"] + row["x2"]) / 2, (row["y1"] + row["y2"]) / 2
            steps[row["clip"], row["event"], row["path"]].append((row["time"], x, y))
    for (clip, event, _), path in steps.items():
        paths[clip].append((event, *np.array(path).T))
    return paths


def evaluate(data, name, workers, tuning=False):
    split = "tuning" if tuning else "test"
    events = {event["id"]: event for event in read(data, "events") if event["split"] == split}
    paths = event_paths(data, events)
    files = sorted((data / "boxes").glob(f"{split}*.parquet"))
    parts = -(-2 * workers // len(files))
    jobs = [(name, file, part, parts) for file in files for part in range(parts)]
    found, loose = set(), 0
    with ProcessPoolExecutor(workers) as pool:
        for n, some in enumerate(pool.map(alarms, jobs), 1):
            print(f"\r{n} of {len(jobs)} parts", end="", flush=True)
            for clip, alarm in some:
                event = event_of(alarm, paths[clip])
                if event:
                    found.add(event)
                else:
                    loose += 1
    wrong_way = {i for i, event in events.items() if event["label"] == "wrong_way"}
    false = len(found - wrong_way) + loose
    days = 1 if tuning else days_of_video(data)
    print(
        f"\r{name}: {len(found & wrong_way)} of {len(wrong_way)} caught, "
        f"{false} false alarms ({false / days:.2f} a day)"
    )
    print("missed: " + (", ".join(sorted(wrong_way - found)) or "none"))
