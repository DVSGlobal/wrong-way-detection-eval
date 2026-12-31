import numpy as np
import pytest

from wrongway import trackers

pytest.importorskip("ultralytics")

BOTH = pytest.mark.parametrize("name", ["bot_sort", "first_tracker"])


def box(x, y, width=0.06, height=0.1):
    return [x - width / 2, y - height / 2, x + width / 2, y + height / 2]


def video(*vehicles, times=None):
    """What a detector would say about some vehicles: a list of centers for each one."""
    times = np.arange(len(vehicles[0])) * 0.2 if times is None else times
    for t, centers in zip(times, zip(*vehicles)):
        yield t, np.array([box(*c) for c in centers], np.float32), np.full(len(centers), 0.9)


def drive(start, end, y, pictures=12):
    return [(x, y) for x in np.linspace(start, end, pictures)]


@BOTH
def test_a_fast_motorcycle_is_one_path(name):
    """Its boxes don't even touch from one picture to the next."""
    paths = trackers.load(name).follow(video(drive(0.9, 0.13, 0.5)))
    assert [len(path["t"]) for path in paths] == [12]


@BOTH
def test_two_vehicles_are_two_paths(name):
    paths = trackers.load(name).follow(video(drive(0.9, 0.3, 0.2), drive(0.1, 0.7, 0.8)))
    assert [len(path["t"]) for path in paths] == [12, 12]
    ends = sorted(float(path["b"][-1, 0]) for path in paths)
    assert np.allclose(ends, [0.27, 0.67], atol=1e-6)


@BOTH
def test_it_returns_the_boxes_it_got(name):
    centers = drive(0.8, 0.4, 0.5)
    (path,) = trackers.load(name).follow(video(centers))
    assert np.allclose(path["b"], [box(*c) for c in centers], atol=1e-6)


@BOTH
def test_it_starts_over_after_a_gap(name):
    times = np.concatenate([np.arange(6) * 0.2, 60 + np.arange(6) * 0.2])
    paths = trackers.load(name).follow(video(drive(0.9, 0.3, 0.5), times=times))
    assert [len(path["t"]) for path in paths] == [6, 6]


def test_your_own_file(tmp_path):
    file = tmp_path / "mine.py"
    file.write_text("def follow(frames):\n    return list(frames)\n")
    assert trackers.load(str(file)).follow([1, 2]) == [1, 2]
