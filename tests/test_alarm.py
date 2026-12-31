import numpy as np

from wrongway.alarm import alarm, furthest, stretch


def path(x):
    """A vehicle whose center is at each of these points, five pictures a second."""
    x = np.asarray(x, float)
    top, bottom = np.full(len(x), 0.4), np.full(len(x), 0.5)
    return {"t": np.arange(len(x)) * 0.2, "b": np.stack([x - 0.05, top, x + 0.05, bottom], axis=1)}


def test_against_traffic():
    assert alarm(path(np.linspace(0.8, 0.5, 13)))


def test_with_traffic():
    assert alarm(path(np.linspace(0.5, 0.8, 13))) is None


def test_too_short():
    assert alarm(path(np.linspace(0.8, 0.68, 13))) is None


def test_too_fast_to_be_real():
    assert alarm(path([0.8, 0.7, 0.6, 0.5])) is None


def test_a_jump_to_another_vehicle():
    assert alarm(path([0.8] * 6 + [0.5] * 6)) is None


def test_back_and_forth():
    assert alarm(path(0.6 + 0.09 * np.cos(np.arange(30)))) is None


def test_it_goes_off_before_the_vehicle_leaves():
    fired, start = alarm(path(np.linspace(0.8, 0.2, 13)))
    assert (start, fired) == (0, 4)


def test_furthest():
    vehicle = path([0.6, 0.7, 0.8, 0.7, 0.6, 0.5, 0.4, 0.45])
    moved, first, last = furthest(vehicle)
    assert (round(moved, 6), first, last) == (0.4, 2, 6)
    assert len(stretch(vehicle, first, last)["t"]) == 5
