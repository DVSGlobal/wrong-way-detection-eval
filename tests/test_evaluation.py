import numpy as np

from wrongway.evaluation.models import Model
from wrongway.evaluation.trackers import event_of

EVENTS = {
    "a": {"label": "wrong_way", "in_model_test": True},
    "b": {"label": "backing_up", "in_model_test": True},
}


def answer(event, question, **said):
    empty = {"left_end": None, "verdict": None, "confidence": None}
    tokens = {"input_tokens": 1000, "output_tokens": 100}
    return {"event": event, "question": question, "variant": "as_filmed", **empty, **tokens, **said}


def model(*answers, name="a-model"):
    return Model(name, answers, EVENTS)


def test_the_photo_goes_first_and_the_frames_settle_the_doubts():
    sees = model(
        answer("a", "one_photo", left_end="rear", confidence=60),
        answer("a", "six_frames", verdict="wrong_way"),
        answer("b", "one_photo", left_end="rear", confidence=95),
        answer("b", "six_frames", verdict="wrong_way"),
    )
    ways = ("one_photo", "six_frames", "photo_then_six")
    assert [sees.mistakes(EVENTS, way) for way in ways] == [1, 1, 0]


def test_an_alarm_it_did_not_see_still_goes_off():
    assert model(answer("a", "one_photo"), answer("a", "six_frames")).confirms("b", "one_photo")


def test_cost():
    answers = [
        answer("a", "one_photo", left_end="front", confidence=60),
        answer("b", "one_photo", left_end="rear", confidence=95),
        answer("a", "six_frames"),
        answer("b", "six_frames"),
    ]
    assert model(*answers).cost(EVENTS, "one_photo") is None
    opus = model(*answers, name="claude-opus-5-6")
    assert np.isclose(opus.cost(EVENTS, "one_photo"), 6.0)
    assert np.isclose(opus.cost(EVENTS, "photo_then_six"), 9.0)  # half of them need the frames


def test_an_alarm_belongs_to_the_nearest_event():
    t = np.arange(10) * 0.2
    x, y = np.linspace(0.8, 0.4, 10), np.full(10, 0.5)
    alarm = {"t": t, "b": np.stack([x - 0.05, y - 0.05, x + 0.05, y + 0.05], axis=1)}
    assert event_of(alarm, [("near", t, x + 0.02, y), ("nearer", t, x + 0.01, y)]) == "nearer"
    assert event_of(alarm, [("far", t, x, y + 0.3)]) is None
    assert event_of(alarm, [("later", t + 60, x, y)]) is None
