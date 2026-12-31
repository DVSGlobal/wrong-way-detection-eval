import base64

import pytest

from wrongway.checker import Checker, around_pictures


class Fake(Checker):
    """A model that has its answers ready."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []
        self.street, self.anonymized = "Legal traffic drives to the right.", ("", "")

    def ask(self, content):
        self.asked.append(content)
        return self.answers.pop(0), None


def check(*answers):
    model = Fake(*answers)
    wrong_way, _ = model(b"photo", [b"frame"] * 6, [0, 1, 2, 3, 4, 5])
    return wrong_way, len(model.asked)


@pytest.mark.parametrize("end, wrong_way", [("front", True), ("rear", False)])
def test_one_photo_is_enough_when_it_is_sure(end, wrong_way):
    assert check({"left_end": end, "confidence": 95}) == (wrong_way, 1)


@pytest.mark.parametrize(
    "photo",
    [{"left_end": "front", "confidence": 80}, {"left_end": "unclear", "confidence": 99}, {}],
)
def test_it_sees_six_frames_when_it_is_not(photo):
    assert check(photo, {"verdict": "backing_up"}) == (False, 2)
    assert check(photo, {"verdict": "wrong_way"}) == (True, 2)


def test_without_an_answer_the_alarm_stays():
    assert check({}, {}) == (True, 2)


def test_what_it_sends():
    model = Fake({}, {})
    model(b"photo", [b"frame"] * 6, [10, 11, 12, 13, 14, 15])
    one, six = ([block["type"] for block in content] for content in model.asked)
    assert one == ["text", "image", "text"]
    assert six == ["text", *["text", "image"] * 6, "text"]
    assert base64.b64decode(model.asked[0][1]["source"]["data"]) == b"photo"
    assert model.street in model.asked[1][0]["text"]
    assert model.asked[1][3]["text"] == "Picture 2, t = 1.0 s"


@pytest.mark.parametrize("name", ["one_photo", "six_frames"])
def test_prompts(name):
    before, after = around_pictures(name)
    assert "{hidden}" in before
    assert after.startswith("Answer with one JSON object")
