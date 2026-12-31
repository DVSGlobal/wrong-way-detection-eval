"""Step 4: asks a vision model if the vehicle is really going the wrong way, or just backing up.

It sees one photo first. If it isn't sure, it sees six frames. The prompts folder has the exact
words that we tested.
"""

import base64
import json
import re
from importlib.resources import files

SURE = 80  # with this confidence or less, the model has to look at six frames
MAX_TOKENS = 6000
# Only for our own pictures: what the prompts say about them, with the photo and with the frames
ANONYMIZED = (
    "People and licence plates are blurred. ",
    "Everything outside the street is blacked out; people and licence plates are blurred. ",
)


def prompt(name):
    return (files("wrongway") / "prompts" / f"{name}.txt").read_text(encoding="utf-8").strip()


def around_pictures(name):
    """The part of a prompt that goes before the pictures, and the part that goes after them."""
    before, after = re.split(r"\n\n\[[a-z ]+\]\n\n", prompt(name))
    return before, after


def text(words):
    return {"type": "text", "text": words}


def image(jpeg):
    data = base64.b64encode(jpeg).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


def is_sure(answer):
    """Did one photo settle it?"""
    return answer.get("left_end") in ("front", "rear") and (answer.get("confidence") or 0) > SURE


class Checker:
    def __init__(self, model, street, url=None, anonymized=("", "")):
        """
        model: a Claude model, or any name together with url.
        street: one sentence that says how legal traffic moves in the picture.
        url: a local server that speaks Claude's Messages API, like llama.cpp.
        """
        import anthropic

        self.model, self.street, self.anonymized = model, street, anonymized
        local = {"base_url": url, "api_key": "none", "timeout": 3600} if url else {}
        self.client = anthropic.Anthropic(**local)

    def ask(self, content):
        """The answer of the model, and the tokens that it took."""
        message = self.client.messages.create(
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=prompt("system"),
            messages=[{"role": "user", "content": content}],
        )
        said = "".join(block.text for block in message.content if block.type == "text")
        for found in reversed(re.findall(r"\{[^{}]*\}", said)):
            try:
                return json.loads(found), message.usage
            except ValueError:
                pass
        return {}, message.usage  # no answer, or it didn't fit

    def one_photo(self, photo):
        before, after = around_pictures("one_photo")
        before = before.format(hidden=self.anonymized[0])
        return self.ask([text(before), image(photo), text(after)])

    def six_frames(self, frames, seconds):
        before, after = around_pictures("six_frames")
        content = [text(before.format(hidden=self.anonymized[1], street=self.street))]
        for n, (t, frame) in enumerate(zip(seconds, frames), 1):
            content += [text(f"Picture {n}, t = {t - seconds[0]:.1f} s"), image(frame)]
        return self.ask([*content, text(after)])

    def __call__(self, photo, frames, seconds):
        """Is it going the wrong way? Returns that, and what the model answered.

        photo: a JPEG of the vehicle up close, with the side it moves toward on the left.
        frames: six JPEGs of the whole street, and seconds, when each one was taken.
        """
        first, _ = self.one_photo(photo)
        if is_sure(first):
            return first["left_end"] == "front", [first]
        second, _ = self.six_frames(frames, seconds)
        # Without an answer, the alarm stays
        return second.get("verdict", "wrong_way") == "wrong_way", [first, second]
