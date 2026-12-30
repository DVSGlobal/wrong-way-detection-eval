"""Asks a vision model if the vehicle behind an alarm is really going the wrong way, or just backing up.

It sees one photo first. If it isn't sure, it sees six frames. These are the prompts we tested. The only difference is that ours
also said that the pictures were anonymized (HIDDEN)."""
import base64
import json
import re
import anthropic
import cv2
import numpy as np

SURE = 80   # with this confidence or less, it looks at six frames
SYSTEM = 'You review alarms from a fixed street camera. Answer only with the JSON object that is asked for.'
HIDDEN = ('People and licence plates are blurred. ', 'Everything outside the street is blacked out; people and licence plates are blurred. ')   # for our pictures: with the photo, and with the frames
PHOTO = ('This picture comes from a fixed street camera. {hidden}Look at the vehicle in the middle. Which end of it is on the left side of the picture: its front or its rear?',
         'Answer with one JSON object and nothing else:\n{"left_end": "front" | "rear" | "unclear", "confidence": 0-100}')
FRAMES = ('A fixed camera looks down a one-way street. {hidden}{street}\n\nThe six pictures below are in time order. A magenta box marks one vehicle. Work out what that vehicle does.',
          'Answer with one JSON object and nothing else:\n{"direction": "with_traffic" | "against_traffic" | "none", "gear": "forward" | "reverse" | "unclear", "verdict": "wrong_way" | "backing_up" | "turning" | "legal" | "not_moving", "confidence": 0-100, "why": "at most 15 words"}\n\n'
          'direction: where the vehicle travels along the street, compared with legal traffic.\ngear: forward if its front leads, reverse if its rear leads.\n'
          'verdict: wrong_way = drives front-first along the street against legal traffic, even if it then parks or turns in. backing_up = moves rear-first against legal traffic, for example to park. turning = only turns into or out of a driveway, or crosses the street. legal = travels along the street with legal traffic. not_moving = parked or stopped, or the box does not follow one moving vehicle.')


def text(s): return {'type': 'text', 'text': s}


def jpeg(picture, quality): return cv2.imencode('.jpg', cv2.cvtColor(picture, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
def image(jpeg): return {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/jpeg', 'data': base64.b64encode(jpeg).decode()}}


def times(path):
    """When to take the photo (the biggest box that doesn't touch the edges) and the six frames."""
    t, b = path['t'], path['b']
    whole = (b[:, 0] > 0.01) & (b[:, 2] < 0.985) & (b[:, 3] < 0.985)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return t[np.argmax(np.where(whole, area, area / 1000))], np.linspace(t[0], t[-1], 6)


def box_at(path, t, picture):
    h, w = picture.shape[:2]
    return np.array([np.interp(t, path['t'], path['b'][:, k]) for k in range(4)]) * [w, h, w, h]


def crop(picture, box, side=448, margin=1.35):
    """A square with the vehicle in the middle."""
    half = max(box[2] - box[0], box[3] - box[1], picture.shape[1] / 32) * margin / 2
    edge = int(half) + 2
    picture = cv2.copyMakeBorder(picture, edge, edge, edge, edge, cv2.BORDER_CONSTANT, value=(24, 30, 38))
    x, y, size = int((box[0] + box[2]) / 2 - half + edge), int((box[1] + box[3]) / 2 - half + edge), int(2 * half)
    return cv2.resize(picture[y:y + size, x:x + size], (side, side), interpolation=cv2.INTER_CUBIC if size < side else cv2.INTER_AREA)


def marked(picture, box, width=896):
    """The whole picture, with a magenta box around the vehicle."""
    scale = width / picture.shape[1]
    picture = cv2.resize(picture, (width, round(picture.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    x1, y1, x2, y2 = np.round(box * scale).astype(int).tolist()
    return cv2.rectangle(picture, (max(1, x1 - 3), max(1, y1 - 3)), (min(width - 2, x2 + 3), min(picture.shape[0] - 2, y2 + 3)), (255, 0, 255), 2)


class Checker:
    def __init__(self, model, street, url=None, hidden=('', '')):
        """street: one sentence that says how legal traffic moves in the picture. url: a local server that speaks Claude's Messages API, like llama.cpp."""
        self.model, self.street, self.hidden = model, street, hidden
        self.client = anthropic.Anthropic(base_url=url, api_key='none', timeout=3600) if url else anthropic.Anthropic()

    def ask(self, content):
        """Returns its answer, and the tokens that it took."""
        message = self.client.messages.create(model=self.model, max_tokens=6000, system=SYSTEM, messages=[{'role': 'user', 'content': content}])
        for found in reversed(re.findall(r'\{[^{}]*\}', ''.join(b.text for b in message.content if b.type == 'text'))):
            try: return json.loads(found), message.usage
            except ValueError: pass
        return {}, message.usage   # no answer, or it didn't fit

    def one_photo(self, photo):
        return self.ask([text(PHOTO[0].format(hidden=self.hidden[0])), image(photo), text(PHOTO[1])])

    def six_frames(self, frames, seconds):
        content = [text(FRAMES[0].format(hidden=self.hidden[1], street=self.street))]
        for n, (t, frame) in enumerate(zip(seconds, frames), 1): content += [text(f'Picture {n}, t = {t - seconds[0]:.1f} s'), image(frame)]
        return self.ask(content + [text(FRAMES[1])])

    def __call__(self, photo, frames, seconds):
        """photo: the cropped vehicle, with the side it moves toward on the left. Returns (is it going the wrong way?, the answers)."""
        first, _ = self.one_photo(jpeg(photo, 92))
        if first.get('left_end') in ('front', 'rear') and (first.get('confidence') or 0) > SURE:
            return first['left_end'] == 'front', [first]
        second, _ = self.six_frames([jpeg(f, 90) for f in frames], seconds)
        return second.get('verdict', 'wrong_way') == 'wrong_way', [first, second]   # without an answer, the alarm stays
