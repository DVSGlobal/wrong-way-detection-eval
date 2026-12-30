"""Finds vehicles going the wrong way in a video from a fixed camera.

python run.py street.mp4                             the wrong way is toward the left side of the picture
python run.py street.mp4 --wrong-way right           ... or toward the right
python run.py street.mp4 --check claude-opus-5-6     a vision model checks every alarm
python run.py street.mp4 --check qwen --url http://127.0.0.1:8080     the same, with a local model"""
import argparse
import os
import cv2
import numpy as np
from detect import detect, pictures, pictures_at
from rule import SHIFT, shifts
from tracking import follow


def mirrored(b):
    return np.stack([1 - b[:, 2], b[:, 1], 1 - b[:, 0], b[:, 3]], 1)


def alarms(video, wrong_way):
    """For each vehicle that set off the alarm: how far it went against traffic, and that stretch of its path."""
    for path in follow(detect(pictures(video))):
        shift, start = shifts(path if wrong_way == 'left' else {'t': path['t'], 'b': mirrored(path['b'])})
        i = int(np.argmax(shift))
        if shift[i] >= SHIFT: yield shift[i], {k: v[start[i]:i + 1] for k, v in path.items()}


def main(a):
    found = sorted(alarms(a.video, a.wrong_way), key=lambda x: x[1]['t'][0])
    print(f'{len(found)} alarm' + 's' * (len(found) != 1))
    if a.check or a.save:
        import check
        moments = [check.times(path) for _, path in found]
        picture = pictures_at(a.video, [float(t) for one, six in moments for t in (one, *six)])
    if a.check:
        other = 'left' if a.wrong_way == 'right' else 'right'
        checker = check.Checker(a.check, a.street or f'Legal traffic always drives toward the {other} side of the picture.', a.url)
    for n, (shift, path) in enumerate(found, 1):
        t = path['t']
        line = f'{n}. {int(t[0] // 60)}:{t[0] % 60:04.1f}  moved {shift:.0%} of the picture in {t[-1] - t[0]:.1f} s'
        if a.check or a.save:
            one, six = moments[n - 1]
            photo = check.crop(picture[one], check.box_at(path, one, picture[one]))
            if a.wrong_way == 'right': photo = photo[:, ::-1].copy()   # the question is always about the left side
            frames = [check.marked(picture[s], check.box_at(path, s, picture[s])) for s in six]
        if a.save:
            os.makedirs(a.save, exist_ok=True)
            for name, p in [('photo', photo), *((f'frame{k}', f) for k, f in enumerate(frames, 1))]: cv2.imwrite(f'{a.save}/{n:03}-{name}.jpg', p[:, :, ::-1])
        if a.check:
            wrong, answers = checker(photo, frames, six)
            line += f"  ->  {'WRONG WAY' if wrong else 'false alarm'}  {answers[-1]}"
        print(line)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('video')
    a.add_argument('--wrong-way', choices=['left', 'right'], default='left')
    a.add_argument('--check', metavar='MODEL')
    a.add_argument('--url', help='address of a local server that speaks the Messages API, like llama.cpp')
    a.add_argument('--street', help='one sentence that tells the model how legal traffic moves in the picture')
    a.add_argument('--save', metavar='FOLDER', help='saves what the model sees for each alarm')
    main(a.parse_args())
