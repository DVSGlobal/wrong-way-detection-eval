"""Recomputes the numbers in the post, or scores your own tracker or vision model on the same video.

python evaluate.py                          how each vision model did, and the final system, from their published answers
python evaluate.py --tracker tracking.py    links the detector's boxes with a tracker and counts its alarms (a minute or two)
python evaluate.py --model claude-opus-5-6  asks a vision model about the same 163 alarms

A tracker is a Python file with a function follow(frames), like tracking.py and first_tracker.py.
Choose its settings with --tuning, which only uses the first day. The other days are for testing."""
import argparse
import collections
import importlib.util
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from rule import SHIFT, center, shifts

DATASET = 'DVSGlobal/wrong-way-detection-eval'
SURE = 80   # with this confidence or less, the model has to look at six frames
PRICES = {'claude-fable-5-2': (8, 40), 'claude-opus-5-6': (4, 20), 'claude-sonnet-5-6': (2, 10), 'claude-haiku-5-5': (0.10, 0.50)}   # dollars per million tokens, input and output, December 2026
STREET = 'Legal traffic always comes from the far end of the street (upper left of the picture) and drives toward the camera (lower right).'


def download(need=None):
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(DATASET, repo_type='dataset', ignore_patterns=[f for f in ('boxes/*', 'pictures.parquet') if f != need]))


def read(data, table):
    return pq.read_table(data / f'{table}.parquet').to_pylist()


def days_of_video(data):
    """How much video there is on the test days. The camera didn't record all the time."""
    return next(r['days'] for r in read(data, 'threshold_sweep') if r['system'] == 'final_system')


# --- the vision models

def unsure(photo):
    return photo['left_end'] not in ('front', 'rear') or (photo['confidence'] or 0) <= SURE


class Model:
    def __init__(self, name, answers, events):
        self.name = name
        self.said = {(a['event'], a['question']): a for a in answers if a['variant'] == 'as_filmed'}
        first = [a for a in answers if a['event'] not in events or events[a['event']]['in_model_test']]   # without the alarms that came up later
        self.tokens = {q: np.mean([(a['input_tokens'], a['output_tokens']) for a in first if a['question'] == q], 0) for q in ('one_photo', 'six_frames')}

    def confirms(self, event, how):
        """Does it say that the vehicle was going the wrong way? With one photo, with six frames, or with the photo first and six frames only if it isn't sure ('both')."""
        if how == 'both':
            photo = self.said.get((event, 'one_photo'))
            how = 'six_frames' if photo and unsure(photo) else 'one_photo'
        answer = self.said.get((event, how))
        if answer is None: return True   # an alarm the model didn't see still goes off
        return answer['verdict'] == 'wrong_way' if how == 'six_frames' else answer['left_end'] == 'front'

    def cost(self, how, events):
        """Dollars for every 1,000 alarms."""
        price = {q: float(np.dot(t, PRICES[self.name])) / 1000 for q, t in self.tokens.items()}
        if how != 'both': return price[how]
        return price['one_photo'] + price['six_frames'] * np.mean([unsure(self.said[e, 'one_photo']) for e in events])


def table(everyone, events, asked):
    print(f'\nMistakes in the same {len(asked)} alarms, and dollars for every 1,000 with Claude\n')
    print(f"{'':24}{'one photo':>18}{'six frames':>18}{'photo, then six':>18}")
    rows = [(m, {how: sum(m.confirms(e, how) != (events[e]['label'] == 'wrong_way') for e in asked) for how in ('one_photo', 'six_frames', 'both')}) for m in everyone]
    for m, wrong in sorted(rows, key=lambda row: (min(row[1].values()), row[1]['both'])):
        print(f'{m.name:24}' + ''.join(f"{n:>9}{f'{m.cost(how, asked):.2f}' if m.name in PRICES else '':>9}" for how, n in wrong.items()))


def published(data):
    answers = collections.defaultdict(list)
    for a in read(data, 'answers'): answers[a['model']].append(a)
    events = {e['id']: e for e in read(data, 'events')}
    asked = [i for i, e in events.items() if e['split'] == 'test' and e['in_model_test']]
    return events, asked, {name: Model(name, a, events) for name, a in answers.items()}


def models(data):
    events, asked, everyone = published(data)
    table(everyone.values(), events, asked)

    alarms = [a for a in read(data, 'alarms') if a['study'] == 'final_system']
    total, days = sum(a['label'] == 'wrong_way' for a in alarms), days_of_video(data)
    print(f'\nThe final system on {days:.1f} days of video\n')
    for name in [None, 'claude-opus-5-6', 'qwen4-35b-a3b']:
        kept = [a['label'] for a in alarms if a['alarm'] and (name is None or everyone[name].confirms(a['event'], 'both'))]
        caught = kept.count('wrong_way')
        print(f"{name or 'without a model':24}{caught} of {total} caught, {(len(kept) - caught) / days:.2f} false alarms a day")


def new_model(data, name, url, workers):
    """Asks a vision model about the same pictures, with the same words. It saves each answer, so you can stop it and run it again."""
    from check import HIDDEN, Checker
    events, asked, everyone = published(data)
    pictures = {p['event']: p for p in read(data, 'pictures')}
    checker = Checker(name, STREET, url, HIDDEN)
    file = Path(f"answers-{name.replace('/', '-').replace(':', '-')}.jsonl")
    answers = [json.loads(line) for line in file.open()] if file.exists() else []
    done = {(a['event'], a['question']) for a in answers}
    todo = [(e, q) for e in asked for q in ('one_photo', 'six_frames') if (e, q) not in done]

    def ask(job):
        event, question = job
        p = pictures[event]
        for _ in range(3):   # when the answer doesn't fit, we ask again
            said, used = checker.one_photo(p['photo']['bytes']) if question == 'one_photo' else checker.six_frames([f['bytes'] for f in p['frames']], p['seconds'])
            if said: break
        return {'model': name, 'event': event, 'question': question, 'variant': 'as_filmed', 'left_end': None, 'verdict': None, 'confidence': None, **said, 'input_tokens': used.input_tokens, 'output_tokens': used.output_tokens}

    pool = ThreadPoolExecutor(workers)
    try:
        with file.open('a') as f:
            for n, job in enumerate(as_completed([pool.submit(ask, job) for job in todo]), 1):
                answer = job.result()
                answers.append(answer); f.write(json.dumps(answer) + '\n'); f.flush()
                print(f'\r{n} of {len(todo)} questions', end='', flush=True)
    finally: pool.shutdown(cancel_futures=True)   # if you stop it, it only waits for the questions already on their way
    everyone.pop(name, None)
    table([*everyone.values(), Model(name, answers, events)], events, asked)


# --- a tracker

def boxes(table):
    return np.stack([table[c].to_numpy() for c in ('x1', 'y1', 'x2', 'y2')], 1)


def track(job):
    """Runs a tracker over some of the clips in a file. Returns the stretch of each path that went furthest against traffic, and its clip."""
    code, file, part, parts = job
    spec = importlib.util.spec_from_file_location('tracker', code); tracker = importlib.util.module_from_spec(spec); spec.loader.exec_module(tracker)
    table = pq.read_table(file, columns=['clip', 'time', 'x1', 'y1', 'x2', 'y2', 'confidence'])
    table = table.filter(table['clip'].to_numpy() % parts == part)
    clip, t, b, conf = table['clip'].to_numpy(), table['time'].to_numpy(), boxes(table), table['confidence'].to_numpy()
    cut = [0, *(np.flatnonzero((np.diff(clip) != 0) | (np.diff(t) != 0)) + 1), len(t)]   # where each picture starts
    alarms = []
    for number, pictures in itertools.groupby(zip(cut, cut[1:]), key=lambda p: clip[p[0]]):
        for path in tracker.follow((t[i], b[i:j], conf[i:j]) for i, j in pictures):
            shift, begin = shifts(path)
            i = int(np.argmax(shift))
            if shift[i] >= SHIFT: alarms.append((int(number), {k: v[begin[i]:i + 1] for k, v in path.items()}))
    return alarms


def event_of(alarm, paths):
    """The labelled event an alarm belongs to: the closest one of its clip in time and place, if it's near enough.

    We first matched them by how much the boxes overlap. This is simpler and gives the counts in the trackers table, except for FastTracker once tuned: one false alarm less."""
    t, x, y = alarm['t'], center(alarm), (alarm['b'][:, 1] + alarm['b'][:, 3]) / 2
    best = 0.12, None
    for event, u, v, w in paths:
        if u[0] > t[-1] + 3 or u[-1] < t[0] - 3: continue
        start, end = max(t[0], u[0]), min(t[-1], u[-1])
        if end - start >= 0.3:   # both at the same time: the usual distance between them
            q = np.linspace(start, end, 9)
            far = np.median(np.hypot(np.interp(q, t, x) - np.interp(q, u, v), np.interp(q, t, y) - np.interp(q, u, w)))
        else:                    # one after the other: the distance between the end of one and the start of the other
            far = 0.02 + min(np.hypot(x[0] - v[-1], y[0] - w[-1]), np.hypot(x[-1] - v[0], y[-1] - w[0]))
        if far < best[0]: best = far, event
    return best[1]


def tracker(data, code, workers, tuning):
    split = 'tuning' if tuning else 'test'
    events = {e['id']: e for e in read(data, 'events') if e['split'] == split}
    steps, paths = collections.defaultdict(list), collections.defaultdict(list)
    for r in read(data, 'event_paths'):
        if r['event'] in events: steps[r['clip'], r['event'], r['path']].append((r['time'], (r['x1'] + r['x2']) / 2, (r['y1'] + r['y2']) / 2))
    for (clip, event, _), s in steps.items(): paths[clip].append((event, *np.array(s).T))
    files = sorted((data / 'boxes').glob(f'{split}*.parquet'))
    parts = -(-2 * workers // len(files))
    jobs = [(code, file, part, parts) for file in files for part in range(parts)]
    found, loose = set(), 0
    with ProcessPoolExecutor(workers) as pool:
        for n, alarms in enumerate(pool.map(track, jobs), 1):
            print(f'\r{n} of {len(jobs)} parts', end='', flush=True)
            for clip, alarm in alarms:
                event = event_of(alarm, paths[clip])
                if event: found.add(event)
                else: loose += 1
    wrong_way = {i for i, e in events.items() if e['label'] == 'wrong_way'}
    false = len(found - wrong_way) + loose
    days = 1 if tuning else days_of_video(data)
    print(f'\r{code}: {len(found & wrong_way)} of {len(wrong_way)} caught, {false} false alarms ({false / days:.2f} a day)\nmissed: ' + (', '.join(sorted(wrong_way - found)) or 'none'))


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--tracker', metavar='FILE')
    a.add_argument('--tuning', action='store_true', help='only the first day, to choose the settings of a tracker')
    a.add_argument('--model', metavar='NAME', help='a Claude model, or any name together with --url')
    a.add_argument('--url', help='address of a local server that speaks the Messages API, like llama.cpp')
    a.add_argument('--data', type=Path, help='folder with the dataset, if you already have it (default: download it from Hugging Face)')
    a.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) // 2), help='processes for a tracker, or questions at the same time for a model')
    a = a.parse_args()
    data = a.data or download('boxes/*' if a.tracker else 'pictures.parquet' if a.model else None)
    if a.tracker: tracker(data, a.tracker, a.workers, a.tuning)
    elif a.model: new_model(data, a.model, a.url, a.workers)
    else: models(data)
