"""Finds the vehicles in a video with RF-DETR medium, five frames a second."""
import av
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection

MODEL = 'Roboflow/rf-detr-medium'
VEHICLES = {'bicycle', 'car', 'motorcycle', 'bus', 'truck'}
FPS = 5
CONFIDENCE = 0.1   # low on purpose: the tracker decides what to do with the doubtful ones


def decode(video):
    with av.open(video) as file:
        stream = file.streams.video[0]
        stream.thread_type = 'AUTO'
        yield from (frame for frame in file.decode(stream) if frame.time is not None)


def pictures(video, fps=FPS):
    """(time in seconds, picture) for each frame we look at."""
    turn = -1
    for frame in decode(video):
        now = int(frame.time * fps + 0.01)
        if now > turn:
            turn = now
            yield frame.time, frame.to_ndarray(format='rgb24')


def pictures_at(video, times):
    """The picture at each of these times."""
    left, found, picture = sorted(set(times)), {}, None
    for frame in decode(video):
        if not left: break
        if frame.time < left[0] - 0.001: continue
        picture = frame.to_ndarray(format='rgb24')
        while left and frame.time >= left[0] - 0.001: found[left.pop(0)] = picture
    return found | {t: picture for t in left}


def batches(items, size):
    group = []
    for item in items:
        group.append(item)
        if len(group) == size: yield group; group = []
    if group: yield group


@torch.inference_mode()
def detect(frames, batch=8):
    """(time, boxes, confidences) for each picture. Boxes are x1, y1, x2, y2 as a share of the picture."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    kind = torch.float16 if device == 'cuda' else torch.float32
    prepare = AutoImageProcessor.from_pretrained(MODEL)
    model = AutoModelForObjectDetection.from_pretrained(MODEL, dtype=kind).to(device).eval()
    vehicle = torch.tensor([model.config.id2label.get(i, '').lower() in VEHICLES for i in range(max(model.config.id2label) + 1)], device=device)
    for group in batches(frames, batch):
        x = prepare([picture for _, picture in group], return_tensors='pt', device=device)['pixel_values'].to(device, kind)
        found = prepare.post_process_object_detection(model(pixel_values=x), threshold=CONFIDENCE, target_sizes=[(1, 1)] * len(group))
        for (t, _), f in zip(group, found):
            k = vehicle[f['labels']]
            yield t, f['boxes'][k].float().cpu().numpy(), f['scores'][k].float().cpu().numpy()
