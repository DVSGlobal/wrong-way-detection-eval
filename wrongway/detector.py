"""Step 1: finds the vehicles in each picture with RF-DETR medium."""

import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection

MODEL = "Roboflow/rf-detr-medium"
VEHICLES = {"bicycle", "car", "motorcycle", "bus", "truck"}
CONFIDENCE = 0.1  # low on purpose: the tracker decides what to do with the doubtful ones


def batches(items, size):
    group = []
    for item in items:
        group.append(item)
        if len(group) == size:
            yield group
            group = []
    if group:
        yield group


@torch.inference_mode()
def detect(pictures, batch=8):
    """(time, boxes, confidences) for each (time, picture).

    Boxes are x1, y1, x2, y2 as a share of the picture.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = AutoImageProcessor.from_pretrained(MODEL)
    model = AutoModelForObjectDetection.from_pretrained(MODEL, dtype=dtype).to(device).eval()
    names = model.config.id2label
    is_vehicle = torch.tensor(
        [names.get(i, "").lower() in VEHICLES for i in range(max(names) + 1)], device=device
    )
    for group in batches(pictures, batch):
        inputs = processor([picture for _, picture in group], return_tensors="pt", device=device)
        output = model(pixel_values=inputs["pixel_values"].to(device, dtype))
        found = processor.post_process_object_detection(
            output, threshold=CONFIDENCE, target_sizes=[(1, 1)] * len(group)
        )
        for (t, _), result in zip(group, found):
            keep = is_vehicle[result["labels"]]
            boxes, scores = result["boxes"][keep], result["scores"][keep]
            yield t, boxes.float().cpu().numpy(), scores.float().cpu().numpy()
