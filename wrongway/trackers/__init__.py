"""Step 2: links the boxes into paths, one for each vehicle.

A tracker is a module with a function follow(frames).

frames: (time in seconds, boxes, confidences) for each picture, in order, five a second. Boxes are
    x1, y1, x2, y2 as a share of the picture: only vehicles, with a confidence of at least 0.1.
returns: a list of {"t": times, "b": boxes}.
"""

import importlib
import importlib.util


def load(name):
    """One of the trackers in this folder, by name, or any Python file that has a follow(frames)."""
    if not name.endswith(".py"):
        return importlib.import_module(f"wrongway.trackers.{name}")
    spec = importlib.util.spec_from_file_location("tracker", name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
