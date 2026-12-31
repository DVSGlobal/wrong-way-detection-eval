# Your own video

It works on recorded video from a fixed camera.

```bash
pip install -e ".[video]"
wrongway run street.mp4                             # the wrong way is toward the left side of the picture
wrongway run street.mp4 --wrong-way right           # ... or toward the right
wrongway run street.mp4 --check claude-opus-5-6     # a vision model checks every alarm
wrongway run street.mp4 --check any-name --url http://127.0.0.1:8080    # a local one
```

- `--street` tells the model how legal traffic moves. For our street we wrote: “Legal traffic always comes from the far end of the street (upper left of the picture) and drives toward the camera (lower right).”
- `--save folder` saves the pictures that the model gets.

We only tested one street, so expect to change some settings for yours:

| Setting | Where | What it does |
|---|---|---|
| `SHIFT` | [alarm.py](../wrongway/alarm.py) | How far a vehicle has to move before the alarm goes off |
| `BIGGER` | [bot_sort.py](../wrongway/trackers/bot_sort.py) | How much the boxes grow before comparing them |
| `SURE` | [checker.py](../wrongway/checker.py) | How sure the model has to be with one photo |
