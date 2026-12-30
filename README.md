# Wrong-Way Detection Eval

What does it take to catch vehicles going the wrong way on a one-way street, in real time, on a single mid-tier GPU? And how do you tell them apart from the ones that are just backing up to park?

We tested it on 236 hours of video from one fixed camera over a one-way residential street in Honduras. 93 vehicles went the wrong way.

[Write-up](https://dvsglobal.ai/blog/detect-wrong-way-vehicles/) · [Dataset](https://huggingface.co/datasets/DVSGlobal/wrong-way-detection-eval) · [Test your own model or tracker](#test-your-own)

## Key findings

- How you link the boxes matters more than the detector. With its default settings, BoT-SORT caught 62 of 85 wrong-way vehicles. With three changes, it caught **84**.
- Most of the false alarms are vehicles backing up, and a vision model can tell. With **Claude Opus 5.6** checking every alarm, they go from 5.9 a day to **0.7**, and the system still catches **83 of 85**, for around $42 a year.
- Local models came close. **Qwen4 35B-A3B**, on our own GPU, leaves 0.6 false alarms a day and catches 81.

## Quick start

```bash
git clone https://github.com/DVSGlobal/wrong-way-detection-eval
cd wrong-way-detection-eval
pip install -r requirements.txt

python evaluate.py                          # the tables below, from the published answers
python evaluate.py --tracker tracking.py    # links 11 million boxes and counts the alarms
python evaluate.py --model claude-opus-5-6  # asks a vision model about the same 163 alarms
```

The data downloads itself from Hugging Face the first time.

## On your own video

```bash
python run.py street.mp4                             # the wrong way is toward the left side of the picture
python run.py street.mp4 --wrong-way right           # ... or toward the right
python run.py street.mp4 --check claude-opus-5-6     # a vision model checks every alarm
```

To use Claude, here or in `evaluate.py`, sign in first:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

To use a local model that can see pictures, start a [llama.cpp](https://github.com/ggml-org/llama.cpp) server and add its address: `--check any-name --url http://127.0.0.1:8080`.

It works on recorded video from a fixed camera. We only tested one street, so expect to change some settings for yours, like how much the boxes grow (`BIGGER`, in `tracking.py`) and how far a vehicle has to move before the alarm goes off (`SHIFT`, in `rule.py`). `--save folder` saves the pictures that the model gets. `--street` tells it how legal traffic moves. For our street we wrote: “Legal traffic always comes from the far end of the street (upper left of the picture) and drives toward the camera (lower right).”

## Results

**Trackers.** All of them get the same boxes, from RF-DETR medium. Wrong-way vehicles caught, of 85:

| Tracker | Default settings | Tuned | False alarms a day, tuned |
|---|---:|---:|---:|
| **BoT-SORT**, with its AI off | 62 | **84** | 5.9 |
| FastTracker | 61 | 84 | 6.1 |
| C-BIoU | 65 | 84 | 7.0 |
| OC-SORT | 63 | 83 | 6.0 |
| Deep OC-SORT, with its AI off | 63 | 82 | 5.8 |
| ByteTrack | 61 | 82 | 5.9 |
| Ultralytics Tracker | 75 | 79 | 5.9 |
| TrackTrack, with its AI off | 5 | 78 | 6.2 |

**Vision models.** Mistakes in the same 163 alarms. The number in parentheses is what 1,000 alarms cost:

| Model | One photo | Six frames | Photo, then six frames if unsure |
|---|---:|---:|---:|
| Claude Fable 5.2 | 18 ($12.50) | 6 ($49.91) | 8 ($33.93) |
| Claude Opus 5.6 | 14 ($4.55) | 6 ($22.85) | 10 ($7.49) |
| Claude Sonnet 5.6 | 14 ($2.86) | 6 ($13.63) | 11 ($5.37) |
| Claude Haiku 5.5 | 20 ($0.22) | 16 ($0.99) | 15 ($0.79) |
| Muse Glimmer 1.5 30B | 18 | 9 | 11 |
| Qwen4 35B-A3B | 17 | 13 | 15 |
| Qwen3.8 Flash-Next | 14 | 16 | 19 |
| Gemma 4 31B | 18 | 35 | 17 |
| Gemma 4 26B-A4B | 18 | 37 | 21 |
| Gemma 4 12B | 24 | 44 | 25 |
| Gemma 4 E4B | 52 | 77 | 51 |
| LFM3 Omni 2B | 80 | 78 | 80 |

With 163 alarms, a difference of a few mistakes can be luck.

## How it works

1. `detect.py` finds the vehicles with [RF-DETR medium](https://huggingface.co/Roboflow/rf-detr-medium), five frames a second.
2. `tracking.py` links the boxes into paths with [BoT-SORT](https://github.com/NirAharon/BoT-SORT). At five frames a second a fast motorcycle barely overlaps itself, so we make every box three times as wide and tall before comparing, accept almost any overlap and ignore how sure the detector was. BoT-SORT can also compare how the vehicles look with AI, but that didn’t catch a single extra one.
3. `rule.py` sets off the alarm when a vehicle moves against traffic by at least 15% of the picture’s width.
4. `check.py` shows the vehicle to a vision model and asks which end is on the left side of the picture, its front or its rear. If the model isn’t sure (80% or less), it sees six frames.

## Test your own

**A vision model.** This asks it about the same 163 alarms, with the same words, and adds it to the table:

```bash
python evaluate.py --model any-name --url http://127.0.0.1:8080
```

It saves every answer, so you can stop it and run it again later. With Claude Opus 5.6 it costs about $4.50.

**A tracker.**

1. Write a file with a `follow(frames)` function. `first_tracker.py`, the one we wrote before moving to BoT-SORT, is a short example.
2. Choose its settings on the first day: `python evaluate.py --tracker yours.py --tuning`
3. Score it on the other days: `python evaluate.py --tracker yours.py`

If yours does better, please open an issue and tell us.

## Files

| File | Contents |
|---|---|
| `evaluate.py` | Recomputes the results, and scores any vision model or tracker |
| `run.py` | The whole system on a video file |
| `detect.py`, `tracking.py`, `rule.py`, `check.py` | Its four steps |
| `first_tracker.py` | The tracker we wrote first |

## Good to know

- The labels come from watching the full-resolution video, before any model was asked. If you think that one is wrong, please tell us.
- We asked the Claude models through Claude Code, with its default effort. `check.py` uses the API, so its answers can vary a little.
- The local models ran on llama.cpp with compressed weights. The dataset’s page lists the exact files.

## Privacy

There is no video here or in the dataset. In the pictures, everything outside the street is covered, and people and plates are blurred. The clips don’t say the date or the hour, because that would show the routines of the people who live there.

## License

- **Code:** Apache-2.0
- **Data:** CC BY 4.0
- `tracking.py` uses [Ultralytics](https://github.com/ultralytics/ultralytics), which is AGPL-3.0. Check its terms before you put this in a product.

Built by [DVSGlobal Lab](https://dvsglobal.ai), applied AI from Central America.
