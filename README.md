# Wrong-Way Detection Eval

What does it take to catch vehicles going the wrong way on a one-way street, in real time, on a single mid-tier GPU? And how do you tell them apart from the ones that are just backing up to park?

[Article](https://dvsglobal.ai/blog/detect-wrong-way-vehicles/) · [Dataset](https://huggingface.co/datasets/DVSGlobal/wrong-way-detection-eval) · [How we measured](docs/evaluation.md) · [Test your own model or tracker](docs/test-your-own.md)

| Going the wrong way | Just backing up to park |
|:---:|:---:|
| ![A blue SUV drives up the street, against the arrow](assets/wrong-way.gif) | ![A pickup moves against the arrow in reverse](assets/backing-up.gif) |
| The front goes first | The rear goes first |

We tested it on 236 hours of video from one fixed camera over a one-way residential street in Honduras. The first day was for choosing settings. On the others, 85 vehicles went the wrong way.

## Results

| System | Wrong-way vehicles caught | False alarms a day |
|---|---:|---:|
| RF-DETR medium + BoT-SORT | **84** of 85 | 5.9 |
| RF-DETR medium + BoT-SORT + Claude Opus 5.6 | 83 of 85 | 0.7 |
| RF-DETR medium + BoT-SORT + Qwen4 35B-A3B, on our own GPU | 81 of 85 | 0.6 |
| RF-DETR medium + BoT-SORT + Muse Glimmer 1.5 30B, on our own GPU | 80 of 85 | **0.5** |

### Trackers

How you link the boxes matters more than the detector. All of these got the same boxes, from RF-DETR medium. Wrong-way vehicles caught, of 85:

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

### Vision models

Most of the false alarms are vehicles backing up, and a vision model can tell. Mistakes in the same 163 alarms, and what 1,000 alarms cost:

| Model | One photo | Six frames | Photo, then six frames if unsure |
|---|---:|---:|---:|
| Claude Fable 5.2 | 18 ($12.50) | 6 ($49.91) | 8 ($33.93) |
| Claude Opus 5.6 | 14 ($4.55) | 6 ($22.85) | 10 ($7.49) |
| Claude Sonnet 5.6 | 14 ($2.86) | 6 ($13.63) | 11 ($5.37) |
| Muse Glimmer 1.5 30B | 18 | 9 | 11 |
| Qwen4 35B-A3B | 17 | 13 | 15 |
| Qwen3.8 Flash-Next | 14 | 16 | 19 |
| Claude Haiku 5.5 | 20 ($0.22) | 16 ($0.99) | 15 ($0.79) |
| Gemma 4 31B | 18 | 35 | 17 |
| Gemma 4 26B-A4B | 18 | 37 | 21 |
| Gemma 4 12B | 24 | 44 | 25 |
| Gemma 4 E4B | 52 | 77 | 51 |
| LFM3 Omni 2B | 80 | 78 | 80 |

With 163 alarms, a difference of a few mistakes can be luck. The [results](results) folder has these tables as CSV files, with the settings of each tracker.

## Quick start

```bash
git clone https://github.com/DVSGlobal/wrong-way-detection-eval
cd wrong-way-detection-eval
pip install -e .
wrongway evaluate    # recomputes the results from the published answers
```

The data downloads itself from Hugging Face the first time. The rest needs a few more packages:

```bash
pip install -e ".[trackers]" && wrongway evaluate --tracker bot_sort         # scores a tracker
pip install -e ".[models]"   && wrongway evaluate --model claude-opus-5-6    # scores a vision model
pip install -e ".[video]"    && wrongway run street.mp4                      # the whole system on a video
```

There is more about [testing your own model or tracker](docs/test-your-own.md) and about [using it on your own video](docs/your-own-video.md).

## How it works

1. **[Detector](wrongway/detector.py).** [RF-DETR medium](https://huggingface.co/Roboflow/rf-detr-medium) finds the vehicles, five frames a second.
2. **[Tracker](wrongway/trackers/bot_sort.py).** [BoT-SORT](https://github.com/NirAharon/BoT-SORT) links the boxes into paths. At five frames a second a fast motorcycle barely overlaps itself, so we make every box three times as wide and tall before comparing, accept almost any overlap and ignore how sure the detector was.
3. **[Alarm](wrongway/alarm.py).** It goes off when a vehicle moves against traffic by at least 15% of the picture’s width.
4. **[Check](wrongway/checker.py).** A vision model sees the vehicle and says which end is on the left side of the picture, its front or its rear. If it isn’t sure (80% or less), it sees six frames. These are [the exact prompts](wrongway/prompts).

## Repository

```
wrongway/          the system: detector, tracker, alarm and check
├── trackers/      BoT-SORT, and the tracker we wrote first
├── prompts/       the exact words that the vision models got
└── evaluation/    scores models and trackers on the dataset
docs/              how we measured, and how to test your own
results/           every table, as CSV files
tests/
```

## Privacy

In the pictures and the videos, everything outside the street is covered, and so are people and plates. If you see one that we missed, please open an issue. The data doesn’t say the date or the hour of each clip, because that would show the routines of the people who live there.

## License

The code is Apache-2.0 and the data is CC BY 4.0. The tracker uses [Ultralytics](https://github.com/ultralytics/ultralytics), which is AGPL-3.0: check its terms before you put this in a product.

Built by [DVSGlobal Lab](https://dvsglobal.ai), applied AI from Central America.
