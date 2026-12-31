# How we measured

**The video.** 236 hours from one fixed camera over a one-way residential street, at five frames a second. The first day was only for choosing settings (`tuning`). The other days are for testing (`test`): 85 wrong-way vehicles in 8.8 days of video. The dataset has every moment with movement on the street, with people and plates covered.

**The labels.** They come from watching the full-resolution video, before any model was asked. If you think that one is wrong, please open an issue.

**Trackers.** They all get the same boxes, from RF-DETR medium, and the same [alarm](../wrongway/alarm.py). We chose the settings of each one on the first day. A wrong-way vehicle counts as caught if it sets off the alarm. Any other alarm is a false one. `settings_tried`, in [trackers.csv](../results/trackers.csv), says how many combinations we tried. BoT-SORT, Deep OC-SORT and TrackTrack can also compare how the vehicles look, with AI. That didn’t catch a single extra one, so the main table has it off.

**Vision models.** They all saw the same 163 alarms: every one that any of five detectors raised on the test days, with [the tracker we wrote first](../wrongway/trackers/first_tracker.py). 85 were wrong-way vehicles and 78 weren’t. A model is wrong when it dismisses a wrong-way vehicle or lets a false alarm through. We tried three ways to ask:

| | What it sees | It’s a wrong-way vehicle if |
|---|---|---|
| One photo | The vehicle up close | its front is on the left side of the picture |
| Six frames | The whole street, with a box around the vehicle | the verdict is `wrong_way` |
| Photo, then six frames | The photo, and the frames only if it isn’t sure (80% or less) | the last answer says so |

**The final system.** The model checks the alarms of RF-DETR medium and BoT-SORT. A few of them came up after we had asked the models. If a model didn’t see an alarm, it counts as let through.

**Cost.** The tokens that each model used, at the prices of December 2026.

**How we asked.** The Claude models, through Claude Code with its default effort. `wrongway` uses the API, so its answers can vary a little. The local models ran on llama.cpp with compressed weights: [the dataset’s page](https://huggingface.co/datasets/DVSGlobal/wrong-way-detection-eval) lists the exact files.

**Limits.** It’s one street and one camera. And with 163 alarms, a difference of a few mistakes can be luck.
