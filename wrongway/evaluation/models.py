"""How often each vision model is wrong about the same alarms, and what that does to the system."""

import collections
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from wrongway.checker import ANONYMIZED, Checker, is_sure
from wrongway.evaluation.dataset import days_of_video, read

QUESTIONS = ("one_photo", "six_frames")
WAYS = (*QUESTIONS, "photo_then_six")  # the photo first, and six frames only if it isn't sure
FINAL_SYSTEM = ("claude-opus-5-6", "qwen4-35b-a3b", "muse-glimmer-1.5-30b")  # on the whole system
PRICES = {  # dollars per million tokens, input and output, December 2026
    "claude-fable-5-2": (8, 40),
    "claude-opus-5-6": (4, 20),
    "claude-sonnet-5-6": (2, 10),
    "claude-haiku-5-5": (0.10, 0.50),
}
STREET = (
    "Legal traffic always comes from the far end of the street (upper left of the picture) "
    "and drives toward the camera (lower right)."
)


class Model:
    """A vision model, by what it answered."""

    def __init__(self, name, answers, events):
        self.name = name
        self.answers = {
            (a["event"], a["question"]): a for a in answers if a["variant"] == "as_filmed"
        }
        # The cost leaves out the alarms that came up later, because not every model saw them
        first = [a for a in answers if a["event"] not in events or in_test(events[a["event"]])]
        self.tokens = {
            question: np.mean(
                [
                    (a["input_tokens"], a["output_tokens"])
                    for a in first
                    if a["question"] == question
                ],
                axis=0,
            )
            for question in QUESTIONS
        }

    def needs_frames(self, event):
        photo = self.answers.get((event, "one_photo"))
        return photo is not None and not is_sure(photo)

    def confirms(self, event, way):
        """Does it say that the vehicle was going the wrong way?"""
        if way == "photo_then_six":
            way = "six_frames" if self.needs_frames(event) else "one_photo"
        answer = self.answers.get((event, way))
        if answer is None:
            return True  # an alarm the model didn't see still goes off
        if way == "six_frames":
            return answer["verdict"] == "wrong_way"
        return answer["left_end"] == "front"

    def mistakes(self, events, way):
        return sum(self.confirms(i, way) != is_wrong_way(event) for i, event in events.items())

    def cost(self, events, way):
        """Dollars for every 1,000 alarms, or None for a local model."""
        if self.name not in PRICES:
            return None
        price = {q: float(np.dot(self.tokens[q], PRICES[self.name])) / 1000 for q in QUESTIONS}
        if way != "photo_then_six":
            return price[way]
        return price["one_photo"] + price["six_frames"] * np.mean(
            [self.needs_frames(i) for i in events]
        )


def in_test(event):
    return event["in_model_test"]


def is_wrong_way(event):
    return event["label"] == "wrong_way"


def published(data):
    """Every labelled event, the alarms that every model answered, and the models."""
    events = {event["id"]: event for event in read(data, "events")}
    alarms = {i: e for i, e in events.items() if e["split"] == "test" and in_test(e)}
    answers = collections.defaultdict(list)
    for answer in read(data, "answers"):
        answers[answer["model"]].append(answer)
    return events, alarms, {name: Model(name, a, events) for name, a in answers.items()}


def best_first(row):
    return min(row[f"mistakes_{way}"] for way in WAYS), row["mistakes_photo_then_six"]


def score(models, alarms):
    """One row for each model, the best one first."""
    rows = []
    for model in models:
        row = {"model": model.name}
        row |= {f"mistakes_{way}": model.mistakes(alarms, way) for way in WAYS}
        row |= {f"dollars_{way}": model.cost(alarms, way) for way in WAYS}
        rows.append(row)
    return sorted(rows, key=best_first)


def final_system(data, models):
    """Vehicles caught and false alarms of the whole system, with and without a vision model."""
    alarms = [row for row in read(data, "alarms") if row["study"] == "final_system"]
    days = days_of_video(data)
    for name in (None, *FINAL_SYSTEM):
        kept = [
            row
            for row in alarms
            if row["alarm"]
            and (name is None or models[name].confirms(row["event"], "photo_then_six"))
        ]
        caught = sum(is_wrong_way(row) for row in kept)
        yield {
            "check": name or "none",
            "caught": caught,
            "wrong_way_total": sum(is_wrong_way(row) for row in alarms),
            "false_alarms": len(kept) - caught,
            "false_alarms_per_day": (len(kept) - caught) / days,
        }


def show(rows, alarms):
    print(f"\nMistakes in the same {len(alarms)} alarms, and dollars for every 1,000 with Claude\n")
    print(f"{'':24}{'one photo':>18}{'six frames':>18}{'photo, then six':>18}")
    for row in rows:
        line = f"{row['model']:24}"
        for way in WAYS:
            dollars = row[f"dollars_{way}"]
            line += f"{row[f'mistakes_{way}']:>9}{'' if dollars is None else f'{dollars:.2f}':>9}"
        print(line)


def report(data):
    """Recomputes the results from the published answers."""
    _, alarms, models = published(data)
    show(score(models.values(), alarms), alarms)
    print(f"\nThe final system on {days_of_video(data):.1f} days of video\n")
    for row in final_system(data, models):
        name = "without a model" if row["check"] == "none" else row["check"]
        print(
            f"{name:24}{row['caught']} of {row['wrong_way_total']} caught, "
            f"{row['false_alarms_per_day']:.2f} false alarms a day"
        )


def evaluate(data, name, url, workers):
    """Asks a vision model about the same pictures, with the same words, and adds it to the table.

    It saves each answer, so you can stop it and run it again.
    """
    events, alarms, models = published(data)
    pictures = {row["event"]: row for row in read(data, "pictures")}
    checker = Checker(name, STREET, url, ANONYMIZED)
    file = Path(f"answers-{name.replace('/', '-').replace(':', '-')}.jsonl")
    answers = [json.loads(line) for line in file.open()] if file.exists() else []
    done = {(a["event"], a["question"]) for a in answers}
    pending = [(i, q) for i in alarms for q in QUESTIONS if (i, q) not in done]

    def ask(event, question):
        row = pictures[event]
        for _ in range(3):  # when the answer doesn't fit, we ask again
            if question == "one_photo":
                said, usage = checker.one_photo(row["photo"]["bytes"])
            else:
                frames = [frame["bytes"] for frame in row["frames"]]
                said, usage = checker.six_frames(frames, row["seconds"])
            if said:
                break
        return {
            "model": name,
            "event": event,
            "question": question,
            "variant": "as_filmed",
            "left_end": None,
            "verdict": None,
            "confidence": None,
            **said,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
        }

    pool = ThreadPoolExecutor(workers)
    try:
        jobs = [pool.submit(ask, *job) for job in pending]
        with file.open("a") as saved:
            for n, job in enumerate(as_completed(jobs), 1):
                answers.append(job.result())
                saved.write(json.dumps(answers[-1]) + "\n")
                saved.flush()
                print(f"\r{n} of {len(pending)} questions", end="", flush=True)
    finally:  # if you stop it, it only waits for the questions already on their way
        pool.shutdown(cancel_futures=True)
    models[name] = Model(name, answers, events)
    show(score(models.values(), alarms), alarms)
