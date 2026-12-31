"""Catches vehicles that go the wrong way on a one-way street.

wrongway evaluate                            the results, from the published answers
wrongway evaluate --tracker bot_sort         links 11 million boxes and counts the alarms
wrongway evaluate --model claude-opus-5-6    asks a vision model about the same 163 alarms
wrongway run street.mp4                      the whole system on your own video
"""

import argparse
import os
from pathlib import Path


def evaluate(args):
    from wrongway.evaluation import dataset

    need = "boxes/*" if args.tracker else "pictures.parquet" if args.model else None
    data = args.data or dataset.download(need)
    if args.tracker:
        from wrongway.evaluation import trackers

        trackers.evaluate(data, args.tracker, args.workers, args.tuning)
    elif args.model:
        from wrongway.evaluation import models

        models.evaluate(data, args.model, args.url, args.workers)
    elif args.save:
        from wrongway.evaluation import results

        results.save(data, args.save)
    else:
        from wrongway.evaluation import models

        models.report(data)


def run(args):
    from wrongway.run import run

    run(args.video, args.wrong_way, args.check, args.url, args.street, args.save)


def parser():
    main = argparse.ArgumentParser(
        prog="wrongway", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = main.add_subparsers(required=True, metavar="{evaluate,run}")
    url = "address of a local server that speaks Claude's Messages API, like llama.cpp"

    c = commands.add_parser("evaluate", help="recompute the results, or score a model or a tracker")
    c.add_argument(
        "--model", metavar="NAME", help="a Claude model, or any name together with --url"
    )
    c.add_argument("--url", help=url)
    c.add_argument(
        "--tracker",
        metavar="NAME",
        help="bot_sort, first_tracker, or a Python file with a function follow(frames)",
    )
    c.add_argument(
        "--tuning", action="store_true", help="only the first day, to choose a tracker's settings"
    )
    c.add_argument("--save", metavar="FOLDER", help="write the results as CSV files")
    c.add_argument(
        "--data", type=Path, metavar="FOLDER", help="the dataset, if you already downloaded it"
    )
    c.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) // 2),
        help="processes for a tracker, or questions at the same time for a model",
    )
    c.set_defaults(do=evaluate)

    c = commands.add_parser("run", help="find vehicles going the wrong way in a video")
    c.add_argument("video")
    c.add_argument(
        "--wrong-way",
        choices=["left", "right"],
        default="left",
        help="the side of the picture that wrong-way vehicles drive toward (default: left)",
    )
    c.add_argument("--check", metavar="MODEL", help="a vision model that checks every alarm")
    c.add_argument("--url", help=url)
    c.add_argument("--street", help="one sentence that says how legal traffic moves in the picture")
    c.add_argument("--save", metavar="FOLDER", help="save what the model sees for each alarm")
    c.set_defaults(do=run)
    return main


def main():
    args = parser().parse_args()
    args.do(args)


if __name__ == "__main__":
    main()
