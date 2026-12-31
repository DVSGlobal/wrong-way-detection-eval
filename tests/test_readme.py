"""The tables in the README say the same as the CSV files."""

import csv
import re
from pathlib import Path

REPOSITORY = Path(__file__).parent.parent
TRACKERS = {"C-BIoU": "c_biou", "Ultralytics Tracker": "ultralytics_tracker"}


def results(name):
    with (REPOSITORY / "results" / f"{name}.csv").open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def tables():
    """The rows of each table in the README, without the header, by the first column's title."""
    text = (REPOSITORY / "README.md").read_text(encoding="utf-8")
    found = {}
    for block in re.findall(r"(?:^\|.*\n)+", text, re.M):
        rows = [
            [cell.strip(" *") for cell in row.strip("|\n").split("|")] for row in block.splitlines()
        ]
        found[rows[0][0]] = rows[2:]
    return found


def letters(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def test_trackers():
    published = {row["tracker"]: row for row in results("trackers")}
    rows = tables()["Tracker"]
    assert len(rows) == 8
    for name, default, tuned, false_alarms in rows:
        name = name.split(",")[0].strip(" *")
        key = TRACKERS.get(name, letters(name))
        best = published[f"{key}_tuned"]
        assert (default, tuned) == (published[f"{key}_default"]["caught"], best["caught"]), name
        assert false_alarms == f"{float(best['false_alarms_per_day']):.1f}", name


def test_vision_models():
    published = {letters(row["model"]): row for row in results("vision_models")}
    rows = tables()["Model"]
    assert [letters(name) for name, *_ in rows] == list(published)
    for name, *cells in rows:
        row = published[letters(name)]
        for way, cell in zip(("one_photo", "six_frames", "photo_then_six"), cells):
            dollars = row[f"dollars_{way}"]
            cost = f" (${float(dollars):.2f})" if dollars else ""
            assert cell == row[f"mistakes_{way}"] + cost, name


def test_final_system():
    for row, published in zip(tables()["System"], results("final_system"), strict=True):
        caught, total = re.findall(r"\d+", row[1])
        assert (caught, total) == (published["caught"], published["wrong_way_total"])
        assert row[2] == f"{float(published['false_alarms_per_day']):.1f}"
