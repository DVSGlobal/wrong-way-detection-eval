"""Writes the results as CSV files, the ones in the results folder."""

import csv
from pathlib import Path

from wrongway.evaluation import models
from wrongway.evaluation.dataset import read


def write(file, rows):
    rows = [{k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()} for row in rows]
    with file.open("w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, rows[0], lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    print(f"{file}: {len(rows)} rows")


def save(data, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    _, alarms, everyone = models.published(data)
    write(folder / "vision_models.csv", models.score(everyone.values(), alarms))
    write(folder / "final_system.csv", models.final_system(data, everyone))
    write(folder / "trackers.csv", read(data, "trackers"))
    sweep = read(data, "threshold_sweep")
    write(folder / "threshold_sweep.csv", [r for r in sweep if r["system"] == "final_system"])
