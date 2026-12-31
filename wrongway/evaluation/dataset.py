"""The published data: huggingface.co/datasets/DVSGlobal/wrong-way-detection-eval"""

from pathlib import Path

import pyarrow.parquet as pq

DATASET = "DVSGlobal/wrong-way-detection-eval"
HEAVY = ("boxes/*", "pictures.parquet", "videos/*")


def download(need=None):
    """Downloads the tables, with only the heavy ones that are needed. Returns their folder."""
    from huggingface_hub import snapshot_download

    skip = [pattern for pattern in HEAVY if pattern != need]
    folder = snapshot_download(
        DATASET, repo_type="dataset", allow_patterns="*.parquet", ignore_patterns=skip
    )
    return Path(folder)


def read(data, table):
    return pq.read_table(data / f"{table}.parquet").to_pylist()


def days_of_video(data):
    """How much video there is on the test days. The camera didn't record all the time."""
    sweep = read(data, "threshold_sweep")
    return next(row["days"] for row in sweep if row["system"] == "final_system")
