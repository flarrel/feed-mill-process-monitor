"""Read complete runs without materializing the raw dataset as one table."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Iterator
import resource
import sys

import numpy as np
from pyarrow import Table
from pyarrow.parquet import ParquetFile

from .simulate import REGIMES, SPLITS
from .telemetry import HISTORY_MINUTES, HORIZON_MINUTES, SENSORS, feature_windows


@dataclass
class Split:
    windows: np.ndarray
    labels: np.ndarray
    lines: np.ndarray
    regimes: np.ndarray
    rows: int


def read_runs(path: Path) -> Iterator[Table]:
    with ParquetFile(path) as source:
        for index in range(source.num_row_groups):
            yield source.read_row_group(index)


def sensor_values(run: Table) -> np.ndarray:
    return np.column_stack([run[name].to_numpy() for name in SENSORS]).astype(np.float32)


def read_dataset(source: Path) -> tuple[dict[str, Split], dict]:
    start = perf_counter()
    splits = {}
    previous_run = -1
    previous_end = -HORIZON_MINUTES - 1
    for name in SPLITS:
        blocks = []
        labels = []
        lines = []
        regimes = []
        rows = 0
        for run in read_runs(source / f"{name}.parquet"):
            minutes = run["minute"].to_numpy()
            ids = run["run_id"].to_numpy()
            if ids[0] <= previous_run or np.any(ids != ids[0]):
                raise ValueError("Expected a unique and increasing run ID per row group")
            if minutes[0] - previous_end <= HORIZON_MINUTES or np.any(np.diff(minutes) != 1):
                raise ValueError("Expected consecutive timestamps and nonoverlapping runs")
            previous_run, previous_end = int(ids[0]), int(minutes[-1])
            rows += len(run)
            anchors = np.flatnonzero(run["eligible"].to_numpy())
            if np.any(anchors < HISTORY_MINUTES - 1) or np.any(anchors >= len(run) - HORIZON_MINUTES):
                raise ValueError("An eligible row is missing its history or outcome horizon")
            values = sensor_values(run)
            if not (np.isfinite(values[:, :2]).all() and not np.isinf(values[:, 2]).any()):
                raise ValueError("Invalid sensor value in run")
            blocks.append(feature_windows(values, anchors))
            labels.append(run["drop_within_30m"].to_numpy()[anchors])
            lines.append(run["line"].to_numpy()[anchors])
            regimes.append(np.full(len(anchors), REGIMES.index(run["regime"][0].as_py()), dtype=np.int8))
        if not blocks:
            raise ValueError(f"Empty {name} partition")
        splits[name] = Split(
            np.concatenate(blocks),
            np.concatenate(labels),
            np.concatenate(lines),
            np.concatenate(regimes),
            rows,
        )
    seconds = perf_counter() - start
    raw_rows = sum(split.rows for split in splits.values())
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return splits, {
        "rows": raw_rows,
        "seconds": seconds,
        "rows_per_second": raw_rows / seconds,
        "peak_process_rss_mib": rss / (1024 ** (2 if sys.platform == "darwin" else 1)),
    }
