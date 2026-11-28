"""The telemetry contract and feature calculations shared by training and serving."""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HISTORY_MINUTES = 12
HORIZON_MINUTES = 30
DECISION_INTERVAL = 5
SENSORS = ("motor_load_pct", "throughput_tph", "conditioning_c")
CHANNELS = (*SENSORS, "temperature_missing")


@dataclass(frozen=True)
class Reading:
    minute: int
    motor_load_pct: float
    throughput_tph: float
    conditioning_c: float | None


def feature_windows(values: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """Return channels × minutes ending at each specified row, with no look-ahead."""
    sensors = sliding_window_view(values, HISTORY_MINUTES, axis=0)[
        anchors - HISTORY_MINUTES + 1
    ].copy()
    missing = np.isnan(sensors[:, 2, :])
    # A fixed reference and an explicit mask preserve the distinction between
    # missing data and an actual reading. No future reading is used to impute.
    sensors[:, 2, :] = np.where(missing, 80.0, sensors[:, 2, :])
    return np.concatenate((sensors, missing[:, None, :]), axis=1).astype(np.float32)


def tabular_features(windows: np.ndarray) -> np.ndarray:
    sensors = windows[:, :3, :]
    return np.column_stack(
        (
            sensors[:, :, -1],
            sensors.mean(axis=2),
            sensors.std(axis=2),
            sensors[:, :, -3:].mean(axis=2) - sensors[:, :, :3].mean(axis=2),
            windows[:, 3, :].mean(axis=1),
        )
    )


def rules_score(windows: np.ndarray) -> np.ndarray:
    return windows[:, 0, -3:].mean(axis=1) - 2 * windows[:, 1, -3:].mean(axis=1)


def recent_window(readings: list[Reading]) -> np.ndarray | None:
    minutes = [reading.minute for reading in readings]
    if len(set(minutes)) != len(minutes):
        raise ValueError("Duplicate telemetry minute")
    if len(readings) < HISTORY_MINUTES:
        return None

    # Arrival order can differ from event order during an upstream retry.
    ordered = sorted(readings, key=lambda reading: reading.minute)
    recent = ordered[-HISTORY_MINUTES:]
    if any(right.minute - left.minute != 1 for left, right in zip(recent, recent[1:])):
        return None
    values = np.asarray(
        [(r.motor_load_pct, r.throughput_tph, r.conditioning_c) for r in recent],
        dtype=np.float32,
    )
    return feature_windows(values, np.asarray([HISTORY_MINUTES - 1]))
