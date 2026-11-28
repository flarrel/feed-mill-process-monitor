"""Generate labeled synthetic pellet-line runs as partitioned Parquet."""

import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .telemetry import DECISION_INTERVAL, HISTORY_MINUTES, HORIZON_MINUTES, SENSORS

MINUTES_PER_RUN = 500
LINE_COUNT = 8
FIRST_MINUTE = 29_500_000
SEED = 703
REGIMES = ("standard", "high_throughput", "variable_feed")
SPLITS = ("train", "validation", "test")


def split_for_run(run_id: int, total_runs: int) -> str:
    if run_id < total_runs * 3 // 5:
        return "train"
    if run_id < total_runs * 4 // 5:
        return "validation"
    return "test"


def simulate_run(run_id: int, total_runs: int, seed: int) -> pa.Table:
    rng = np.random.default_rng([seed, run_id])
    line = run_id % LINE_COUNT
    split = split_for_run(run_id, total_runs)
    regime = int(rng.choice(3, p=(0.40, 0.25, 0.35) if split == "test" else (0.60, 0.25, 0.15)))
    count = MINUTES_PER_RUN
    local = np.arange(count)
    first_minute = FIRST_MINUTE + run_id * (count + HORIZON_MINUTES)
    expected = 18.0 + 0.27 * line + (0.0, 2.4, -0.5)[regime] + rng.normal(0, 0.7)
    throughput = expected + 0.8 * np.sin(local / 32) + rng.normal(0, 0.65, count)
    motor = 68.0 + 0.28 * line + 2 * regime + rng.normal(0, 2.8, count)
    temperature = 79.0 + 1.4 * regime + 0.9 * np.sin(local / 43) + rng.normal(0, 1.15, count)
    downtime = np.zeros(count, dtype=bool)

    # Both benign disturbances and pre-event drift affect the same sensors.
    # Some actual drops have weak precursors, so the signals are imperfect.
    onsets: list[int] = []
    for center in (110, 245, 380):
        onset = center + int(rng.integers(-32, 33))
        duration = int(rng.integers(14, 33))
        failure = rng.random() < (0.27, 0.44, 0.55)[regime]
        strength = rng.uniform(0.3, 1.4) * (1.0 if failure else 0.68)
        lead_in = slice(onset - 24, onset)
        ramp = np.linspace(0.0, 1.0, 24)
        motor[lead_in] += 8.5 * strength * ramp
        throughput[lead_in] -= 1.65 * strength * ramp
        temperature[lead_in] -= 3.0 * strength * ramp
        if failure:
            stop = onset + duration
            throughput[onset:stop] = rng.uniform(0.43, 0.63) * expected + rng.normal(0.0, 0.4, duration)
            motor[onset:stop] += rng.uniform(7.0, 14.0)
            downtime[onset + 8:stop] = rng.random(duration - 8) < 0.18
            onsets.append(onset)
        else:
            throughput[onset:onset + 6] -= rng.uniform(0.0, 2.3)

    throughput[downtime] = 0.0
    missing_temperature = rng.random(count) < (0.015 if regime != 2 else 0.06)
    target = np.zeros(count, dtype=bool)
    for onset in onsets:
        target[onset - HORIZON_MINUTES:onset] = True
    # Operators review one score every five minutes. Remove windows already
    # within a drop and ones whose full outcome would be outside this run.
    alarm_active = throughput < expected * 0.72
    operational = ~downtime & ~alarm_active
    eligible = (
        (local >= HISTORY_MINUTES - 1)
        & (local < count - HORIZON_MINUTES)
        & (local % DECISION_INTERVAL == 0)
        & operational
    )
    return pa.table(
        {
            "run_id": np.full(count, run_id, dtype=np.int32),
            "line": np.full(count, line, dtype=np.int8),
            "regime": [REGIMES[regime]] * count,
            "minute": (first_minute + local).astype(np.int64),
            SENSORS[0]: motor.astype(np.float32),
            SENSORS[1]: throughput.astype(np.float32),
            SENSORS[2]: pa.array(temperature.astype(np.float32), mask=missing_temperature),
            "downtime": downtime,
            "alarm_active": alarm_active,
            "eligible": eligible,
            "drop_within_30m": target,
        }
    )


def generate(destination: Path, runs: int, seed: int = SEED) -> None:
    if runs < 20:
        raise ValueError("Use at least 20 runs for chronological train, validation, and test splits")
    destination.mkdir(parents=True, exist_ok=False)
    writer = None
    active_split = None
    try:
        for run_id in range(runs):
            split = split_for_run(run_id, runs)
            table = simulate_run(run_id, runs, seed)
            if split != active_split:
                if writer is not None:
                    writer.close()
                writer = pq.ParquetWriter(destination / f"{split}.parquet", table.schema, compression="zstd")
                active_split = split
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="A new directory for the Parquet partitions")
    parser.add_argument("--runs", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    generate(args.destination, args.runs, args.seed)
    print(f"Wrote {args.runs * MINUTES_PER_RUN:,} simulated rows to {args.destination}")


if __name__ == "__main__":
    main()
