import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pellet_monitor.dataset import read_dataset
from pellet_monitor.simulate import MINUTES_PER_RUN, SEED, generate, simulate_run
from pellet_monitor.telemetry import HISTORY_MINUTES, feature_windows, tabular_features


def test_generator_is_seeded_and_keeps_future_outcomes_within_runs(tmp_path):
    assert simulate_run(1, 20, SEED).equals(simulate_run(1, 20, SEED))

    destination = tmp_path / "data"
    generate(destination, 20)
    splits, ingestion = read_dataset(destination)
    assert [splits[name].rows for name in ("train", "validation", "test")] == [
        12 * MINUTES_PER_RUN,
        4 * MINUTES_PER_RUN,
        4 * MINUTES_PER_RUN,
    ]
    assert ingestion["rows"] == 20 * MINUTES_PER_RUN
    assert all(np.isfinite(split.windows).all() for split in splits.values())
    assert all(split.windows.shape[-1] == HISTORY_MINUTES for split in splits.values())


def test_reader_rejects_a_split_with_overlapping_runs(tmp_path):
    generate(tmp_path / "data", 20)
    run = simulate_run(0, 20, SEED)
    run = run.set_column(0, "run_id", pa.array(np.full(len(run), 19, dtype=np.int32)))
    pq.write_table(run, tmp_path / "data" / "test.parquet")
    with pytest.raises(ValueError, match="nonoverlapping runs"):
        read_dataset(tmp_path / "data")


def test_feature_windows_end_at_anchor_and_encode_missing_temperature():
    rows = np.tile(np.arange(18, dtype=np.float32)[:, None], (1, 3))
    rows[9, 2] = np.nan
    windows = feature_windows(rows, np.array([11]))
    assert windows.shape == (1, 4, HISTORY_MINUTES)
    assert windows[0, 0, -1] == 11
    assert windows[0, 2, 9] == 80
    assert windows[0, 3].sum() == 1
    before = tabular_features(windows)
    rows[12:] = -100
    np.testing.assert_array_equal(tabular_features(feature_windows(rows, np.array([11]))), before)


def test_generation_failure_leaves_destination_available_for_retry(tmp_path, monkeypatch):
    from pellet_monitor import simulate

    def interrupt(run_id, runs, seed):
        if run_id == 2:
            raise RuntimeError("test interruption")
        return simulate_run(run_id, runs, seed)

    destination = tmp_path / "data"
    with monkeypatch.context() as patch:
        patch.setattr(simulate, "simulate_run", interrupt)
        with pytest.raises(RuntimeError, match="test interruption"):
            generate(destination, 20)
    assert not destination.exists()
    assert list(tmp_path.iterdir()) == []

    generate(destination, 20)
    with pytest.raises(FileExistsError):
        generate(destination, 20)
    assert read_dataset(destination)[1]["rows"] == 20 * MINUTES_PER_RUN
