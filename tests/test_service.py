import asyncio

import httpx
import numpy as np

from pellet_monitor.service import create_app
from pellet_monitor.telemetry import HISTORY_MINUTES, Reading, feature_windows, recent_window


def test_late_reading_replays_to_same_features():
    readings = [
        Reading(minute, 72.0 + minute, 18.0, 80.0)
        for minute in range(HISTORY_MINUTES)
    ]
    delayed = readings[:4] + readings[5:] + readings[4:5]
    expected = feature_windows(
        np.asarray([(r.motor_load_pct, r.throughput_tph, r.conditioning_c) for r in readings]),
        np.asarray([HISTORY_MINUTES - 1]),
    )
    np.testing.assert_array_equal(recent_window(delayed), expected)


def test_service_distinguishes_missing_duplicate_and_active_telemetry(tmp_path):
    (tmp_path / "selection.json").write_text('{"model": "rules", "threshold": 20.0}')
    app = create_app(tmp_path)
    readings = [
        {
            "minute": minute,
            "motor_load_pct": 70,
            "throughput_tph": 17,
            "conditioning_c": 80,
            "downtime": False,
            "alarm_active": False,
        }
        for minute in range(HISTORY_MINUTES)
    ]
    async def check_responses():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health = await client.get("/health")
            assert health.json() == {"status": "ready", "model": "rules"}
            scored = await client.post("/predict", json={"readings": readings})
            assert scored.json()["status"] == "inspect"
            short = await client.post("/predict", json={"readings": readings[:-1]})
            assert short.json()["status"] == "insufficient_data"
            duplicate = await client.post("/predict", json={"readings": readings + [readings[0]]})
            assert duplicate.status_code == 422
            assert "Duplicate" in duplicate.json()["detail"]

            readings[-1]["alarm_active"] = True
            active = await client.post("/predict", json={"readings": readings})
            assert active.json()["status"] == "already_active"
            readings[-1]["throughput_tph"] = -1
            malformed = await client.post("/predict", json={"readings": readings})
            assert malformed.status_code == 422

    asyncio.run(check_responses())
