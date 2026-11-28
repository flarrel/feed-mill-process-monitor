"""Check the live localhost API and measure warmed request latency."""

import argparse
from http.client import HTTPConnection
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np


def verify(path: Path, port: int, requests: int) -> dict:
    examples = json.loads(path.read_text())
    client = HTTPConnection("127.0.0.1", port, timeout=5)

    def request(method: str, route: str, payload: dict | None = None) -> tuple[int, dict]:
        encoded = json.dumps(payload) if payload is not None else None
        client.request(method, route, encoded, {"Content-Type": "application/json"})
        response = client.getresponse()
        return response.status, json.loads(response.read())

    def check(condition: bool, hint: str) -> None:
        if not condition:
            raise RuntimeError(hint)

    try:
        code, health = request("GET", "/health")
        check(code == 200 and health["status"] == "ready", "Service is not ready")
        responses = {}
        for outcome, example in examples.items():
            code, response = request("POST", "/predict", example)
            check(code == 200 and response["status"] == outcome, f"Unexpected response for {outcome}")
            responses[outcome] = response

        ordered = examples["inspect"]["readings"]
        late = ordered[:4] + ordered[5:] + ordered[4:5]
        code, replay = request("POST", "/predict", {"readings": late})
        check(code == 200 and replay == responses["inspect"], "Late-reading replay changed prediction")
        code, duplicate = request("POST", "/predict", {"readings": ordered + [ordered[0]]})
        check(code == 422 and "Duplicate" in duplicate["detail"], "Duplicate minute was not rejected")

        for _ in range(12):
            request("POST", "/predict", examples["inspect"])
        latency_ms = []
        for _ in range(requests):
            start = perf_counter_ns()
            code, response = request("POST", "/predict", examples["inspect"])
            latency_ms.append((perf_counter_ns() - start) / 1_000_000)
            check(code == 200 and response["status"] == "inspect", "Benchmark request failed")
        return {
            "model": health["model"],
            "decisions_checked": sorted(responses),
            "late_reading_replay": "matched",
            "duplicate_status_code": 422,
            "warmed_requests": requests,
            "latency_ms_p50": float(np.percentile(latency_ms, 50)),
            "latency_ms_p95": float(np.percentile(latency_ms, 95)),
        }
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--requests", type=int, default=120)
    args = parser.parse_args()
    if args.requests < 1:
        parser.error("--requests must be positive")
    print(json.dumps(verify(args.examples, args.port, args.requests), indent=2))


if __name__ == "__main__":
    main()
