# Feed Mill Process Monitor

Feed Mill Process Monitor helps pellet-line operators decide when to inspect a line. It uses the last 12 minutes of motor load, throughput, and conditioning temperature to flag a sustained throughput drop that may start within the next 30 minutes. The API also reports when readings are incomplete or a line alarm is already active.

The local data generator produces synthetic pellet-line telemetry for training and evaluation. Validate the model on telemetry from the intended line before using its alerts in production.

## Run locally

Run these commands from the repository root. The hashed dependency lock supports Python 3.12 on Apple Silicon with macOS 14 or later. The environment, dataset, and generated model files live in the sibling runtime directory.

```sh
mkdir -p ../runtime/tmp
export TMPDIR="$PWD/../runtime/tmp"
export PIP_CACHE_DIR="$PWD/../runtime/pip-cache"
python3.12 -m venv ../runtime/venv
../runtime/venv/bin/python -m pip install --only-binary=:all: --require-hashes -r requirements-macos-arm64.lock

../runtime/venv/bin/python -m pellet_monitor.simulate ../runtime/telemetry
../runtime/venv/bin/python -m pellet_monitor.evaluate ../runtime/telemetry ../runtime/experiment

../runtime/venv/bin/python -m pellet_monitor.service ../runtime/experiment score ../runtime/experiment/demo-requests.json --example inspect
../runtime/venv/bin/python -m pytest -q --basetemp ../runtime/test
```

For a quick check, pass `--runs 20` to the simulator. Generation and evaluation expect new output directories. Use fresh paths to repeat an experiment without changing the previous output. Load model files only from a directory you trust and control. The training command writes model files, `selection.json`, `evaluation.json`, and sample requests.

## Local HTTP API

```sh
../runtime/venv/bin/python -m pellet_monitor.service ../runtime/experiment serve
```

In a second terminal at the repository root, verify the API responses and measure request latency.

```sh
curl --fail http://127.0.0.1:8000/health
../runtime/venv/bin/python -m pellet_monitor.verify_demo ../runtime/experiment/demo-requests.json
```

To score telemetry directly, send a JSON object with a `readings` array to `POST /predict`. Submit readings for one line and score every five minutes to match the evaluated decision cadence. Each reading has:

- `minute` as a nonnegative integer Unix timestamp in minutes.
- `motor_load_pct` in percent and `throughput_tph` in tonnes per hour.
- `conditioning_c` in degrees Celsius, or `null` for a missing temperature reading.
- `downtime` and `alarm_active` as booleans from the line's current status.

The service sorts unique timestamps and uses the latest 12 consecutive minutes from a request of up to 120 readings. Duplicate timestamps or invalid values return HTTP 422. The selected model and threshold are loaded once at startup.

## Operator response

- `inspect` means the score crossed the inspection threshold. Check the recent feed and line readings.
- `monitor` means the score stayed below the inspection threshold. Continue routine monitoring.
- `insufficient_data` means the latest history is incomplete. Supply a complete minute sequence and retry.
- `already_active` means the most recent reading indicates downtime or an active alarm. Follow the line's existing procedure.

Late readings can be replayed with their original timestamps. A replay with the same unique readings produces the same decision. Resolve duplicates upstream before retrying. For a missing temperature measurement, send `null` so the model can use its missing-data indicator.

See [evaluation and checks](docs/evaluation.md) for measured operating points and reproducible validation.
