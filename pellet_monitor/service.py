"""Serve or score telemetry using a locally trained model."""

import argparse
import json
import logging
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .models import Scorer, load_scorer, load_selection
from .telemetry import HORIZON_MINUTES, Reading, recent_window

LOGGER = logging.getLogger(__name__)


class TelemetryReading(BaseModel):
    model_config = ConfigDict(extra="forbid")
    minute: Annotated[int, Field(strict=True, ge=0)]
    motor_load_pct: Annotated[float, Field(ge=0, le=180, allow_inf_nan=False)]
    throughput_tph: Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]
    conditioning_c: Annotated[float, Field(ge=0, le=150, allow_inf_nan=False)] | None
    downtime: bool
    alarm_active: bool


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")
    readings: list[TelemetryReading] = Field(max_length=120)


class Decision(BaseModel):
    status: Literal["inspect", "monitor", "insufficient_data", "already_active"]
    model: str
    horizon_minutes: int = HORIZON_MINUTES
    score: float | None = None
    threshold: float
    detail: str


def evaluate_request(request: Request, scorer: Scorer, name: str, threshold: float) -> Decision:
    decision = {"model": name, "threshold": threshold}
    readings = [
        Reading(row.minute, row.motor_load_pct, row.throughput_tph, row.conditioning_c)
        for row in request.readings
    ]
    windows = recent_window(readings)
    if windows is None:
        return Decision(
            **decision,
            status="insufficient_data",
            detail="Supply at least 12 consecutive one-minute readings for this line.",
        )

    current = max(request.readings, key=lambda row: row.minute)
    if current.alarm_active or current.downtime:
        return Decision(
            **decision,
            status="already_active",
            detail="Follow the line's existing alarm or downtime procedure.",
        )
    score = float(scorer(windows)[0])
    if not np.isfinite(score):
        raise RuntimeError("The selected model returned a non-finite score")
    if score >= threshold:
        return Decision(
            **decision,
            status="inspect",
            score=score,
            detail="Inspect recent feed and line readings for signs of a sustained throughput drop.",
        )
    return Decision(
        **decision,
        status="monitor",
        score=score,
        detail="Continue routine monitoring.",
    )


def create_app(artifact_dir: Path) -> FastAPI:
    selection = load_selection(artifact_dir)
    name, threshold = selection["model"], selection["threshold"]
    scorer = load_scorer(artifact_dir, name)

    app = FastAPI(title="Feed Mill Process Monitor")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ready", "model": name}

    @app.post("/predict")
    def predict(request: Request) -> Decision:
        try:
            return evaluate_request(request, scorer, name, threshold)
        except ValueError as error:
            LOGGER.warning("Telemetry request rejected: %s", error)
            raise HTTPException(status_code=422, detail=str(error)) from error

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_dir", type=Path)
    action = parser.add_subparsers(dest="action", required=True)
    serve = action.add_parser("serve")
    serve.add_argument("--port", type=int, default=8000)
    score = action.add_parser("score")
    score.add_argument("input", type=Path)
    score.add_argument("--example", choices=["inspect", "monitor", "insufficient_data"])
    args = parser.parse_args()

    if args.action == "serve":
        import uvicorn

        uvicorn.run(create_app(args.artifact_dir), host="127.0.0.1", port=args.port)
    else:
        payload = json.loads(args.input.read_text())
        if args.example:
            payload = payload[args.example]
        request = Request.model_validate(payload)
        selection = load_selection(args.artifact_dir)
        name = selection["model"]
        decision = evaluate_request(
            request, load_scorer(args.artifact_dir, name), name, selection["threshold"]
        )
        print(decision.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
