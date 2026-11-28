"""Train model candidates, freeze an alert policy, and score the holdout."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from .dataset import read_dataset, read_runs
from .models import MODEL_NAMES, fit_models, load_scorer
from .output import new_output_dir
from .simulate import LINE_COUNT, REGIMES, SEED
from .telemetry import HISTORY_MINUTES, SENSORS

ALERT_BUDGET = 0.08
RELOAD_TOLERANCE = 1e-6


def budget_threshold(scores: np.ndarray, fraction: float = ALERT_BUDGET) -> float:
    """Use a deterministic threshold that stays within budget despite tied scores."""
    unique, counts = np.unique(np.asarray(scores, dtype=np.float64), return_counts=True)
    limit = int(len(scores) * fraction)
    allowed = unique[::-1][counts[::-1].cumsum() <= limit]
    return float(allowed[-1]) if allowed.size else float(np.nextafter(unique[-1], np.inf))


def metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    alerts = scores.astype(np.float64, copy=False) >= threshold
    positives = int(labels.sum())
    hits = int(np.count_nonzero(alerts & labels))
    alert_count = int(alerts.sum())
    return {
        "windows": len(labels),
        "positive_windows": positives,
        "alerts": alert_count,
        "true_positive_alerts": hits,
        "false_positive_alerts": alert_count - hits,
        "alert_rate": alert_count / len(labels),
        "average_precision": float(average_precision_score(labels, scores)) if positives else None,
        "recall": hits / positives if positives else None,
        "precision": hits / alert_count if alert_count else None,
    }


def save_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def demo_requests(source: Path, predictions: np.ndarray, threshold: float) -> dict:
    examples = {}
    offset = 0
    for run in read_runs(source / "test.parquet"):
        anchors = np.flatnonzero(run["eligible"].to_numpy())
        for index, anchor in enumerate(anchors):
            risk = float(predictions[offset + index])
            outcome = "inspect" if risk >= threshold else "monitor"
            # Keep demo cases away from the cutoff, where batched and
            # single-request floating point rounding could change a decision.
            if outcome in examples or abs(risk - threshold) <= 1e-5:
                continue
            window = run.slice(int(anchor) - HISTORY_MINUTES + 1, HISTORY_MINUTES)
            examples[outcome] = {
                "readings": window.select(["minute", *SENSORS, "downtime", "alarm_active"]).to_pylist()
            }
            if len(examples) == 2:
                examples["insufficient_data"] = {"readings": examples["monitor"]["readings"][:3]}
                return examples
        offset += len(anchors)
    raise ValueError("Holdout did not yield both inspect and monitor examples")


def evaluate(source: Path, output: Path, seed: int = SEED) -> dict:
    with new_output_dir(output) as staged:
        return run_evaluation(source, staged, seed)


def run_evaluation(source: Path, output: Path, seed: int) -> dict:
    splits, ingestion = read_dataset(source)
    train, validation, test = (splits[key] for key in ("train", "validation", "test"))
    if any(split.labels.size == 0 or np.unique(split.labels).size < 2 for split in splits.values()):
        raise ValueError("Each split must include both classes")

    reference = validation.windows[:32]
    initial_scores = fit_models(train.windows, train.labels, output, seed, reference)
    models = {}
    test_scores = {}
    with threadpool_limits(limits=2):
        for name in MODEL_NAMES:
            score = load_scorer(output, name)
            restored = score(reference)
            np.testing.assert_allclose(restored, initial_scores[name], rtol=0, atol=RELOAD_TOLERANCE)
            validation_scores = score(validation.windows)
            threshold = budget_threshold(validation_scores)
            models[name] = {
                "threshold": threshold,
                "reload_max_absolute_error": float(np.max(abs(restored - initial_scores[name]))),
                "validation": metrics(validation.labels, validation_scores, threshold),
            }

        selected = max(
            MODEL_NAMES,
            key=lambda name: (
                models[name]["validation"]["recall"],
                models[name]["validation"]["average_precision"],
            ),
        )
        threshold = models[selected]["threshold"]
        for name in MODEL_NAMES:
            test_scores[name] = load_scorer(output, name)(test.windows)
            models[name]["test"] = metrics(test.labels, test_scores[name], models[name]["threshold"])
        by_line = {
            str(line): metrics(test.labels[mask], test_scores[selected][mask], threshold)
            for line in range(LINE_COUNT)
            if (mask := test.lines == line).any()
        }
        by_regime = {
            name: metrics(test.labels[mask], test_scores[selected][mask], threshold)
            for index, name in enumerate(REGIMES)
            if (mask := test.regimes == index).any()
        }
        # Emulate a temperature sensor outage in the serving model's holdout
        # windows. Compare a naive 0 °C fill to the trained missing-data policy.
        scorer = load_scorer(output, selected)
        outage = test.windows.copy()
        outage[:, 2, -8:] = 0.0
        outage[:, 3, -8:] = 0.0
        naive = metrics(test.labels, scorer(outage), threshold)
        outage[:, 2, -8:] = 80.0
        outage[:, 3, -8:] = 1.0
        revised = metrics(test.labels, scorer(outage), threshold)

    selection = {"model": selected, "threshold": threshold}
    report = {
        "dataset": "seeded synthetic pellet-line telemetry",
        "seed": seed,
        "alert_budget_fraction_on_validation": ALERT_BUDGET,
        "selection": selection,
        "rows_by_split": {name: split.rows for name, split in splits.items()},
        "ingestion": ingestion,
        "models": models,
        "selected_model_by_line": by_line,
        "selected_model_by_regime": by_regime,
        "temperature_outage": {"zero_fill_no_mask": naive, "reference_fill_with_mask": revised},
    }
    save_json(output / "selection.json", selection)
    save_json(output / "evaluation.json", report)
    save_json(output / "demo-requests.json", demo_requests(source, test_scores[selected], threshold))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path, help="A new directory for local model artifacts")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    result = evaluate(args.dataset, args.output, args.seed)
    print(json.dumps({"selection": result["selection"], "ingestion": result["ingestion"]}, indent=2))


if __name__ == "__main__":
    main()
