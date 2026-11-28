# Evaluation

## Data and decision

The baseline run generated 1,000,000 synthetic minute readings across eight lines with seed 703. Each run has 500 minutes and belongs to one of three operating regimes. The generator adds noisy precursors, benign disturbances with similar signals, realized drops, downtime, and missing temperature values. The simulated drop lasts at least 14 minutes. An eligible window is positive when a drop starts in the following 30 minutes.

The reader scans one Parquet row group per run. It validates unique, chronological runs, consecutive minutes, and complete history and outcome windows. Complete runs form chronological training, validation, and holdout sets of 600,000, 200,000, and 200,000 raw rows. There is a 30-minute separation between runs. Input windows contain only the latest 12 minutes as of the decision. The later holdout contains more variable-feed runs to exercise a change in operating mix.

## Model selection

The rules baseline scores high motor load and low throughput. Logistic regression gives a linear comparison on rolling statistics. Histogram gradient boosting can capture interactions among those same statistics. A small PyTorch convolutional classifier uses the sequence directly. All four use the same input windows.

For each candidate, freeze the validation threshold at up to eight alerts per 100 eligible windows. Select the model by highest validation recall at that budget, with average precision as a tiebreaker. The temporal model had the highest validation recall at 41.6%. A reload check reproduced the pre-save scores for all candidates on the same 32 validation windows within an absolute tolerance of 0.000001. All observed differences were zero in this run.

## Holdout results

The holdout contained 33,937 eligible windows and 3,216 positive windows. Metrics are calculated per window. Nearby decisions can refer to the same eventual drop.

| Candidate | Average precision | Recall | Precision | Alert rate |
|---|---:|---:|---:|---:|
| Rules | 0.240 | 39.3% | 23.5% | 15.9% |
| Logistic regression | 0.424 | 46.4% | 38.3% | 11.5% |
| Gradient boosting | 0.427 | 45.6% | 40.6% | 10.6% |
| Temporal convolution | 0.437 | 47.1% | 41.3% | 10.8% |

The selected model alerted on 3,671 windows, including 1,515 positive windows and 2,156 false alerts. The validation limit applies to the validation set. The same frozen threshold produced 10.8 alerts per 100 windows on holdout. In variable-feed operation, it produced 18.0 alerts per 100 windows with 55.9% recall. In standard production, it produced 5.8 alerts per 100 windows with 36.3% recall. Review all line and regime slices in the generated `evaluation.json` before choosing an operating threshold for new data.

## Missing temperature and delayed readings

For a stress test, simulate an eight-minute temperature outage at the end of every holdout window. Filling missing readings with zero while leaving the mask off triggered an alert for every window. Using the reference temperature with the missing-data mask reduced the alert rate to 11.6%, with 38.4% recall and 31.3% precision. This policy reduces alert overload in the simulated outage while leaving more positive windows unflagged than in the regular holdout.

A replay with one delayed reading initially returned insufficient data because the sequence check used arrival order. The regression test reproduced the failure. After sorting by telemetry minute, the live API returned the same score and decision for both orders. It continued to return HTTP 422 for duplicate minutes.

## Measured execution

Across two runs on the development Mac, ingestion and feature extraction processed one million rows in 0.48–0.55 seconds, with 274–352 MiB peak process RSS measured at the end of ingestion. Both runs reproduced the same model, holdout, and outage metrics. That memory reading includes the loaded Python process and the derived feature windows. It excludes subsequent training.

The localhost API check exercised inspection, monitoring, insufficient data, late-reading replay, and duplicate rejection. Across 120 warmed sequential requests on a persistent localhost connection, median latency was 0.55 ms and p95 was 0.67 ms. These figures are a single-machine baseline. Use the commands in the README to reproduce the checks on your machine.

## Limits

The generator supplies the window labels, regime changes, and outages. The API verification uses requests drawn from the synthetic holdout. Evaluation on plant telemetry is needed to measure event-level recall, useful inspection lead time, and operator outcomes.
