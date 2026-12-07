# FraudShield benchmarks

Measured results are grouped by assessment protocol. AP means step-wise Average Precision. Comparisons across different datasets or protocols do not control for prevalence or feature availability.

## Labeled holdout results

| Dataset | Protocol | Estimator | Dataset rows | Holdout rows | Holdout prevalence | AP | ROC-AUC | F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| [Synthetic debit card](../reports/reference/synthetic_payment/metrics.json) | Synthetic | lightgbm | 65,829 | 9,874 | 9.86% | 0.7499 | 0.9081 | 0.5948 |
| [Synthetic crypto](../reports/reference/synthetic_crypto/metrics.json) | Synthetic | random forest | 34,171 | 5,126 | 14.40% | 0.8073 | 0.9055 | 0.6642 |
| [IEEE-CIS](../reports/reference/ieee/metrics.json) | Leakage-controlled temporal | weighted ensemble | 590,540 | 88,581 | 3.48% | 0.3221 | 0.8712 | 0.3633 |
| [IEEE-CIS](../reports/reference/ieee/metrics.json) | Published reference | lightgbm | 590,540 | 147,635 | 3.45% | 0.5621 | 0.9174 | 0.5379 |
| [Fraud Detection Handbook](../reports/reference/handbook/metrics.json) | Leakage-controlled temporal | weighted ensemble | 1,754,155 | 263,123 | 0.89% | 0.4345 | 0.7345 | 0.5236 |
| [Fraud Detection Handbook](../reports/reference/handbook/metrics.json) | Published reference | xgboost | 1,754,155 | 67,080 | 0.85% | 0.6942 | 0.9049 | 0.6827 |
| [Elliptic transactions](../reports/reference/elliptic_tx/metrics.json) | Leakage-controlled temporal | weighted ensemble | 46,564 | 16,670 | 6.50% | 0.6133 | 0.9021 | 0.3478 |
| [Elliptic transactions](../reports/reference/elliptic_tx/metrics.json) | Published reference | xgboost | 46,564 | 16,670 | 6.50% | 0.7959 | 0.9338 | 0.7830 |
| [Elliptic wallets](../reports/reference/elliptic_wallet/metrics.json) | Temporal wallets | catboost | 265,354 | 39,219 | 5.16% | 0.0931 | 0.5888 | 0.1106 |

## Synthetic baseline and challenger comparison

Within each domain all candidates use the same labeled held-out transactions.

| Estimator | Payment AP | Payment F1 | Crypto AP | Crypto F1 |
|---|---:|---:|---:|---:|
| rules | 0.4751 | 0.4803 | 0.3959 | 0.5773 |
| logistic | 0.4791 | 0.4389 | 0.7948 | 0.6226 |
| random forest | 0.7456 | 0.6031 | 0.8073 | 0.6642 |
| xgboost | 0.7456 | 0.6003 | 0.7926 | 0.6553 |
| lightgbm | 0.7499 | 0.5948 | 0.7947 | 0.6445 |
| isolation forest | 0.4296 | 0.4480 | 0.2597 | 0.3572 |
| transformer | 0.7102 | 0.5611 | 0.8089 | 0.6564 |

## Feature ablations

Each row removes a feature family and refits the selected synthetic model on the matching splits.

| Dataset | Removed family | Holdout AP | AP delta |
|---|---|---:|---:|
| Synthetic debit card | behavior | 0.5388 | -0.2111 |
| Synthetic debit card | device_geo | 0.6583 | -0.0916 |
| Synthetic crypto | behavior | 0.7207 | -0.0866 |
| Synthetic crypto | device_geo | 0.3551 | -0.4522 |
| Synthetic crypto | wallet_graph | 0.7698 | -0.0375 |

## Class imbalance

Elliptic wallets, CatBoost, same development folds and feature set.

| Sampling or weighting | Mean development AP | Recall at 1% FPR |
|---|---:|---:|
| none | 0.5275 | 0.4020 |
| inverse | 0.5264 | 0.3899 |
| under | 0.5339 | 0.4202 |
| over | 0.5310 | 0.4038 |

## Validation operating points

Example from the stored synthetic debit-card LightGBM validation grid. Cost assumptions and trade-offs apply within this validation split.

| Review | Block | Review load | Precision | Recall | Estimated cost |
|---:|---:|---:|---:|---:|---:|
| 16.33% | 73.57% | 7.50% | 53.60% | 66.53% | 17,594.26 |
| 26.22% | 73.57% | 2.50% | 78.95% | 58.79% | 18,739.94 |

## Measured engineering experiments

- **PySpark local mode.** Spark 4.1.4 used `local[1]` for 3,000 rows. All 9 Python fields and 4 SQL window fields matched. Parquet read, transform and write took 18.11 s after 40.66 s of startup. Peak local process-tree RSS was 1,491 MiB.
- **Asynchronous broker.** 122 source records produced 120 unique committed predictions, 15 alerts and 1 redacted dead letter, with 0 final lag. Active scoring and publication sustained 47.45 records/s over 2.57 s. This timer excludes startup and polling.
- **Synchronous Locust.** 400 requests, 0 errors and 44.53 requests/s with 1 user. HTTP latency was 22.24 ms mean, 20 ms p50, 30 ms p95 and 62 ms p99. Mean history retrieval and model inference took 1.12 ms and 3.66 ms, respectively.
- **Deterministic drift** found 12 alerts across data_drift, feature_anomalies using 137 current events and 100 prior events in the configured window.

These runs describe a single laptop with bounded workers and different timing scopes. Spark ran locally on WSL2. The HTTP and broker checks used separate SQLite databases.

Machine-readable summaries omit local replay identifiers and file paths. [HTTP](benchmarks/locust.json) · [Kafka](benchmarks/kafka-benchmark.json) · [Spark](benchmarks/spark-benchmark.json)
