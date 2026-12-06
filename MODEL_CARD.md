# Serving model card

## Intended use

FraudShield demonstrates transaction scoring, review decisions, and investigation using normalized tokenized events. Its outputs are suitable for technical evaluation and supervised learning exercises. Model scores are risk estimates tied to the training task and policy. They do not determine whether someone committed fraud or illicit activity.

## Training data and evaluation

The frozen payment and crypto bundles use 100,000 simulated events split into 65,829 payment rows and 34,171 crypto rows. Chronological partitions separate fitting, calibration, policy selection and held-out evaluation. Each event is represented by the `event-v1` inputs available at its decision timestamp.

| Model | Holdout rows | AP | ROC-AUC | F1 |
|---|---:|---:|---:|---:|
| Debit-card LightGBM | 9,874 | 0.7499 | 0.9081 | 0.5948 |
| Crypto random forest | 5,126 | 0.8073 | 0.9055 | 0.6642 |

Public benchmarks use separate schemas and targets. The [benchmark report](BENCHMARKS.md) provides results by protocol, unaffected by serving releases. Threshold assumptions and label concerns are detailed in [methodology](ML_METHODOLOGY.md).

## Limitations and responsible use

Synthetic models may overrepresent scripted device behavior and fail when real fraud or customer behavior changes. Operational feedback may arrive late, disagree across reviewers, or be unavailable when a transaction is blocked. Geographic and device signals can proxy for sensitive context. Check disparate error rates, customer harm, privacy and operational workload before any real-world use. Preserve human review and appropriate access controls around linked wallets and case records.
