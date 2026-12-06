# Dataset documentation

| Source | Use | Limitations |
|---|---|---|
| FraudShield synthetic events | Seeded debit-card and crypto training, replay demonstrations and test fixtures | Generated labels, behavior and drift differ from live customers. Ground truth is available for synthetic events, including blocked events. |
| IEEE-CIS | 590,540 labeled card transactions joined to the released identity table | Anonymized event and identity fields include undocumented availability. The temporal protocol excludes fields outside its declaration. Approximate account identifiers are proxies. |
| Fraud Detection Handbook | 1,754,155 simulated card transactions | Published reference and temporal protocols use different windows. The published baseline applies card eligibility rules and the reference report discloses the eligible subset. |
| Elliptic++ transactions | 203,769 transactions, including 46,564 labeled transactions | Illicit activity is a separate target from debit-card fraud. Unknown labels can supply graph history. Opaque, bidirectional reference features are excluded from temporal scoring. |
| Elliptic++ wallets | 265,354 labeled wallets in the reported assessment | Labels apply to wallet snapshots. Flagged relationships are risk indicators and do not establish intent. |

The pipeline preserves source datasets and published bundles locally. Raw datasets, serving binaries, private logs and databases are excluded from source control. Follow [data sources and methodology references](docs/REFERENCES.md) and their licenses when obtaining data. [Benchmark tables](BENCHMARKS.md) contain holdout sizes, prevalence and metrics.
