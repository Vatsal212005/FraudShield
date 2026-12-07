# Commit history provenance

FraudShield began this publication pass as a completed working directory with no Git metadata. The target repository had no refs. The original implementation, evaluation artifacts, and local verification records were backed up before initializing Git.

The July 7–December 6, 2026 commits reconstruct the logical order of the completed work. Their assigned dates are retrospective milestone labels. They do not establish when an individual change was originally written, tested, or deployed. Related changes are grouped where they share a source file or an implementation dependency. The history includes only implemented functionality. The final dependency state, security evidence, licensing, and publication documentation use the actual execution date.

| Assigned period | Implementation represented |
|---|---|
| July | Project configuration and public dataset ingestion |
| August | Transaction schemas, point-in-time features, synthetic scenarios and leakage tests |
| September | Models, calibrated training, policy evaluation and chronological data preparation |
| October | Research pipelines, persistence, Redis history, inference, replay and API tests |
| November | Analyst console, access control, Spark, Kafka, monitoring and model lifecycle management |
| December | System benchmarking, reproducible benchmark bundles, browser checks, deployment and publication |

Reconstructed commits use equal author and committer timestamps at `+05:30`. Date assignments follow the dependency order. Some early snapshots need later files for a complete runnable checkout. Use the release revision for the documented setup. Public benchmark outputs remain retrospective assessments with independent provenance described in the evaluation artifacts. [Benchmarks](BENCHMARKS.md)
