# Machine learning methodology

## Assessment

Development selection, calibration, and policy tuning use chronological partitions. Equal event timestamps stay together. Final metrics use an untouched-in-run holdout. The public reports reuse historical datasets previously examined by the project. They do not establish future performance on an independent dataset.

The IEEE-CIS reference uses the published 75/25 local split. The Handbook reference reproduces the published weeks and confirmation gap. The Elliptic reference uses snapshots 1–34 to fit and snapshots 35–49 to assess. Temporal variants restrict information by decision-time availability and apply outcome embargoes where appropriate.

## Models and operating decisions

Rule-based scores, supervised logistic regression and boosted trees, random forests, Isolation Forest, and a sequence transformer are compared on the same synthetic holdouts. The production-style demo serves the frozen LightGBM payment model and random forest crypto model. Candidate results and the transformer provide comparison evidence independently from the serving manifest.

The transformer consumes only ordered, available history. Class weighting, temporal resampling and thresholds affect different parts of the problem. Under- and oversampling in development use training folds only. Balanced objectives change fitted scores, probability calibration estimates an operating probability on a separate chronological set, and thresholds apply operational costs after learning.

The cost objective uses configurable false declines, review cost, avoidable loss and recovery. The published synthetic example uses 3 per review, 18 per false decline and 80% recovery on reviewed fraud. Precision describes review quality, recall describes coverage, and fixed-FPR recall is useful when review capacity is tight. See [measured comparisons](BENCHMARKS.md).

## Challenger workflow

The optional workflow uses only eligible, confirmed labels and recomputes features from strictly earlier events, including unlabeled events as context. Operational blocked rows are excluded from the supervised cohort and counted explicitly. Maturation timing is checked at fold boundaries. This limits leakage and identifies selection bias. The blocked population is still underrepresented, and sensitivity analysis or measured decision-policy exploration would be required to quantify that bias.

A candidate must clear holdout support, AP, recall, FPR and cost checks against the incumbent on the same cohort. Registration is separate from approval. No workflow retrains the frozen serving files in place.
