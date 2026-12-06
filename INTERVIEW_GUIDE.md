# Fraud ML interview guide

## Concepts grounded in the repository

| Topic | How FraudShield applies it |
|---|---|
| Imbalance and misleading accuracy | Approval-only classification can look accurate at low prevalence. Reports include AP, precision, recall, FPR and review load. AP is interpreted relative to positive prevalence. |
| Velocity and leakage | The store counts prior events in four windows. Equal-time peers cannot see each other. The temporal protocols exclude fields or labels with unavailable decision-time provenance. |
| Weighting and sampling | Balanced tree/logistic fitting and held-in-fold resampling address imbalance separately from policy thresholds. The Elliptic wallet comparison reports the alternatives on matching development folds. |
| Decision probability | Separate chronological calibration estimates probability from model scores. Threshold search applies review capacity, recovery, and false-decline costs. A threshold can move without changing AP. |
| XGBoost and LightGBM | Both fit boosted decision trees. The benchmark includes measured results for each, using matching protocol splits. Growth choices, categorical handling and memory trade-offs depend on configuration and data. |
| Supervised and unsupervised | Tree and sequence classifiers use fraud labels. Isolation Forest measures unusual behavior. Anomaly ranking and fraud classification have different objectives. |
| Transformer | A compact sequence encoder evaluates ordered prior-event context. The synthetic crypto transformer and tree profiles are in the comparison table. The serving manifest uses the saved selected tree model. |
| Crypto graph | Degree, short-term wallet activity, clustering and historically confirmed neighbors represent wallet topology. A relationship does not establish an illicit classification. |
| Online and offline processing | Python and SQL extract online features from persisted prior events. Redis caches versioned account and device histories. Spark computes a reproducible tabular subset for batch processing. |
| Streaming and synchronous scoring | FastAPI returns a decision immediately. Kafka decouples an event producer, transactional prediction/alert consumers and lag monitoring. SQL and Kafka operations have separate failure boundaries. |
| Drift and delayed labels | SciPy KS, PSI, JS and feature tails compare distributions. A performance decline requires mature outcome labels. Blocked transactions create selection bias and ambiguous counterfactual outcomes. |
| Retraining and rollback | An independent challenger uses chronological folds and mature eligible labels, then compares AP, recall, FPR and cost against the incumbent. MLflow registration does not change serving. Explicit approval updates the versioned manifest. |
| Scaling and security | Indexes and bounded graph reads keep local queries practical. Stream ordering, queue partitioning, Redis durability, TLS, rate limiting and audited identities need operational design. Local demonstration measurements are described in the verification report. |

## Questions to rehearse

**When do you alert on drift?** Check sample support, effect size, and multiple comparisons before creating an input-drift alert. Check delayed outcomes separately to test whether performance changed. A drift alert can trigger investigation without deploying a model.

**What happens after a duplicate transaction?** Identical content returns the stored decision. Different content is rejected. The Kafka consumer records source position and can recover publication after a SQL commit. Exact offsets and separately enqueued business duplicates are handled differently.

**What trade-off would you change for a higher dollar cost of missed fraud?** Recompute thresholds on validation using actual amounts, operations capacity and legitimate-decline cost. Holdout remains separate. Examine subgroup and business effects before approval.

**How would you scale beyond one consumer?** Design partitions around the required ordering and state-sharing boundary, handle cross-shard device and wallet activity, and protect p99 authorization latency. Benchmark with realistic state, peak throughput and recovery conditions.

**What would make the model safer for actual use?** Prospective labels, privacy and access controls, review and appeals, error analyses across segments, observability, and centrally governed releases. Neither synthetic score nor a benchmark improvement establishes safe authorization.
