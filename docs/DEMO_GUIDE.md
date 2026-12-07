# Five-minute FraudShield demo

Start the lightweight console using [the deployment guide](DEPLOYMENT.md). Use the stream selector in the header to keep each replay and its labels separate.

| Time | Walkthrough |
|---|---|
| 0:00–0:45 | Open **Transaction Simulator**, choose **Normal traffic**, and start replay. Open **Watch transactions** and inspect live scoring and approval decisions from the saved models. |
| 0:45–1:30 | After the first replay finishes, use **Load guided demo**. It sets card testing, seed 43, and 90 events. Start it and follow the new stream. Open **Fraud Alerts** as scores arrive. |
| 1:30–2:15 | Open a flagged transaction. Show its score, persisted model and policy versions, behavioral feature values, and signed SHAP contributions. Open a case and add a note if demonstrating analyst actions. |
| 2:15–3:00 | Switch to a scored crypto replay or filter transactions for crypto transfers. Open a wallet, select two-hop depth, and separate related transaction scores from known registry labels. |
| 3:00–3:45 | Open **Experiment Comparison** and choose **Synthetic Debit Card** for the rule baseline and ML challengers. Show **Model Performance** for one public dataset and switch protocols to explain feature availability. |
| 3:45–4:30 | Open **Risk Policies**. Select a labeled replay, modify review or block cutoffs, and estimate cost. Explain that live policy changes require administrator approval. |
| 4:30–5:00 | Show the structured monitoring output from the deterministic drift scenario below. Point out distribution alerts and the separate simulated-label metrics. |

## Reproduce the drift evidence

With the Python environment active, create a disposable database and run the paced replay before the interview. These commands do not train a model.

```powershell
$env:FRAUDSHIELD_DATABASE_URL = 'sqlite:///data/ops/monitor-fixture.db'
python -m alembic upgrade head
python -m scripts.engineering_fixture --mode drift --events 360 --seed 43 --stream replay-monitor-43
python -m fraudshield.monitoring --stream replay-monitor-43 --domain payment --window-hours 24 --simulation-labels --output data/ops/drift-report.json
```

Reuse the same stream only with the same seed, generator and event count. The measured fixture produced nine feature drift alerts and three feature-anomaly flags, including drift in transaction amount. Its outcome metrics come from simulator labels.
