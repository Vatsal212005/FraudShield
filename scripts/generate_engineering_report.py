"""Render the benchmark report from shipped evaluations and optional measured operations outputs."""

import argparse
import csv
import json
from os.path import relpath
from pathlib import Path

NAMES = {
    "synthetic_payment": "Synthetic debit card", "synthetic_crypto": "Synthetic crypto",
    "ieee": "IEEE-CIS", "handbook": "Fraud Detection Handbook", "elliptic_tx": "Elliptic transactions",
    "elliptic_wallet": "Elliptic wallets",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def report(root: Path, operations: Path, *, output_dir: Path = Path(".")) -> str:
    lines = [
        "# FraudShield benchmarks", "",
        (
            "Measured results are grouped by assessment protocol. AP means step-wise Average Precision. "
            "Comparisons across different datasets or protocols do not control for prevalence or feature availability."
        ), "",
        "## Labeled holdout results", "",
        "| Dataset | Protocol | Estimator | Dataset rows | Holdout rows | Holdout prevalence | AP | ROC-AUC | F1 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    reports = {}
    for key, label in NAMES.items():
        path = root / key / "metrics.json"
        link = Path(relpath(path, start=output_dir)).as_posix()
        primary = load(path)
        reports[key] = primary
        for result in (primary, primary.get("reference_evaluation")):
            if result is None:
                continue
            protocol = {"temporal": "Leakage-controlled temporal", "reference": "Published reference"}.get(
                result.get("benchmark_protocol"), "Synthetic" if key.startswith("synthetic") else "Temporal wallets")
            name = result["selected"]
            metric = result["metrics"][name]
            lines.append(f"| [{label}]({link}) | {protocol} | {name.replace('_',' ')} | {result['total_rows']:,} | "
                         f"{metric['n']:,} | {metric['positives']/metric['n']:.2%} | "
                         f"{metric['pr_auc']:.4f} | {metric['roc_auc']:.4f} | {metric['f1']:.4f} |")
    lines += ["", "## Synthetic baseline and challenger comparison", "",
              "Within each domain all candidates use the same labeled held-out transactions.", "",
              "| Estimator | Payment AP | Payment F1 | Crypto AP | Crypto F1 |", "|---|---:|---:|---:|---:|"]
    p, c = (reports[key]["metrics"] for key in ("synthetic_payment", "synthetic_crypto"))
    for model in p:
        if model in c:
            lines.append(f"| {model.replace('_',' ')} | {p[model]['pr_auc']:.4f} | {p[model]['f1']:.4f} | "
                         f"{c[model]['pr_auc']:.4f} | {c[model]['f1']:.4f} |")
    lines += ["", "## Feature ablations", "",
              "Each row removes a feature family and refits the selected synthetic model on the matching splits.", "",
              "| Dataset | Removed family | Holdout AP | AP delta |", "|---|---|---:|---:|"]
    for key in ("synthetic_payment", "synthetic_crypto"):
        for row in load(root / key / "ablations.json")["ablations"]:
            lines.append(f"| {NAMES[key]} | {row['removed']} | {row['test_pr_auc']:.4f} | {row['delta_pr_auc']:+.4f} |")
    lines += ["", "## Class imbalance", "", "Elliptic wallets, CatBoost, same development folds and feature set.", "",
              "| Sampling or weighting | Mean development AP | Recall at 1% FPR |", "|---|---:|---:|"]
    with (root / "elliptic_wallet" / "comparison.csv").open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row["candidate"].startswith("imbalance_"):
                lines.append(f"| {row['candidate'].removeprefix('imbalance_')} | {float(row['ap']):.4f} | "
                             f"{float(row['recall_at_fpr_01']):.4f} |")
    lines += ["", "## Validation operating points", "",
              (
                  "Example from the stored synthetic debit-card LightGBM validation grid. "
                  "Cost assumptions and trade-offs apply within this validation split."
              ), "",
              "| Review | Block | Review load | Precision | Recall | Estimated cost |", "|---:|---:|---:|---:|---:|---:|"]
    with (root / "synthetic_payment" / "thresholds_lightgbm.csv").open(newline="", encoding="utf-8-sig") as handle:
        grid = list(csv.DictReader(handle))
    for row in [grid[0], max(grid, key=lambda item: float(item["flag_f1"]))]:
        lines.append("| " + " | ".join(f"{float(row[key]):.2%}" for key in
                     ("review", "block", "review_rate", "flag_precision", "flag_recall")) +
                     f" | {float(row['estimated_loss']):,.2f} |")
    lines += ["", "## Measured engineering experiments", ""]
    for filename, name in [
        ("spark-benchmark.json", "PySpark local mode"), ("kafka-benchmark.json", "Asynchronous broker"),
        ("locust.json", "Synchronous Locust"), ("drift-report.json", "Deterministic drift")
    ]:
        path = operations / filename
        if not path.is_file():
            lines.append(f"- **{name}** has no verified measurement artifact in this run.")
            continue
        measured = load(path)
        if filename == "drift-report.json":
            kinds = sorted({row["type"] for row in measured["alerts"]})
            lines.append(f"- **{name}** found {len(measured['alerts'])} alerts across "
                         f"{', '.join(kinds) or 'no alert categories'} using {measured['current_volume']} current events "
                         f"and {measured['previous_volume']} prior events in the configured window.")
        elif filename == "spark-benchmark.json":
            parity = measured["parity"]
            lines.append(f"- **{name}.** Spark {measured['spark_version']} used `{measured['master']}` "
                         f"for {measured['rows']:,} rows. All {len(parity['python_fields'])} Python fields "
                         f"and {len(parity['sql_fields'])} SQL window fields matched. "
                         f"Parquet read, transform and write took {measured['read_transform_write_seconds']:.2f} s "
                         f"after {measured['spark_start_seconds']:.2f} s of startup. Peak local process-tree "
                         f"RSS was {measured['peak_local_process_tree_rss_mib']:,.0f} MiB.")
        elif filename == "kafka-benchmark.json":
            lines.append(f"- **{name}.** {measured['processed']} source records produced "
                         f"{measured['predictions']} unique committed predictions, {measured['alerts']} alerts "
                         f"and {measured['dead_letters']} redacted dead letter, with {measured['lag']['total_lag']} "
                         f"final lag. Active scoring and publication sustained {measured['busy_records_per_second']:.2f} "
                         f"records/s over {measured['busy_seconds']:.2f} s. This timer excludes startup and polling.")
        else:
            lines.append(f"- **{name}.** {measured['requests']} requests, {measured['errors']} errors "
                         f"and {measured['requests_per_second']:.2f} requests/s with {measured['users']} user. "
                         f"HTTP latency was {measured['avg_http_ms']:.2f} ms mean, {measured['http_p50_ms']} ms p50, "
                         f"{measured['http_p95_ms']} ms p95 and {measured['http_p99_ms']} ms p99. Mean history retrieval "
                         f"and model inference took {measured['feature_retrieval_ms']['mean']:.2f} ms "
                         f"and {measured['model_inference_ms']['mean']:.2f} ms, respectively.")
    lines += ["", (
        "These runs describe a single laptop with bounded workers and different timing scopes. "
        "Spark ran locally on WSL2. The HTTP and broker checks used separate SQLite databases."
    )]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("reports/reference"))
    parser.add_argument("--operations", type=Path, default=Path("data/ops"))
    parser.add_argument("--output", type=Path, default=Path("docs/BENCHMARKS.md"))
    args = parser.parse_args()
    args.output.write_text(report(args.reports, args.operations, output_dir=args.output.parent), encoding="utf-8")


if __name__ == "__main__":
    main()
