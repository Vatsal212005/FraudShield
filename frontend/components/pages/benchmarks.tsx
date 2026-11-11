"use client";

import { useQuery } from "@tanstack/react-query";
import { Activity, BarChart3, CircleCheck, Crosshair, GitCompareArrows, ListChecks, Target } from "lucide-react";
import Image from "next/image";
import { useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, service } from "@/lib/api";
import { benchmarkParams, bothProtocols, useReport } from "@/lib/benchmarks";
import { benchmarkClock, datasets, modelName, number, percent, performanceSchema, protocols, readable, whole,
  type Dataset, type Importance, type Metrics, type Protocol, type Report } from "@/lib/types";
import { Empty, ErrorBox, Heading, KeyValue, Metric, Panel, Pill, Select, Skeleton } from "../common";

const options = Object.entries(datasets).map(([value, label]) => ({ value, label }));
const protocolOptions = Object.entries(protocols).map(([value, label]) => ({ value, label }));
const decimal = (value: number | null | undefined) => value == null ? "—" : value.toFixed(4);
const research = (dataset: Dataset) => !dataset.startsWith("synthetic");

function MetricTiles({ metrics }: { metrics: Metrics }) {
  return <div className="metric-grid five">
    <Metric label="Average precision" value={decimal(metrics.pr_auc)} detail="Precision–recall summary" icon={<Target size={16}/>}/>
    <Metric label="ROC-AUC" value={decimal(metrics.roc_auc)} detail="Ranking performance" icon={<Activity size={16}/>} tone="blue"/>
    <Metric label="F1 score" value={decimal(metrics.f1)} detail="Frozen report threshold" icon={<GitCompareArrows size={16}/>}/>
    <Metric label="Precision" value={percent(metrics.precision, 2)} icon={<Crosshair size={16}/>} tone="green"/>
    <Metric label="Recall" value={percent(metrics.recall, 2)} icon={<ListChecks size={16}/>} tone="amber"/>
  </div>;
}
function Confusion({ metrics }: { metrics: Metrics }) {
  const matrix = metrics.confusion_matrix;
  return <Panel title="Confusion matrix" subtitle="Actual outcomes by model decision">
    <div className="panel-body">{matrix ? <div className="table-scroll"><table className="matrix" aria-label="Confusion matrix">
      <thead><tr><td></td><th scope="col">Predicted negative</th><th scope="col">Predicted positive</th></tr></thead>
      <tbody><tr><th scope="row">Actual negative</th>
        <td className="matrix-cell matrix-correct">True negatives<b>{whole(matrix[0]?.[0])}</b></td>
        <td className="matrix-cell matrix-wrong">False positives<b>{whole(matrix[0]?.[1])}</b></td></tr>
      <tr><th scope="row">Actual positive</th>
        <td className="matrix-cell matrix-wrong">False negatives<b>{whole(matrix[1]?.[0])}</b></td>
        <td className="matrix-cell matrix-correct">True positives<b>{whole(matrix[1]?.[1])}</b></td></tr></tbody>
    </table></div> : <Empty title="Confusion matrix unavailable"/>}</div>
  </Panel>;
}
function ImportanceChart({ dataset, protocol }: { dataset: Dataset; protocol: Protocol }) {
  const params = { ...benchmarkParams(dataset, protocol), asset: "importance-data" };
  const query = useQuery({ queryKey: ["importance", params], queryFn: ({ signal }) =>
    api<Importance[]>("v1/models/visuals", params, undefined, signal), staleTime: 300000 });
  const data = query.data?.slice(0, 10).map(item => ({ ...item, name: readable(item.feature) }));
  return <Panel title="Feature importance" subtitle="Top inputs from the saved selected-model artifact">
    {query.isPending && <Skeleton/>}{query.error && <div className="panel-body"><ErrorBox error={query.error} retry={() => void query.refetch()}/></div>}
    {data?.length ? <div className="chart tall" role="img" aria-label="Top ten saved feature importance values"><ResponsiveContainer>
      <BarChart layout="vertical" data={data} margin={{ top: 5, right: 20, bottom: 2, left: 2 }}>
        <CartesianGrid stroke="var(--graph-line)" horizontal={false}/><XAxis type="number" axisLine={false} tickLine={false}
          tick={{ fontSize: 10, fill: "var(--muted)" }}/><YAxis type="category" dataKey="name" width={160}
          axisLine={false} tickLine={false} tick={{ fontSize: 10, fill: "var(--muted)" }}/>
        <Tooltip contentStyle={{ background: "var(--surface)", borderColor: "var(--line)", color: "var(--text)" }}/>
        <Bar dataKey="importance" name="Reported importance" fill="#7060e8" radius={[0,4,4,0]} isAnimationActive={false}/>
      </BarChart></ResponsiveContainer></div> : query.isSuccess && <Empty title="No importance values saved"/>}
  </Panel>;
}
function Curves({ dataset, protocol }: { dataset: Dataset; protocol: Protocol }) {
  const src = service("v1/models/visuals", { ...benchmarkParams(dataset, protocol), asset: "curves" });
  const [failure, setFailure] = useState("");
  return <Panel title="Evaluation curves" subtitle="Precision–recall, ROC, and calibration from the stored evaluation">
    <div className="panel-body">{failure === src ? <Empty title="Curve artifact unavailable"/> :
      <Image key={src} onError={() => setFailure(src)} src={src} className="chart-image" width={1600} height={450}
        unoptimized alt="Stored evaluation plots showing precision versus recall, ROC, and calibration of probabilities"/>}</div>
  </Panel>;
}
function Compare({ report }: { report: Report }) {
  const candidates = Object.entries(report.development_comparison ?? {}).sort(([, a], [, b]) => b.ap - a.ap);
  const comparable = Object.entries(report.metrics);
  return <>
    <Panel title="Holdout comparison" subtitle="Models assessed on this dataset and protocol">
      <div className="table-scroll"><table><thead><tr><th>Model</th><th>Average precision</th><th>ROC-AUC</th>
        <th>Precision</th><th>Recall</th><th>F1</th></tr></thead><tbody>{comparable.map(([name, metrics]) => <tr key={name}>
          <td><strong>{modelName(name)}</strong> {name === report.selected && <Pill tone="violet">Selected</Pill>}</td>
          <td>{decimal(metrics.pr_auc)}</td><td>{decimal(metrics.roc_auc)}</td><td>{percent(metrics.precision)}</td>
          <td>{percent(metrics.recall)}</td><td>{decimal(metrics.f1)}</td></tr>)}</tbody></table></div>
    </Panel>
    {candidates.length > 0 && <Panel title="Development candidates" subtitle="Development fold scores for this same protocol">
      <div className="table-scroll"><table><thead><tr><th>Candidate</th><th>Mean average precision</th><th>Mean ROC-AUC</th><th>Ensemble weight</th>
        </tr></thead><tbody>{candidates.map(([name, metrics]) => <tr key={name}><td>{modelName(name)}</td>
          <td>{decimal(metrics.ap)}</td><td>{decimal(metrics.roc_auc)}</td><td>{percent(report.candidate_models?.weights[name])}</td>
        </tr>)}</tbody></table></div></Panel>}
    {report.reference_check && <Panel title="Published baseline reproduction"
      subtitle={`${modelName(report.reference_check.model)} on ${whole(report.reference_check.n)} eligible rows`}>
      <div className="panel-body"><KeyValue label="Average precision" value={decimal(report.reference_check.ap)}/>
        <KeyValue label="ROC-AUC" value={decimal(report.reference_check.roc_auc)}/>
        <KeyValue label="F1" value={decimal(report.reference_check.f1)}/></div></Panel>}
  </>;
}

export default function Benchmarks({ view }: { view: "models" | "experiments" | "features" }) {
  const [dataset, setDataset] = useState<Dataset>("ieee");
  const [protocol, setProtocol] = useState<Protocol>("temporal");
  const [selection, setSelection] = useState<{ run: string; name: string } | null>(null);
  const result = useReport(dataset, protocol);
  const report = result.data;
  const selected = selection?.run === report?.run_id ? selection?.name : report?.selected;
  const metrics = useQuery({ queryKey: ["performance", dataset, protocol, report?.run_id, selected],
    queryFn: ({ signal }) => api("v1/models/performance", { ...benchmarkParams(dataset, protocol), model: selected, version: report?.run_id },
      performanceSchema, signal), enabled: !!selected, staleTime: 300000 });
  const value = metrics.data?.metrics;
  const title = view === "models" ? "Model Performance" : view === "experiments" ? "Experiment Comparison" : "Feature Intelligence";
  return <>
    <Heading title={title} description="Inspect independent model evaluations, operating points, and evidence."
      actions={<><Select label="Dataset" value={dataset} options={options} onChange={value => setDataset(value as Dataset)}/>
        {bothProtocols(dataset) && <Select label="Evaluation protocol" value={protocol} options={protocolOptions}
          onChange={value => setProtocol(value as Protocol)}/>}</>}/>
    <div className="stack">
    <div className="dashboard-banner"><span><BarChart3 size={15}/><strong>{research(dataset) ? "Public benchmark" : "Synthetic evaluation"}</strong>
      <span>{research(dataset) ? "Retrospective evaluation separate from live scoring" : "Offline evaluation of synthetic-data models"}</span></span>
      {bothProtocols(dataset) && <Pill tone="violet">{protocols[protocol]}</Pill>}</div>
    {result.isPending && <Skeleton count={5}/>}
    {result.error && <ErrorBox error={result.error} retry={() => void result.refetch()}/>}
    {report && <>
      <Panel title={datasets[dataset]} subtitle={report.protocol_description ?? readable(report.target)}
        action={<Pill tone="success"><CircleCheck size={12}/> Saved evaluation</Pill>}>
        <div className="panel-body">
          <div className="section-grid equal"><div>
            <KeyValue label="Run ID" value={<span className="code">{report.run_id}</span>}/>
            <KeyValue label="Selected model" value={modelName(report.selected)}/>
            <KeyValue label="Feature schema" value={report.feature_schema}/>
          </div><div>
            <KeyValue label="Labeled dataset rows" value={whole(report.total_rows)}/>
            <KeyValue label="Holdout rows / positives" value={`${whole(report.split.test?.n ?? report.split.test?.rows)} / ${whole(report.split.test?.positives)}`}/>
            <KeyValue label="Assessment period" value={`${benchmarkClock(dataset, report.split.test?.first_time)} – ${benchmarkClock(dataset, report.split.test?.last_time)}`}/>
          </div></div>
          {Object.keys(report.metrics).length > 1 && view === "models" && <div className="gap-above"><Select label="Model" value={selected ?? ""}
            options={Object.keys(report.metrics).map(value => ({ value, label: modelName(value) }))}
            onChange={name => setSelection({ run: report.run_id, name })}/></div>}
        </div>
      </Panel>
      {view === "models" && <>
        {metrics.isPending && <Skeleton/>}{metrics.error && <ErrorBox error={metrics.error} retry={() => void metrics.refetch()}/>}
        {value && <>
          <MetricTiles metrics={value}/>
          <div className="section-grid equal"><Confusion metrics={value}/>
            <Panel title="Operating metrics" subtitle="Recorded outcomes on the selected holdout"><div className="panel-body">
              <KeyValue label="False positive rate" value={percent(value.false_positive_rate, 2)}/>
              <KeyValue label="False negative rate" value={percent(value.false_negative_rate, 2)}/>
              <KeyValue label="Fraud amount recall" value={percent(value.fraud_amount_recall, 2)}/>
              <KeyValue label={`Precision at ${value.review_k ?? "K"}`} value={percent(value.precision_at_k, 2)}/>
              <KeyValue label="Inference time" value={value.inference_ms == null ? null : number(value.inference_ms) + " ms"}/>
              <KeyValue label="Estimated cost / proxy units" value={number(value.estimated_loss ?? value.estimated_proxy_cost)}/>
            </div></Panel>
          </div>
          {value.fixed_fpr_recall?.length ? <Panel title="Recall at fixed false positive rates"><div className="table-scroll">
            <table><thead><tr><th>Target FPR</th><th>Observed ROC recall</th><th>Recall at validation cutoff</th><th>Realized FPR</th></tr></thead>
              <tbody>{value.fixed_fpr_recall.map(row => <tr key={row.target_fpr}><td>{percent(row.target_fpr)}</td>
                <td>{percent(row.test_roc_recall_at_target_fpr)}</td><td>{percent(row.test_recall_at_validation_threshold)}</td>
                <td>{percent(row.test_fpr_at_validation_threshold, 2)}</td></tr>)}</tbody></table></div></Panel> : null}
        </>}
        <Curves dataset={dataset} protocol={protocol}/>
        <ImportanceChart dataset={dataset} protocol={protocol}/>
      </>}
      {view === "experiments" && <Compare report={report}/>}
      {view === "features" && <>
        <ImportanceChart dataset={dataset} protocol={protocol}/>
        <Panel title="Feature availability" subtitle={report.feature_availability ?? "Feature names recorded in the saved model schema"}>
          <div className="panel-body group-line">{report.features?.length ? report.features.map(feature => <Pill key={feature}>{readable(feature)}</Pill>)
            : <Empty title="No feature inventory saved"/>}</div>
        </Panel>
      </>}
    </>}
    </div>
  </>;
}
