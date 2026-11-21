"use client";
import { useQuery } from "@tanstack/react-query";
import { Activity, Gauge, ScanLine, TriangleAlert } from "lucide-react";
import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "@/lib/api";
import { useWorkspace } from "@/lib/workspace";
import { date, modelName, number, overviewSchema, percent, readable, type Domain, type Monitoring, type Versions, whole } from "@/lib/types";
import { Empty, ErrorBox, Heading, KeyValue, Metric, Panel, Pill, Select, Skeleton } from "../common";

const chartStyle = { background: "var(--surface)", borderColor: "var(--line)", color: "var(--text)" };
export default function MonitoringPage() {
  const stream = useWorkspace(state => state.stream);
  const [domain, setDomain] = useState<Domain>("payment");
  const query = useQuery({ queryKey: ["monitoring", stream, domain], queryFn: ({ signal }) =>
    api<Monitoring>("v1/console/monitoring", { stream, domain }, undefined, signal), refetchInterval: 15000 });
  const outcomes = useQuery({ queryKey: ["outcomes", stream, domain], queryFn: ({ signal }) =>
    api("v1/console/overview", { stream, domain }, overviewSchema, signal), refetchInterval: 15000 });
  const versions = useQuery({ queryKey: ["versions"], queryFn: ({ signal }) => api<Versions>("v1/models/versions", {}, undefined, signal) });
  const data = query.data;
  const summary = outcomes.data;
  const alerts = data && data.current_rows >= 30 ? data.features.filter(feature => (feature.standardized_shift ?? 0) >= 1) : [];
  const performance = summary?.timeline.filter(point => point.labeled > 0).map(point => ({
    time: date(point.time), precision: point.true_positives == null ? null :
      point.true_positives + (point.false_positives ?? 0) ? point.true_positives / (point.true_positives + (point.false_positives ?? 0)) : null,
    recall: point.positives && point.true_positives != null ? point.true_positives / point.positives : null,
  })) ?? [];
  return <>
    <Heading title="Drift Monitoring" description="Monitor stored inputs, serving scores, and observed outcomes by stream."
      actions={<Select label="Monitoring domain" value={domain} onChange={value => setDomain(value as Domain)}
        options={[{ value: "payment", label: "Debit card" }, { value: "crypto", label: "Cryptocurrency" }]}/>}/>
    <div className="stack">
      {query.isPending && <Skeleton/>}{query.error && <ErrorBox error={query.error} retry={() => void query.refetch()}/>}
      {data && <>
        <div className="metric-grid">
          <Metric label="Current sample" value={whole(data.current_rows)} detail="Latest 500 active-model scores" icon={<ScanLine size={16}/>}/>
          <Metric label="Prior sample" value={whole(data.previous_rows)} detail="Up to 500 earlier scores" icon={<Activity size={16}/>} tone="blue"/>
          <Metric label="P95 decision latency" value={data.p95_ms == null ? "—" : number(data.p95_ms) + " ms"} icon={<Gauge size={16}/>} tone="green"/>
          <Metric label="Input shift signals" value={data.current_rows >= 30 ? whole(alerts.length) : "—"}
            detail="At least 30 current events required" icon={<TriangleAlert size={16}/>} tone="amber"/>
        </div>
        <div className="section-grid equal">
          <Panel title="Prediction distribution" subtitle="Risk score counts for current and prior active-model samples">
            {data.current_rows ? <div className="chart" role="img" aria-label="Recent risk score distribution"><ResponsiveContainer>
              <BarChart data={data.histogram}><CartesianGrid stroke="var(--graph-line)" vertical={false}/>
                <XAxis dataKey="range" tick={{ fill: "var(--muted)", fontSize: 10 }}/><YAxis width={38} tick={{ fill: "var(--muted)", fontSize: 10 }}/>
                <Tooltip contentStyle={chartStyle}/><Bar dataKey="current" name="Current" fill="#6d5fe8" isAnimationActive={false}/>
                {data.previous_rows > 0 && <Bar dataKey="previous" name="Previous" fill="#aab3d5" isAnimationActive={false}/>}
              </BarChart></ResponsiveContainer></div> : <Empty title="No scores from the active model"/>}
            {!data.previous_rows && <div className="panel-body muted text-small">A prior window is available after 500 scores.</div>}
          </Panel>
          <Panel title="Model performance over time" subtitle={stream === "live" ? "Latest analyst outcomes" : "Simulator ground truth"}>
            {outcomes.error && <div className="panel-body"><ErrorBox error={outcomes.error}/></div>}
            {performance.length ? <div className="chart" role="img" aria-label="Observed decision precision and recall over time"><ResponsiveContainer>
              <LineChart data={performance}><CartesianGrid stroke="var(--graph-line)" vertical={false}/>
                <XAxis dataKey="time" tick={{ fill: "var(--muted)", fontSize: 9 }} minTickGap={20}/><YAxis domain={[0, 1]} width={43}
                  tickFormatter={value => percent(Number(value), 0)} tick={{ fill: "var(--muted)", fontSize: 9 }}/>
                <Tooltip contentStyle={chartStyle}/><Line dataKey="precision" stroke="#6d5fe8" strokeWidth={2} isAnimationActive={false}/>
                <Line dataKey="recall" stroke="#18a080" strokeWidth={2} isAnimationActive={false}/>
              </LineChart></ResponsiveContainer></div> : <Empty title="Labeled outcomes are unavailable"/>}
          </Panel>
        </div>
        <Panel title="Feature distribution and missingness" subtitle="Current scores compared with reference inputs saved in the active serving bundle">
          {data.features.length ? <div className="table-scroll"><table><thead><tr><th>Feature</th><th>Reference mean</th>
            <th>Observed mean</th><th>Shift in reference SDs</th><th>Missing ratio</th><th>Monitor</th></tr></thead>
            <tbody>{data.features.map(feature => <tr key={feature.feature}><td>{readable(feature.feature)}</td>
              <td>{number(feature.baseline_mean)}</td><td>{number(feature.current_mean)}</td><td>{number(feature.standardized_shift)}</td>
              <td>{percent(feature.missing_rate)}</td><td>{alerts.includes(feature) ? <Pill tone="warning">Review shift</Pill> : "—"}</td></tr>)}</tbody>
          </table></div> : <Empty title="Feature observations are unavailable"/>}
        </Panel>
      </>}
      <Panel title="Serving versions and training history" subtitle="Active serving manifests and saved local model versions">
        <div className="panel-body">
          {versions.error && <ErrorBox error={versions.error}/>}
          {versions.data?.active.filter(active => active.domain === domain).map(active => <KeyValue key={active.version}
            label={modelName(active.model)} value={<span className="code">{active.version}</span>}/>)}
          {versions.data?.available[domain]?.map(version => <KeyValue key={version} label="Saved model version"
            value={<span className="code">{version}</span>}/>)}
          <p className="text-small muted gap-above">Retraining timestamps and job events are unavailable through the serving API.</p>
        </div>
      </Panel>
    </div>
  </>;
}
