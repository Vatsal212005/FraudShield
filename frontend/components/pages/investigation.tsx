"use client";

import Link from "next/link";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, Clock3, Fingerprint, ScanLine } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, send } from "@/lib/api";
import { useScopedStream } from "@/lib/use-scope";
import { useWorkspace } from "@/lib/workspace";
import { date, dateOnly, detailSchema, modelName, money, number, percent, readable, recordsSchema, typeNames,
  type CaseStatus, type Explanation, type Feedback, type Investigation, type Note } from "@/lib/types";
import { DecisionPill, Empty, ErrorBox, Heading, KeyValue, Metric, Panel, Pill, Select, Skeleton } from "../common";
import { Button } from "../ui/button";

const statuses: { value: CaseStatus; label: string }[] = [
  { value: "open", label: "Open" }, { value: "investigating", label: "Requires investigation" },
  { value: "escalated", label: "Escalated" }, { value: "closed", label: "Closed" },
];
export default function InvestigationPage({ id }: { id: string }) {
  const stream = useScopedStream();
  const actor = useWorkspace(state => state.analyst);
  const client = useQueryClient();
  const path = "v1/transactions/" + encodeURIComponent(id);
  const notesPath = "v1/console/transactions/" + encodeURIComponent(id) + "/notes";
  const detail = useQuery({ queryKey: ["detail", stream, id], queryFn: ({ signal }) => api(path, { stream }, detailSchema, signal) });
  const explanation = useQuery({ queryKey: ["explanation", stream, id], queryFn: ({ signal }) =>
    api<Explanation>(path + "/explanation", { stream }, undefined, signal), enabled: !!detail.data, retry: false });
  const history = useQuery({ queryKey: ["feedback", stream, id], queryFn: ({ signal }) =>
    api<Feedback[]>(path + "/feedback", { stream }, undefined, signal), enabled: !!detail.data });
  const notes = useQuery({ queryKey: ["notes", stream, id], queryFn: ({ signal }) =>
    api<Note[]>(notesPath, { stream }, undefined, signal), enabled: !!detail.data });
  const cases = useQuery({ queryKey: ["cases", stream, id], queryFn: ({ signal }) =>
    api<Investigation[]>("v1/cases", { stream, transaction_id: id }, undefined, signal) });
  const related = useQuery({ queryKey: ["related", stream, detail.data?.event.account_id], queryFn: ({ signal }) =>
    api("v1/console/records", { stream, account: detail.data?.event.account_id, limit: 15 }, recordsSchema, signal), enabled: !!detail.data });
  const [message, setMessage] = useState("");
  const [outcome, setOutcome] = useState("confirmed_fraud");
  const [featuresOpen, setFeaturesOpen] = useState(false);
  const mutation = useMutation({
    mutationFn: ({ url, body, method }: { url: string; body: unknown; method?: string }) => send(url, body, method, { stream }),
    onSuccess: (_, variables) => {
      if (variables.url === notesPath) setMessage("");
      toast.success("Investigation updated");
      for (const prefix of ["notes", "cases", "feedback", "overview"]) void client.invalidateQueries({ queryKey: [prefix, stream] });
    },
    onError: error => toast.error(error.message),
  });
  const data = detail.data;
  const item = cases.data?.[0];
  const recent = related.data?.items ?? [];
  const velocity = recent.toReversed().map(row => {
    const time = Date.parse(row.event.occurred_at);
    return { time: date(row.event.occurred_at), count: recent.filter(prior => {
      const age = time - Date.parse(prior.event.occurred_at);
      return age > 0 && age <= 3600000;
    }).length };
  });
  return <>
    <Heading title="Transaction investigation" description={id} actions={<Button asChild><Link href="/transactions"><ArrowLeft size={15}/> Transactions</Link></Button>}/>
    {detail.isPending && <Skeleton count={4}/>}
    {detail.error && <ErrorBox error={detail.error} retry={() => void detail.refetch()}/>}
    {data && <div className="stack">
      <div className="metric-grid">
        <Metric label="Risk score" value={data.prediction.risk_score + "/100"} detail={percent(data.prediction.risk_probability) + " calibrated probability"}
          icon={<ScanLine size={16}/>}/>
        <Metric label="Decision" value={<DecisionPill value={data.prediction.decision}/>} detail="Persisted inference decision" tone="amber"/>
        <Metric label="Amount" value={money(data.event.amount_usd)} detail={typeNames[data.event.transaction_type]} tone="blue"/>
        <Metric label="Decision latency" value={number(data.prediction.decision_latency_ms) + " ms"} detail={modelName(data.prediction.model_name)}
          icon={<Clock3 size={16}/>} tone="green"/>
      </div>
      <div className="section-grid">
        <Panel title="SHAP explanation" subtitle={"Model contribution scale: " + (explanation.data ? readable(explanation.data.output_scale) : "loading")}>
          {explanation.isPending && <Skeleton/>}{explanation.error && <div className="panel-body"><ErrorBox error={explanation.error}/></div>}
          {explanation.data && <>
            <div className="chart tall" role="img" aria-label="Largest signed SHAP contributions">
              <ResponsiveContainer><BarChart layout="vertical" data={explanation.data.contributions.slice(0, 9).map(item => ({
                ...item, name: readable(item.feature) }))} margin={{ top: 6, left: 5, right: 15, bottom: 4 }}>
                <CartesianGrid stroke="var(--graph-line)" horizontal={false}/><XAxis type="number" tick={{ fill: "var(--muted)", fontSize: 10 }}/>
                <YAxis dataKey="name" type="category" width={142} tick={{ fill: "var(--muted)", fontSize: 10 }} axisLine={false} tickLine={false}/>
                <Tooltip contentStyle={{ background: "var(--surface)", color: "var(--text)", borderColor: "var(--line)" }}/>
                <Bar dataKey="shap_value" name="SHAP contribution" isAnimationActive={false}>{explanation.data.contributions
                  .slice(0, 9).map(row => <Cell key={row.feature} fill={row.shap_value > 0 ? "#dc6b87" : "#6b59df"}/>)}</Bar>
              </BarChart></ResponsiveContainer></div>
            <div className="panel-body">Base value <strong>{number(explanation.data.base_value)}</strong></div>
          </>}
        </Panel>
        <Panel title="Event and model" subtitle="Tokenized transaction metadata">
          <div className="panel-body">
            <KeyValue label="Account" value={<Link className="text-link" href={`/accounts/${data.event.account_id}?stream=${stream}`}>{data.event.account_id}</Link>}/>
            <KeyValue label="Occurred (UTC)" value={date(data.event.occurred_at)}/>
            <KeyValue label="Account opened" value={dateOnly(data.event.account_opened_at)}/>
            <KeyValue label="Device / location" value={data.event.device_id + " / " + (data.event.country ?? "—")}/>
            <KeyValue label="Merchant" value={data.event.merchant_id}/>
            {data.event.wallet_id && <KeyValue label="Wallet" value={<Link className="text-link" href={`/network/${data.event.wallet_id}?stream=${stream}`}>{data.event.wallet_id}</Link>}/>}
            <KeyValue label="Model version" value={<span className="code">{data.prediction.model_version}</span>}/>
            <KeyValue label="Policy version" value={<span className="code">{data.prediction.policy_version}</span>}/>
            <KeyValue label="Ground truth" value={data.prediction.simulation_label == null ? "No simulator label" :
              <Pill tone="violet">{data.prediction.simulation_label === 1 ? "Simulated fraud" : "Simulated legitimate"}</Pill>}/>
          </div>
        </Panel>
      </div>
      <div className="section-grid equal">
        <Panel title="Risk indicators and velocity" subtitle="Feature values available at decision time">
          <div className="panel-body">
            <div className="group-line">{data.prediction.indicators.length ? data.prediction.indicators.map(item =>
              <Pill key={item} tone="warning">{item}</Pill>) : <Pill>No rule indicators</Pill>}</div>
            {Object.entries(data.sql_velocity).map(([name, value]) => <KeyValue key={name} label={readable(name)} value={value}/>)}
            <Button className="gap-above" size="sm" onClick={() => setFeaturesOpen(value => !value)}><Fingerprint size={14}/>
              {featuresOpen ? "Hide inference features" : "Show inference features"}</Button>
            {featuresOpen && Object.entries(data.point_in_time_features).map(([name, value]) =>
              <KeyValue key={name} label={readable(name)} value={number(value)}/>)}
          </div>
        </Panel>
        <Panel title="Analyst review" subtitle="Case status and analyst labels are persisted separately from scoring">
          <div className="panel-body stack">
            {cases.error && <ErrorBox error={cases.error}/>}
            {item ? <Select label="Case status" value={item.status} onChange={value => mutation.mutate({
              url: "v1/cases/" + item.case_id, method: "PATCH", body: { status: value, actor },
            })} options={statuses}/> :
              <Button disabled={mutation.isPending || cases.isPending} onClick={() => mutation.mutate({
                url: "v1/cases", body: { transaction_id: id, stream, reason: "analyst_referral" },
              })}>Open investigation case</Button>}
            <form className="group-line" onSubmit={event => { event.preventDefault(); mutation.mutate({
              url: "v1/feedback", body: { transaction_id: id, stream, outcome, analyst_id: actor },
            }); }}>
              <Select label="Analyst outcome" value={outcome} onChange={setOutcome} options={[
                { value: "confirmed_fraud", label: "Confirmed fraud" }, { value: "legitimate", label: "Legitimate" },
                { value: "inconclusive", label: "Inconclusive" },
                ...(data.prediction.domain === "crypto" ? [{ value: "confirmed_illicit", label: "Confirmed illicit" }] : []),
              ]}/><Button variant="primary" type="submit" disabled={mutation.isPending}>Save feedback</Button>
            </form>
            {history.data?.map(entry => <div key={entry.feedback_id} className="list-item">
              <Pill tone="blue">Analyst feedback</Pill> <strong>{readable(entry.outcome)}</strong><p>{entry.analyst_id} · {date(entry.recorded_at)}</p>
            </div>)}
            {history.error && <ErrorBox error={history.error}/>}
          </div>
        </Panel>
      </div>
      <div className="section-grid equal">
        <Panel title="Related account activity" subtitle="Recent transactions and devices for this account">
          {velocity.length > 1 && <div className="chart small" role="img" aria-label="Trailing one-hour activity in recent visible transactions">
            <ResponsiveContainer><BarChart data={velocity}><CartesianGrid stroke="var(--graph-line)" vertical={false}/>
              <XAxis dataKey="time" minTickGap={27} tick={{ fill: "var(--muted)", fontSize: 9 }}/>
              <YAxis allowDecimals={false} width={28} tick={{ fill: "var(--muted)", fontSize: 9 }}/><Tooltip/>
              <Bar dataKey="count" name="Prior hour, visible records" fill="#7360e6" isAnimationActive={false}/>
            </BarChart></ResponsiveContainer></div>}
          <div className="panel-body">{related.isPending && <Skeleton/>}{related.error && <ErrorBox error={related.error}/>}
          {related.data?.items.filter(row => row.event.transaction_id !== id).map(row =>
            <KeyValue key={row.prediction.seq} label={<Link className="text-link" href={`/transactions/${row.event.transaction_id}?stream=${stream}`}>
              {row.event.transaction_id}</Link>} value={`${row.event.device_id} · ${money(row.event.amount_usd)}`}/>)}
          {related.data && related.data.total < 2 && <Empty title="No related transactions"/>}</div>
        </Panel>
        <Panel title="Investigation history" subtitle="Append-only case changes and analyst notes">
          <div className="panel-body stack"><form onSubmit={event => { event.preventDefault(); mutation.mutate({
            url: notesPath, body: { message: message.trim(), actor },
          }); }}>
            <label className="form-field">Analyst note<textarea required maxLength={2000} value={message}
              onChange={event => setMessage(event.target.value)} placeholder="Record an observation or follow-up"/></label>
            <Button className="gap-above" type="submit" disabled={mutation.isPending || !message.trim()}>Add note</Button>
          </form>
          {notes.error && <ErrorBox error={notes.error}/>}
          {notes.data?.map(note => <div className="list-item" key={note.note_id}><strong>{note.actor}</strong>
            <span className="muted"> · {date(note.recorded_at)}</span><p>{note.message}</p></div>)}
          {notes.data?.length === 0 && <p className="muted">No notes recorded.</p>}</div>
        </Panel>
      </div>
    </div>}
  </>;
}
