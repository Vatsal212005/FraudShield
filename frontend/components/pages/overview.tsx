"use client";

import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { Activity, ArrowDownToLine, BadgeCheck, BellRing, CalendarDays, CheckCheck, CircleAlert, FlaskConical,
  Gauge, Landmark, LockKeyhole, ShieldAlert, Wallet } from "lucide-react";
import { useState } from "react";
import { Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, service } from "@/lib/api";
import { useWorkspace } from "@/lib/workspace";
import { date, decisionNames, domainNames, modelName, money, number, overviewSchema, percent, typeNames, type Versions, whole } from "@/lib/types";
import { Button } from "../ui/button";
import { DecisionPill, Empty, ErrorBox, Forward, Heading, KeyValue, Metric, Panel, Pill, Select, Skeleton } from "../common";

const DECISIONS = [
  { key: "approve", color: "#6757e6" }, { key: "manual_review", color: "#eda84f" }, { key: "block", color: "#e26483" },
] as const;
const tooltip = { background: "var(--surface)", border: "1px solid var(--line)", borderRadius: 6, color: "var(--text)", fontSize: 11 };
const axisTime = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", hour: "numeric", timeZone: "UTC" });
export default function Overview() {
  const stream = useWorkspace(state => state.stream);
  const [domain, setDomain] = useState("");
  const [range, setRange] = useState("");
  const [rangeStart, setRangeStart] = useState<string>();
  const [customStart, setCustomStart] = useState("");
  const [customEnd, setCustomEnd] = useState("");
  const [series, setSeries] = useState<"volume" | "alerts">("volume");
  const start = range === "custom" ? (customStart ? customStart + "T00:00:00Z" : undefined) :
    rangeStart;
  const end = range === "custom" && customEnd ? new Date(Date.parse(customEnd) + 86400000).toISOString() : undefined;
  const query = useQuery({ queryKey: ["overview", stream, domain, start, end],
    queryFn: ({ signal }) => api("v1/console/overview", { stream, domain, start, end }, overviewSchema, signal), refetchInterval: 15000 });
  const versions = useQuery({ queryKey: ["versions"], queryFn: ({ signal }) => api<Versions>("v1/models/versions", {}, undefined, signal) });
  const data = query.data;
  const replay = stream !== "live";
  const decisionData = DECISIONS.map(item => ({ ...item, name: decisionNames[item.key], value: data?.decisions[item.key] ?? 0 }));
  const alerts = (data?.decisions.manual_review ?? 0) + (data?.decisions.block ?? 0);
  return <>
    <Heading title="Risk Overview" description="Track transaction risk, review queues, and model health."
      actions={<><Select compact label="Payment domain" value={domain} onChange={setDomain}
        options={[{ value: "", label: "All payment types" }, { value: "payment", label: "Debit card" }, { value: "crypto", label: "Cryptocurrency" }]}/>
      <Select compact label="Overview date range" value={range} onChange={value => {
        setRange(value);
        setRangeStart(value && value !== "custom" ? new Date(Date.now() - Number(value) * 86400000).toISOString() : undefined);
      }}
        options={[{ value: "", label: "All available dates" }, { value: "1", label: "Last 24 hours" },
          { value: "7", label: "Last 7 days" }, { value: "30", label: "Last 30 days" }, { value: "custom", label: "Custom dates" }]}/>
      <Button asChild variant="primary"><Link href="/simulator"><FlaskConical size={15}/> Run simulator</Link></Button></>}/>
    <div className="stack">
      {range === "custom" && <div className="group-line"><CalendarDays size={16}/><label className="form-field">From (UTC)
        <input type="date" value={customStart} onChange={event => setCustomStart(event.target.value)}/></label>
        <label className="form-field">Through (UTC)<input type="date" value={customEnd} onChange={event => setCustomEnd(event.target.value)}/></label></div>}
      <div className="dashboard-banner"><span><ShieldAlert size={15}/><strong>{replay ? "Synthetic replay" : "Live scoring"}</strong>
        <span>{replay ? "Saved serving models · simulator ground truth" : "Synthetic-trained serving models · analyst feedback"}</span></span>
        <Link className="mark" href="/models">Public benchmarks <Forward><span className="sr-only">Open Model Performance</span></Forward></Link></div>
      {query.isPending && <Skeleton count={4}/>}
      {query.error && <ErrorBox error={query.error} retry={() => void query.refetch()}/>}
      {data && <>
        <div className="metric-grid five">
          <Metric label="Transactions processed" value={whole(data.total)} detail="Selected stream and date range" icon={<Activity size={17}/>}/>
          <Metric label="Approved" value={whole(data.decisions.approve)} detail={`${percent(data.total ? data.decisions.approve / data.total : null)} of transactions`}
            icon={<CheckCheck size={18}/>} tone="green"/>
          <Metric label="Flagged transactions" value={whole(alerts)} detail={`${whole(data.decisions.manual_review)} sent to review`} icon={<BellRing size={17}/>} tone="amber"/>
          <Metric label="Blocked" value={whole(data.decisions.block)} detail={`${percent(data.total ? data.decisions.block / data.total : null)} of transactions`}
            icon={<LockKeyhole size={16}/>} tone="red"/>
          <Metric label="P95 decision latency" value={data.p95_ms == null ? "—" : <>{number(data.p95_ms)} <span className="text-small muted">ms</span></>}
            detail="Backend decision time" icon={<Gauge size={17}/>} tone="blue"/>
        </div>
        <div className="section-grid">
          <Panel title={series === "volume" ? "Transaction activity" : "Fraud alerts over time"} subtitle="Event time in UTC"
            action={<div className="group-line"><Button size="sm" variant={series === "volume" ? "primary" : "outline"} onClick={() => setSeries("volume")}>Volume</Button>
            <Button size="sm" variant={series === "alerts" ? "primary" : "outline"} onClick={() => setSeries("alerts")}>Alerts</Button></div>}>
            {data.timeline.length ? <><div className="chart tall" role="img" aria-label={series === "volume" ? "Transactions and alerts over time" : "Fraud alerts over time"}>
              <ResponsiveContainer><AreaChart data={data.timeline} margin={{ top: 14, right: 14, bottom: 2, left: 0 }}>
                <defs><linearGradient id="transaction-area" x1="0" x2="0" y1="0" y2="1">
                  <stop offset="0%" stopColor="#7563ed" stopOpacity={0.22}/><stop offset="100%" stopColor="#7563ed" stopOpacity={0.015}/>
                </linearGradient></defs>
                <CartesianGrid stroke="var(--graph-line)" vertical={false} strokeDasharray="3 4"/>
                <XAxis dataKey="time" tickFormatter={value => axisTime.format(new Date(String(value)))} tick={{ fill: "var(--muted)", fontSize: 10 }}
                  axisLine={false} tickLine={false} minTickGap={23}/>
                <YAxis tick={{ fill: "var(--muted)", fontSize: 10 }} axisLine={false} tickLine={false} allowDecimals={false} width={36}/>
                <Tooltip contentStyle={tooltip} labelFormatter={value => date(String(value))}/>
                {series === "volume" && <Area dataKey="total" name="Transactions" type="monotone" stroke="#6c57e8"
                  strokeWidth={2.4} fill="url(#transaction-area)" isAnimationActive={false}/>}
                <Area dataKey="alerts" name="Fraud alerts" type="monotone" stroke="#de6685" fill="#de66851c"
                  strokeWidth={1.8} isAnimationActive={false}/>
              </AreaChart></ResponsiveContainer></div>
              <div className="panel-body chart-legend">{series === "volume" && <span><i className="legend-dot"/>Transactions</span>}
                <span><i className="legend-dot" style={{ background: "#de6685" }}/>Fraud alerts</span></div></> :
              <Empty title="No transaction activity" text="Adjust the filters, select an existing replay, or run the simulator to generate scored events.">
                <Button asChild size="sm"><Link href="/simulator">Open simulator</Link></Button></Empty>}
          </Panel>
          <Panel title="Decision distribution" subtitle="Outcomes for the selected transaction set">
            {data.total ? <div className="donut-wrap" role="img" aria-label={decisionData.map(item => item.name + " " + item.value).join(", ")}>
              <ResponsiveContainer><PieChart><Pie data={decisionData} dataKey="value" innerRadius={54} outerRadius={73}
                paddingAngle={3} stroke="none" isAnimationActive={false}>{decisionData.map(item => <Cell key={item.name} fill={item.color}/>)}</Pie>
                <Tooltip contentStyle={tooltip}/></PieChart></ResponsiveContainer>
              <div className="donut-label"><strong>{whole(data.total)}</strong><span>Total transactions</span></div></div> :
              <Empty title="No decisions in this period"/>}
            <div className="decision-rows">{decisionData.map(item => <div className="decision-row" key={item.key}>
              <span><i className="legend-dot" style={{ background: item.color }}/>{item.name}</span><b>{whole(item.value)}</b>
              <small>{percent(data.total ? item.value / data.total : null)}</small></div>)}</div>
          </Panel>
        </div>
        <div className="section-grid">
          <Panel title="Recent fraud alerts" subtitle="Manual-review and blocked transactions in this view"
            action={<Button asChild variant="ghost" size="sm"><Link href="/alerts"><Forward>View all alerts</Forward></Link></Button>}>
            {data.alerts.length ? <div className="table-scroll"><table><thead><tr>
              <th>Transaction</th><th>Type</th><th>Amount</th><th>Risk score</th><th>Decision</th>
            </tr></thead><tbody>{data.alerts.map(({ event, prediction }) => <tr key={prediction.seq}>
              <td><Link href={`/transactions/${event.transaction_id}?stream=${stream}`}>{event.transaction_id}</Link></td>
              <td>{typeNames[event.transaction_type]}</td><td>{money(event.amount_usd)}</td>
              <td><span className="row-risk">{prediction.risk_score}/100</span></td><td><DecisionPill value={prediction.decision}/></td>
            </tr>)}</tbody></table></div> : <Empty title="No alerts in this view"/>}
          </Panel>
          <Panel title="Highest-risk accounts" subtitle="Accounts ranked by their highest flagged score">
            <div className="panel-body">{data.accounts.length ? data.accounts.map(item => <KeyValue key={item.account_id}
              label={<Link className="text-link" href={`/accounts/${item.account_id}?stream=${stream}`}>{item.account_id}</Link>}
              value={<><span className="row-risk">{item.risk}/100</span> <span className="muted">· {item.alert_count} alerts</span></>}/>
            ) : <Empty title="No flagged accounts"/>}</div>
          </Panel>
        </div>
        <div className="metric-grid">
          <Metric label="Suspected amount" value={money(data.suspected_amount)} detail="Amount of flagged transactions" icon={<Wallet size={17}/>} tone="amber"/>
          <Metric label="Confirmed fraudulent amount" value={money(data.confirmed_amount)} detail="Latest analyst feedback only" icon={<BadgeCheck size={17}/>} tone="green"/>
          <Metric label={replay ? "Simulated fraud prevalence" : "Confirmed fraud rate"} value={percent(data.confirmed_rate)}
            detail={`${whole(data.labeled)} labeled rows · ${replay ? "simulator truth" : "analyst outcomes"}`} icon={<CircleAlert size={17}/>} tone="red"/>
          <Metric label="Open investigations" value={whole(data.open_cases)} detail="Cases in the current view" icon={<Landmark size={17}/>} tone="blue"/>
        </div>
        <div className="section-grid equal">
          <Panel title="Risk score distribution" subtitle="Number of transactions by risk score band">
            <div className="chart small" role="img" aria-label="Risk score histogram"><ResponsiveContainer>
              <BarChart data={data.histogram} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                <CartesianGrid stroke="var(--graph-line)" vertical={false}/><XAxis dataKey="range" tick={{ fontSize: 9, fill: "var(--muted)" }} axisLine={false} tickLine={false}/>
                <YAxis width={32} allowDecimals={false} tick={{ fontSize: 9, fill: "var(--muted)" }} axisLine={false} tickLine={false}/>
                <Tooltip contentStyle={tooltip}/><Bar dataKey="count" name="Transactions" fill="#7766ec" radius={[3,3,0,0]} isAnimationActive={false}/>
              </BarChart></ResponsiveContainer></div>
          </Panel>
          <Panel title="Model health" subtitle={replay ? "Decision metrics on simulator labels" : "Decision metrics on latest analyst labels"}>
            <div className="panel-body">
              <KeyValue label="Precision / recall / false-positive rate" value={`${percent(data.precision)} / ${percent(data.recall)} / ${percent(data.fpr)}`}/>
              <KeyValue label="Debit card / crypto transactions" value={`${whole(data.domains.payment)} / ${whole(data.domains.crypto)}`}/>
              {versions.data?.active.map(active => <KeyValue key={active.domain} label={domainNames[active.domain]}
                value={<><Pill tone="success">Loaded</Pill> {modelName(active.model)}</>}/>)}
              {versions.error && <ErrorBox error={versions.error}/>}
              <Button className="gap-above" asChild size="sm"><a href={service("v1/console/export", { stream, domain, start, end })} download>
                <ArrowDownToLine size={14}/> Export transactions</a></Button>
            </div>
          </Panel>
        </div>
      </>}
    </div>
  </>;
}
