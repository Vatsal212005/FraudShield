"use client";
import { useQuery } from "@tanstack/react-query";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { Search } from "lucide-react";
import { useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "@/lib/api";
import { useScopedStream } from "@/lib/use-scope";
import { date, dateOnly, money, readable, recordsSchema, type Investigation, type Profile, whole } from "@/lib/types";
import { DecisionPill, Empty, ErrorBox, Heading, KeyValue, Metric, Panel, Skeleton } from "../common";
import { Button } from "../ui/button";

export default function Profiles({ id }: { id?: string }) {
  const stream = useScopedStream();
  const router = useRouter();
  const [search, setSearch] = useState("");
  const [query, setQuery] = useState("");
  const context = useQuery({ queryKey: ["account", stream, id], queryFn: ({ signal }) =>
    api<Profile>("v1/accounts/" + id + "/risk", { stream }, undefined, signal), enabled: !!id });
  const rows = useQuery({ queryKey: ["account-records", stream, id, query], queryFn: ({ signal }) =>
    api("v1/console/records", { stream, limit: id ? 60 : 30, account: id, search: id ? undefined : query }, recordsSchema, signal) });
  const investigations = useQuery({ queryKey: ["account-cases", stream, id], queryFn: ({ signal }) =>
    api<Investigation[]>("v1/cases", { stream, account_id: id, limit: 20 }, undefined, signal), enabled: !!id });
  const entries = rows.data?.items ?? [];
  const current = entries[0];
  const past = entries.slice(1);
  const previousMean = past.length ? past.reduce((total, row) => total + row.event.amount_usd, 0) / past.length : null;
  const devices = Array.from(new Set(entries.map(row => row.event.device_id)));
  const countries = Array.from(new Set(entries.map(row => row.event.country).filter(Boolean)));
  const previouslyUsed = past.some(row => row.event.device_id === current?.event.device_id);
  const alerts = context.data ? (context.data.decisions.manual_review ?? 0) + (context.data.decisions.block ?? 0) : null;
  return <>
    <Heading title="Account Risk Profiles" description={id ? "Transaction behavior and decision history for " + id : "Find tokenized accounts and inspect their recent risk activity."}
      actions={<form className="group-line" onSubmit={event => { event.preventDefault(); if (id && search.trim()) router.push(
        `/accounts/${encodeURIComponent(search.trim())}?stream=${stream}`); else setQuery(search.trim()); }}>
        <input aria-label="Search accounts" placeholder="Account or transaction ID" value={search} onChange={event => setSearch(event.target.value)}/>
        <Button variant="primary" type="submit"><Search size={14}/> Search</Button>
      </form>}/>
    {context.error && <ErrorBox error={context.error}/>}
    {rows.error && <ErrorBox error={rows.error}/>}
    {rows.isPending && <Skeleton/>}
    {!id && <Panel title="Accounts with recent activity"><div className="panel-body">
      {Array.from(new Set(entries.map(row => row.event.account_id))).map(account => <KeyValue key={account} label="Account"
        value={<Link className="text-link" href={`/accounts/${account}?stream=${stream}`}>{account}</Link>}/>)}
      {rows.isSuccess && !entries.length && <Empty title="No accounts match this view"/>}</div></Panel>}
    {id && context.data && <div className="stack">
      <div className="metric-grid">
        <Metric label="All account transactions" value={whole(context.data.event_count)}/>
        <Metric label="Account alerts" value={whole(alerts)} tone="amber"/>
        <Metric label="Latest risk" value={context.data.latest_related_prediction.risk_score + "/100"} tone="violet"/>
        <Metric label="Account age at last event" value={current ? Math.floor((Date.parse(current.event.occurred_at) -
          Date.parse(current.event.account_opened_at)) / 86400000) + " days" : "—"} tone="blue"/>
      </div>
      <div className="section-grid">
        <Panel title="Spending history" subtitle="Latest 60 account transactions, ordered by scoring time">
          {entries.length ? <div className="chart" role="img" aria-label="Account spending history"><ResponsiveContainer>
            <LineChart data={entries.toReversed().map(row => ({ time: date(row.event.occurred_at), amount: row.event.amount_usd }))}>
              <CartesianGrid stroke="var(--graph-line)" vertical={false}/><XAxis dataKey="time" tick={{ fontSize: 10, fill: "var(--muted)" }}/>
              <YAxis width={42} tick={{ fontSize: 10, fill: "var(--muted)" }}/><Tooltip/><Line type="monotone" dataKey="amount" name="Amount USD"
                stroke="#6b59df" strokeWidth={2} isAnimationActive={false}/></LineChart></ResponsiveContainer></div> : <Empty title="No spending history"/>}
        </Panel>
        <Panel title="Behavior comparison" subtitle="Recent account history"><div className="panel-body">
          <KeyValue label="Opened" value={current ? dateOnly(current.event.account_opened_at) : null}/>
          <KeyValue label="Latest / previous mean amount" value={`${money(current?.event.amount_usd)} / ${money(previousMean)}`}/>
          <KeyValue label="Device status" value={past.length ? previouslyUsed ? "Seen in recent history" : "Unfamiliar in recent history" : "Insufficient history"}/>
          <KeyValue label="Recent devices" value={devices.join(", ")}/>
          <KeyValue label="Recorded countries" value={countries.join(", ")}/>
          <KeyValue label="Last 24h before latest event" value={current && entries.filter(row => Date.parse(current.event.occurred_at) -
            Date.parse(row.event.occurred_at) > 0 && Date.parse(current.event.occurred_at) - Date.parse(row.event.occurred_at) <= 86400000).length}/>
        </div></Panel>
      </div>
      <Panel title="Account investigation history" subtitle="Most recent cases linked to this account"><div className="panel-body">
        {investigations.error && <ErrorBox error={investigations.error}/>}
        {investigations.isPending && <Skeleton/>}
        {investigations.data?.map(item => <KeyValue key={item.case_id}
          label={<Link className="text-link" href={`/transactions/${item.transaction_id}?stream=${stream}`}>{item.transaction_id}</Link>}
          value={`${readable(item.status)} · ${date(item.updated_at)}`}/>)}
        {investigations.data?.length === 0 && <Empty title="No investigations recorded for this account"/>}
      </div></Panel>
      <Panel title="Account transactions"><div className="table-scroll"><table><thead><tr><th>Transaction</th><th>Time (UTC)</th>
        <th>Amount</th><th>Device</th><th>Risk</th><th>Decision</th></tr></thead><tbody>{entries.map(row => <tr key={row.prediction.seq}>
          <td><Link href={`/transactions/${row.event.transaction_id}?stream=${stream}`}>{row.event.transaction_id}</Link></td>
          <td>{date(row.event.occurred_at)}</td><td>{money(row.event.amount_usd)}</td><td>{row.event.device_id}</td>
          <td>{row.prediction.risk_score}/100</td><td><DecisionPill value={row.prediction.decision}/></td>
        </tr>)}</tbody></table></div></Panel>
    </div>}
  </>;
}
