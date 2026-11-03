"use client";

import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { flexRender, getCoreRowModel, useReactTable, type ColumnDef, type SortingState } from "@tanstack/react-table";
import { ArrowDown, ArrowUp, ArrowUpDown, ChevronLeft, ChevronRight, Download, Pause, Play, Search } from "lucide-react";
import { useDeferredValue, useMemo, useState } from "react";
import { api, service } from "@/lib/api";
import { useTransactionsStream } from "@/lib/stream";
import { useWorkspace } from "@/lib/workspace";
import { date, decisionNames, money, number, recordsSchema, typeNames, type RecordRow, whole } from "@/lib/types";
import { Button } from "../ui/button";
import { DecisionPill, Empty, ErrorBox, Heading, Panel, Pill, Select, Skeleton } from "../common";

const pageSize = 25;
function utc(value: string, nextDay = false) {
  return value ? new Date(Date.parse(value) + (nextDay ? 86400000 : 0)).toISOString() : undefined;
}

export default function Transactions({ alerts = false }: { alerts?: boolean }) {
  const stream = useWorkspace(state => state.stream);
  const [search, setSearch] = useState("");
  const [domain, setDomain] = useState("");
  const [decision, setDecision] = useState("");
  const [risk, setRisk] = useState("");
  const [start, setStart] = useState("");
  const [end, setEnd] = useState("");
  const [page, setPage] = useState(0);
  const [paused, setPaused] = useState(false);
  const [sorting, setSorting] = useState<SortingState>([{ id: "seq", desc: true }]);
  const searchTerm = useDeferredValue(search.trim());
  const sort = sorting[0];
  const filters = { stream, alerts, search: searchTerm, payment_type: domain, decision,
    risk_min: risk, start: utc(start), end: utc(end, true) };
  const params = { ...filters, limit: pageSize, offset: page * pageSize, sort: sort?.id, order: sort?.desc ? "desc" : "asc" };
  const query = useQuery({ queryKey: ["records", stream, params], queryFn: ({ signal }) => api("v1/console/records", params, recordsSchema, signal) });
  const initial = useQuery({ queryKey: ["records-cursor", stream], queryFn: ({ signal }) =>
    api("v1/console/records", { stream, limit: 1 }, recordsSchema, signal), staleTime: Infinity });
  const status = useTransactionsStream(stream, initial.data?.cursor, paused);
  const columns = useMemo<ColumnDef<RecordRow>[]>(() => [
    { id: "seq", accessorFn: row => row.prediction.seq, header: "Transaction", cell: ({ row }) =>
      <Link href={`/transactions/${row.original.event.transaction_id}?stream=${stream}`}>{row.original.event.transaction_id}</Link> },
    { id: "time", accessorFn: row => row.event.occurred_at, header: "Time (UTC)", cell: ({ row }) => date(row.original.event.occurred_at) },
    { id: "account", header: "Account", enableSorting: false, cell: ({ row }) =>
      <Link href={`/accounts/${row.original.event.account_id}?stream=${stream}`}>{row.original.event.account_id}</Link> },
    { id: "type", header: "Payment type", enableSorting: false, cell: ({ row }) => typeNames[row.original.event.transaction_type] },
    { id: "amount", accessorFn: row => row.event.amount_usd, header: "Amount", cell: ({ row }) => money(row.original.event.amount_usd) },
    { id: "risk", accessorFn: row => row.prediction.risk_score, header: "Risk", cell: ({ row }) =>
      <span className={"row-risk" + (row.original.prediction.risk_score >= 70 ? " high" : "")}>{row.original.prediction.risk_score}/100</span> },
    { id: "decision", header: "Decision", enableSorting: false, cell: ({ row }) => <DecisionPill value={row.original.prediction.decision}/> },
    { id: "device", header: "Device", enableSorting: false, cell: ({ row }) => row.original.event.device_id },
    { id: "country", header: "Location", enableSorting: false, cell: ({ row }) => row.original.event.country ?? "—" },
    { id: "model", header: "Model version", enableSorting: false, cell: ({ row }) =>
      <span title={row.original.prediction.model_version} className="code">{row.original.prediction.model_version.slice(0, 8)}</span> },
    { id: "latency", accessorFn: row => row.prediction.decision_latency_ms, header: "Latency", cell: ({ row }) =>
      number(row.original.prediction.decision_latency_ms) + " ms" },
  ], [stream]);
  // TanStack Table holds the render model. The API applies sort and pagination to the full cohort.
  // eslint-disable-next-line react-hooks/incompatible-library
  const table = useReactTable({ data: query.data?.items ?? [], columns, state: { sorting }, manualSorting: true,
    onSortingChange: updater => { setSorting(updater); setPage(0); }, getCoreRowModel: getCoreRowModel(), enableSortingRemoval: false });
  const total = query.data?.total ?? 0;
  function filter(set: (value: string) => void) { return (value: string) => { set(value); setPage(0); }; }
  return <>
    <Heading title={alerts ? "Fraud Alerts" : "Live Transactions"}
      description={alerts ? "Review transactions flagged or blocked by the active risk policy." : "Filter, monitor, and investigate persisted transaction decisions."}
      actions={<><Pill tone={status === "Streaming" ? "success" : "warning"}><span className="pill-dot"/>{status}</Pill>
        <Button onClick={() => setPaused(value => !value)}>{paused ? <Play size={14}/> : <Pause size={14}/>}
          {paused ? "Resume live updates" : "Pause live updates"}</Button>
        <Button variant="primary" asChild><a href={service("v1/console/export", filters)} download><Download size={14}/> Export CSV</a></Button></>}/>
    <Panel>
      <div className="filter-bar">
        <label className="form-field search-field"><span><Search size={12}/> Search records</span>
          <input placeholder="Transaction, account, device, or wallet" value={search} onChange={event => filter(setSearch)(event.target.value)}/></label>
        <Select label="Payment type" value={domain} onChange={filter(setDomain)} options={[{ value: "", label: "All types" }, ...Object.entries(typeNames)
          .map(([value, label]) => ({ value, label }))]}/>
        <Select label="Decision" value={decision} onChange={filter(setDecision)} options={[{ value: "", label: "All decisions" },
          ...Object.entries(decisionNames).filter(([value]) => !alerts || value !== "approve").map(([value, label]) => ({ value, label }))]}/>
        <Select label="Minimum risk" value={risk} onChange={filter(setRisk)} options={[{ value: "", label: "Any score" },
          ...["25", "50", "70", "90"].map(value => ({ value, label: value + "+" }))]}/>
        <label className="form-field">From (UTC)<input value={start} type="date" onChange={event => filter(setStart)(event.target.value)}/></label>
        <label className="form-field">Through (UTC)<input value={end} type="date" onChange={event => filter(setEnd)(event.target.value)}/></label>
      </div>
      {query.isPending && <Skeleton count={5}/>}
      {query.error && <div className="panel-body"><ErrorBox error={query.error} retry={() => void query.refetch()}/></div>}
      {query.data?.items.length ? <div className="table-scroll"><table aria-label={alerts ? "Fraud alerts" : "Transaction records"}>
        <thead>{table.getHeaderGroups().map(group => <tr key={group.id}>{group.headers.map(header => <th key={header.id} scope="col"
          aria-sort={header.column.getIsSorted() === "asc" ? "ascending" : header.column.getIsSorted() === "desc" ? "descending" : undefined}>
          {header.column.getCanSort() ? <button type="button" className="group-line" onClick={header.column.getToggleSortingHandler()}>
            {flexRender(header.column.columnDef.header, header.getContext())}{header.column.getIsSorted() === "asc" ? <ArrowUp size={11}/> :
              header.column.getIsSorted() === "desc" ? <ArrowDown size={11}/> : <ArrowUpDown size={11}/>}</button>
            : flexRender(header.column.columnDef.header, header.getContext())}</th>)}</tr>)}</thead>
        <tbody>{table.getRowModel().rows.map(row => <tr key={row.original.prediction.seq}>{row.getVisibleCells().map(cell =>
          <td key={cell.id}>{flexRender(cell.column.columnDef.cell, cell.getContext())}</td>)}</tr>)}</tbody>
        </table></div> : query.isSuccess && <Empty title="No matching records" text="Change the filters or select a stream with transaction history."/>}
      <div className="pager"><span>{whole(total)} matching · Page {page + 1} of {Math.max(1, Math.ceil(total / pageSize))}</span>
        <div className="group-line"><Button size="sm" disabled={!page} onClick={() => setPage(page - 1)}><ChevronLeft size={14}/> Previous</Button>
          <Button size="sm" disabled={(page + 1) * pageSize >= total} onClick={() => setPage(page + 1)}>Next <ChevronRight size={14}/></Button></div></div>
    </Panel>
  </>;
}
