"use client";
import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { ChevronLeft, ChevronRight } from "lucide-react";
import { useState } from "react";
import { api } from "@/lib/api";
import { useWorkspace } from "@/lib/workspace";
import { date, readable, type Investigation } from "@/lib/types";
import { Empty, ErrorBox, Heading, Panel, Pill, Select, Skeleton } from "../common";
import { Button } from "../ui/button";

export default function Cases() {
  const stream = useWorkspace(state => state.stream);
  const [status, setStatus] = useState("");
  const [page, setPage] = useState(0);
  const query = useQuery({ queryKey: ["cases", stream, status, page], queryFn: ({ signal }) =>
    api<Investigation[]>("v1/cases", { stream, status, limit: 26, offset: page * 25 }, undefined, signal) });
  return <>
    <Heading title="Investigation Cases" description="Review case ownership, escalation status, and linked transaction investigations."
      actions={<Select label="Case status filter" compact value={status} onChange={value => { setStatus(value); setPage(0); }}
        options={[{ label: "All statuses", value: "" }, ...["open", "investigating", "escalated", "closed"].map(value => ({ value, label: readable(value) }))]}/>}/>
    <Panel title="Case queue">
      {query.isPending && <Skeleton/>}{query.error && <div className="panel-body"><ErrorBox error={query.error} retry={() => void query.refetch()}/></div>}
      {query.data?.length ? <div className="table-scroll"><table><thead><tr><th>Case ID</th><th>Transaction</th><th>Status</th><th>Reason</th>
        <th>Opened (UTC)</th><th>Updated (UTC)</th></tr></thead><tbody>{query.data.slice(0, 25).map(item =>
        <tr key={item.case_id}><td className="code">{item.case_id.slice(0, 10)}</td><td><Link href={`/transactions/${item.transaction_id}?stream=${stream}`}>{item.transaction_id}</Link></td>
          <td><Pill tone={item.status === "closed" ? "success" : item.status === "escalated" ? "danger" : "violet"}>{readable(item.status)}</Pill></td>
          <td>{readable(item.reason)}</td><td>{date(item.created_at)}</td><td>{date(item.updated_at)}</td></tr>)}</tbody></table></div>
        : query.isSuccess && <Empty title="No cases in this view" text="Open a case from the linked transaction investigation."
          ><Button asChild size="sm"><Link href="/alerts">Browse fraud alerts</Link></Button></Empty>}
      <div className="pager"><span>Page {page + 1}</span><div className="group-line">
        <Button size="sm" disabled={page === 0} onClick={() => setPage(page - 1)}><ChevronLeft size={14}/> Previous</Button>
        <Button size="sm" disabled={(query.data?.length ?? 0) < 26} onClick={() => setPage(page + 1)}>Next <ChevronRight size={14}/></Button>
      </div></div>
    </Panel>
  </>;
}
