"use client";

import { useQuery } from "@tanstack/react-query";
import { Background, Controls, MarkerType, ReactFlow, type Edge, type Node } from "@xyflow/react";
import { Network, Search } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { api } from "@/lib/api";
import { useScopedStream } from "@/lib/use-scope";
import { date, money, recordsSchema, type Profile, type WalletClassification, type WalletGraph, whole } from "@/lib/types";
import { DecisionPill, Empty, ErrorBox, Heading, KeyValue, Panel, Pill, Select, Skeleton } from "../common";
import { Button, cn } from "../ui/button";

type Graph = WalletGraph & { node_attributes: Record<string, { risk: number | null; known_illicit: boolean }> };

export default function NetworkPage({ id }: { id?: string }) {
  const router = useRouter();
  const stream = useScopedStream();
  const [wallet, setWallet] = useState("");
  const [hops, setHops] = useState("1");
  const [selected, setSelected] = useState("");
  const [filter, setFilter] = useState(false);
  const graph = useQuery({ queryKey: ["graph", stream, id, hops], queryFn: ({ signal }) =>
    api<Graph>("v1/crypto/graph/" + id, { stream, hops, limit: 40 }, undefined, signal), enabled: !!id });
  const focus = selected && graph.data?.nodes.includes(selected) ? selected : id;
  const profile = useQuery({ queryKey: ["wallet", stream, focus], queryFn: ({ signal }) =>
    api<Profile>("v1/wallets/" + focus + "/risk", { stream }, undefined, signal), enabled: !!focus, retry: false });
  const classification = useQuery({ queryKey: ["wallet-label", stream, focus], queryFn: ({ signal }) =>
    api<WalletClassification>("v1/console/wallets/" + focus + "/classification", { stream }, undefined, signal), enabled: !!focus });
  const history = useQuery({ queryKey: ["wallet-records", stream, focus], queryFn: ({ signal }) =>
    api("v1/console/records", { stream, wallet: focus, domain: "crypto", limit: 25 }, recordsSchema, signal), enabled: !!focus });
  const suggestions = useQuery({ queryKey: ["wallet-suggestions", stream], queryFn: ({ signal }) =>
    api("v1/console/records", { stream, domain: "crypto", limit: 25 }, recordsSchema, signal), enabled: !id });
  const flags = new Set(Object.entries(graph.data?.node_attributes ?? {}).filter(([, value]) =>
    value.known_illicit || (value.risk ?? 0) >= 70).map(([key]) => key));
  const linked = graph.data?.edges.filter(edge => flags.has(edge.source) || flags.has(edge.target)) ?? [];
  const displayed = filter ? new Set([id, ...linked.flatMap(edge => [edge.source, edge.target])]) : null;
  const outer = (graph.data?.nodes ?? []).filter(key => key !== id && (!displayed || displayed.has(key)));
  const nodes: Node[] = (id && graph.data ? [id, ...outer] : []).map((key, index) => {
    const size = outer.length > 15 ? 240 : 155;
    const angle = (index - 1) * 2 * Math.PI / Math.max(1, outer.length);
    const fact = graph.data?.node_attributes[key];
    return {
      id: key, position: index === 0 ? { x: 0, y: 0 } :
        { x: Math.cos(angle) * size, y: Math.sin(angle) * size * .76 },
      data: { label: <span><strong>{key}</strong><br/>{fact?.known_illicit ? "Known illicit" : fact?.risk == null ? "No score" : `Risk ${fact.risk}`}</span> },
      className: cn("wallet-node", focus === key && "selected", flags.has(key) && "high", fact?.known_illicit && "known"),
      selected: focus === key, draggable: false,
    };
  });
  const edges: Edge[] = (filter ? linked : graph.data?.edges ?? []).map(edge => ({
    ...edge, id: edge.source + ":" + edge.target, animated: false, markerEnd: MarkerType.ArrowClosed,
    style: { stroke: flags.has(edge.source) && flags.has(edge.target) ? "#ca4b72" : "#9b91cc" },
  }));
  const candidateWallets = Array.from(new Set(suggestions.data?.items.flatMap(row =>
    [row.event.wallet_id, row.event.recipient_wallet_id].filter((key): key is string => !!key)) ?? [])).slice(0, 14);
  const openWallet = (value: string) => { setSelected(""); router.push(`/network/${encodeURIComponent(value)}?stream=${stream}`); };
  return <>
    <Heading title="Crypto Network Explorer" description="Explore a bounded neighborhood of observed wallet transfers."
      actions={<form className="group-line" onSubmit={event => { event.preventDefault(); if (wallet.trim()) openWallet(wallet.trim()); }}>
        <input aria-label="Wallet ID" value={wallet} onChange={event => setWallet(event.target.value)} placeholder="Wallet ID"/>
        <Button variant="primary" type="submit" disabled={!wallet.trim()}><Search size={15}/> Find wallet</Button>
      </form>}/>
    {!id && <Panel title="Wallets observed in this stream"><div className="panel-body group-line">
      {suggestions.isPending && <Skeleton/>}{suggestions.error && <ErrorBox error={suggestions.error}/>}
      {candidateWallets.map(key => <Button key={key} size="sm" onClick={() => openWallet(key)}>{key}</Button>)}
      {suggestions.isSuccess && !candidateWallets.length && <Empty title="No wallets in this stream" text="Generate crypto transactions with the simulator."/>}
    </div></Panel>}
    {id && <div className="stack">
      <div className="section-grid">
        <Panel title="Transfer network" subtitle="Red nodes have a high transaction score or a known illicit classification."
          action={<div className="group-line"><Select compact label="Graph depth" value={hops} onChange={setHops} options={[
            { value: "1", label: "1 hop" }, { value: "2", label: "2 hops" }]}/>
            <Button size="sm" aria-pressed={filter} variant={filter ? "primary" : "outline"} onClick={() => setFilter(value => !value)}>
              <Network size={14}/> Flagged links</Button></div>}>
          {graph.isPending && <Skeleton/>}{graph.error && <div className="panel-body"><ErrorBox error={graph.error}/></div>}
          {graph.data && <>
            <div className="graph-area" aria-label="Observed wallet transfer graph">
              <ReactFlow key={`${id}:${hops}:${filter}`} nodes={nodes} edges={edges} fitView fitViewOptions={{ padding: .18, maxZoom: 1.35 }}
                nodesConnectable={false} onNodeClick={(_, node) => setSelected(node.id)} onNodeDoubleClick={(_, node) => openWallet(node.id)}>
                <Background gap={16} color="var(--graph-line)"/><Controls showInteractive={false}/>
              </ReactFlow>
            </div><div className="panel-body spaced muted">{whole(nodes.length)} wallets · {whole(edges.length)} directed edges
              {graph.data.edges.length >= graph.data.edge_limit ? " · neighborhood capped" : ""}</div>
          </>}
        </Panel>
        <Panel title="Selected wallet" subtitle={focus}><div className="panel-body">
          {profile.isPending && <Skeleton/>}
          {profile.data && <><KeyValue label="Latest related transaction risk" value={profile.data.latest_related_prediction.risk_score + "/100"}/>
            <KeyValue label="Recorded transactions" value={whole(profile.data.event_count)}/></>}
          {profile.error && <p className="muted">No scored transactions were found for this wallet.</p>}
          {classification.data && <KeyValue label="Registry classification" value={<Pill tone={classification.data.classification === "known_illicit" ? "danger" : "neutral"}>
            {classification.data.classification === "known_illicit" ? "Known illicit" : "Unknown"}</Pill>}/>}
          {classification.data?.known_at && <KeyValue label="Registry entry (UTC)" value={date(classification.data.known_at)}/>}
          {classification.error && <ErrorBox error={classification.error}/>}
          <KeyValue label="Visible linked wallets" value={edges.filter(edge => edge.source === focus || edge.target === focus).length}/>
          {focus && focus !== id && <Button className="gap-above" size="sm" onClick={() => openWallet(focus)}>Center graph on wallet</Button>}
        </div></Panel>
      </div>
      <Panel title="Related transactions" subtitle="Recent incoming and outgoing wallet activity">
        {history.isPending && <Skeleton/>}{history.error && <div className="panel-body"><ErrorBox error={history.error}/></div>}
        {history.data?.items.length ? <div className="table-scroll"><table><thead><tr><th>Transaction</th><th>From wallet</th><th>To wallet</th>
          <th>Time (UTC)</th><th>Amount</th><th>Decision</th></tr></thead><tbody>{history.data.items.map(row => <tr key={row.prediction.seq}>
          <td><Link href={`/transactions/${row.event.transaction_id}?stream=${stream}`}>{row.event.transaction_id}</Link></td>
          <td>{row.event.wallet_id}</td><td>{row.event.recipient_wallet_id ?? "—"}</td><td>{date(row.event.occurred_at)}</td>
          <td>{money(row.event.amount_usd)}</td><td><DecisionPill value={row.prediction.decision}/></td></tr>)}</tbody></table></div>
          : history.isSuccess && <Empty title="No wallet transactions found"/>}
      </Panel>
    </div>}
  </>;
}
