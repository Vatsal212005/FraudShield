"use client";
import Link from "next/link";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Calculator, LockKeyhole } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { api, send } from "@/lib/api";
import { date, money, number, percent, whole, type Domain, type Policy, type Preview } from "@/lib/types";
import { useWorkspace } from "@/lib/workspace";
import { Empty, ErrorBox, Heading, KeyValue, Panel, Pill, Select, Skeleton } from "../common";
import { Button } from "../ui/button";
import { streamName, useSession, useStreams } from "../console";

export default function Policies() {
  const client = useQueryClient();
  const [domain, setDomain] = useState<Domain>("payment");
  const [draft, setDraft] = useState<{ domain: Domain; review: number; block: number } | null>(null);
  const [replay, setReplay] = useState("");
  const actor = useWorkspace(state => state.analyst);
  const stream = useWorkspace(state => state.stream);
  const session = useSession();
  const streams = useStreams();
  const selectedReplay = replay || (stream !== "live" ? stream : streams.data?.find(item => item.stream !== "live")?.stream ?? "");
  const path = "v1/policies/" + domain;
  const current = useQuery({ queryKey: ["policy", domain], queryFn: ({ signal }) => api<Policy>(path, {}, undefined, signal) });
  const history = useQuery({ queryKey: ["policy-history", domain], queryFn: ({ signal }) => api<Policy[]>(path + "/history", {}, undefined, signal) });
  const review = draft?.domain === domain ? draft.review : current.data?.review ?? 0;
  const block = draft?.domain === domain ? draft.block : current.data?.block ?? 1;
  const preview = useMutation({ mutationFn: (input: { stream: string; domain: Domain; review: number; block: number }) =>
    send<Preview>("v1/console/policy-preview", input), onError: error => toast.error(error.message) });
  const save = useMutation({
    mutationFn: () => send<Policy>(path, { review, block, actor }, "PUT"),
    onSuccess: data => { client.setQueryData(["policy", data.domain], data);
      void client.invalidateQueries({ queryKey: ["policy-history", data.domain] }); toast.success("Risk policy saved"); },
    onError: error => toast.error(error.message),
  });
  const savedPreview = preview.variables;
  const result = savedPreview?.review === review && savedPreview?.block === block && savedPreview?.domain === domain &&
    savedPreview?.stream === selectedReplay ? preview.data : null;
  const invalid = review > block || review < 0 || block > 1;
  return <>
    <Heading title="Risk Policies" description="Estimate review and block outcomes on scored replay data before saving policy changes."
      actions={<Select label="Policy domain" value={domain} onChange={value => setDomain(value as Domain)}
        options={[{ value: "payment", label: "Debit card" }, { value: "crypto", label: "Cryptocurrency" }]}/>}/>
    <div className="stack">
      {current.error && <ErrorBox error={current.error}/>}
      {current.isPending && <Skeleton/>}
      {current.data && <div className="section-grid equal">
        <Panel title="Threshold simulator" subtitle="A score at or above the block cutoff is blocked. Review applies between the two cutoffs.">
          <div className="panel-body stack">
            <KeyValue label="Active review / block" value={percent(current.data.review) + " / " + percent(current.data.block)}/>
            <label className="form-field">Manual review threshold ({percent(review, 0)})<input type="range" min={0} max={1}
              step={.01} value={review} onChange={event => setDraft({ domain, block, review: Number(event.target.value) })}/></label>
            <label className="form-field">Block threshold ({percent(block, 0)})<input type="range" min={0} max={1}
              step={.01} value={block} onChange={event => setDraft({ domain, review, block: Number(event.target.value) })}/></label>
            {invalid && <p className="notice error" role="alert">The review threshold must be at or below the block threshold.</p>}
            <Select label="Labeled replay stream" value={selectedReplay} onChange={setReplay} options={[
              { label: "Select a synthetic replay", value: "" }, ...(streams.data?.filter(item => item.stream !== "live").map(item =>
                ({ label: streamName(item.stream), value: item.stream })) ?? []),
            ]}/>
            <div className="group-line"><Button variant="primary" disabled={invalid || !selectedReplay || preview.isPending}
              onClick={() => preview.mutate({ domain, stream: selectedReplay, review, block })}><Calculator size={14}/> Estimate outcomes</Button>
              <Button disabled={invalid || save.isPending || session.data?.role !== "administrator" ||
                (review === current.data.review && block === current.data.block)} onClick={() => save.mutate()}>
                <LockKeyhole size={14}/> Save risk policy</Button></div>
            {session.data?.role !== "administrator" && <p className="muted text-small">A <Link className="text-link" href="/settings">Risk Administrator session</Link> is required to save.</p>}
          </div>
        </Panel>
        <Panel title="Projected operating outcomes" subtitle="Estimated from the selected replay and active model version">
          <div className="panel-body">
            {preview.isPending && <Skeleton/>}{preview.error && <ErrorBox error={preview.error}/>}
            {result ? <>
              <KeyValue label="Labeled replay transactions" value={whole(result.n)}/>
              <KeyValue label="Precision / recall" value={`${percent(result.precision)} / ${percent(result.recall)}`}/>
              <KeyValue label="False positive rate" value={percent(result.fpr)}/>
              <KeyValue label="Missed fraud amount" value={money(result.missed_amount)}/>
              <KeyValue label="False decline cost" value={money(result.false_decline_cost)}/>
              <KeyValue label="Manual reviews / cost" value={`${whole(result.review_count)} / ${money(result.review_cost)}`}/>
              <KeyValue label="Estimated total cost" value={money(result.estimated_cost)}/>
              <p className="muted text-small gap-above">Assumptions: {money(result.cost_per_review)} per review, {money(result.cost_per_false_decline)} per false
                decline and {percent(result.review_recovery, 0)} recovery for reviewed fraudulent amounts.</p>
            </> : !preview.isPending && !preview.error && <Empty title="No current estimate"
              text="Choose a labeled replay and estimate outcomes for the current thresholds."/>}
          </div>
        </Panel>
      </div>}
      <Panel title="Risk policy version history" subtitle={current.data ? `Active model ${current.data.model_version}` : undefined}>
        {history.error && <div className="panel-body"><ErrorBox error={history.error}/></div>}
        {history.data?.length ? <div className="table-scroll"><table><thead><tr><th>Version</th><th>Changed by</th><th>Review</th><th>Block</th>
          <th>Created (UTC)</th></tr></thead><tbody>{history.data.map(policy => <tr key={policy.version}>
          <td className="code">{policy.version} {policy.version === current.data?.version && <Pill tone="success">Active</Pill>}</td>
          <td>{policy.changed_by}</td><td>{number(policy.review)}</td><td>{number(policy.block)}</td><td>{date(policy.created_at)}</td>
        </tr>)}</tbody></table></div> : history.isSuccess && <Empty title="No policy revisions"/>}
      </Panel>
    </div>
  </>;
}
