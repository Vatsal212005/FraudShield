"use client";
import Link from "next/link";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { FlaskConical, Gauge, Pause, Play, Square, Zap } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { api, send } from "@/lib/api";
import { useWorkspace } from "@/lib/workspace";
import { number, percent, readable, whole, type Simulation } from "@/lib/types";
import { Empty, ErrorBox, Forward, Heading, KeyValue, Metric, Panel, Pill, Select, Skeleton } from "../common";
import { Button } from "../ui/button";

const modes = [ { value: "normal", label: "Normal traffic" }, { value: "increased_fraud", label: "Increased fraud" },
  { value: "scenario", label: "Targeted fraud scenario" }, { value: "drift", label: "Data drift" } ];
const scenarioList = ["stolen_card", "account_takeover", "card_testing", "high_velocity", "unusual_spending",
  "unfamiliar_device", "geographical_anomaly", "suspicious_transfer", "coordinated_accounts"];
export default function Simulator() {
  const setStream = useWorkspace(state => state.setStream);
  const client = useQueryClient();
  const [mode, setMode] = useState("normal");
  const [scenario, setScenario] = useState("card_testing");
  const [count, setCount] = useState(240);
  const [seed, setSeed] = useState(43);
  const [speed, setSpeed] = useState(8);
  const [mix, setMix] = useState(33);
  const status = useQuery({ queryKey: ["simulation"], queryFn: ({ signal }) => api<Simulation>("v1/simulation", {}, undefined, signal),
    refetchInterval: query => ["running", "paused", "stopping"].includes(query.state.data?.state ?? "") ? 1200 : 6500 });
  const state = status.data;
  const active = ["running", "paused", "stopping"].includes(state?.state ?? "");
  const mutation = useMutation({
    mutationFn: ({ action, body }: { action: "start" | "control"; body: object }) => send<Simulation>("v1/simulation/" + action, body),
    onSuccess: (data, input) => {
      client.setQueryData(["simulation"], data);
      if (input.action === "start" && data.stream) setStream(data.stream);
      void client.invalidateQueries({ queryKey: ["streams"] });
      toast.success(input.action === "start" ? "Replay started" : "Replay controls updated");
    }, onError: error => toast.error(error.message),
  });
  const command = (action: string) => mutation.mutate({ action: "control", body: { action,
    ...(action === "speed" ? { events_per_second: speed } : {}) } });
  return <>
    <Heading title="Transaction Simulator" description="Replay deterministic synthetic events through the active transaction scoring pipeline."/>
    <div className="stack">
      {status.error && <ErrorBox error={status.error} retry={() => void status.refetch()}/>}
      {status.isPending && <Skeleton/>}
      <div className="section-grid equal">
        <Panel title="Replay configuration" subtitle="Each run records a separate stream and simulator ground truth">
          <div className="panel-body">
            <form className="stack" onSubmit={event => { event.preventDefault(); mutation.mutate({ action: "start", body: {
              mode, ...(mode === "scenario" ? { scenario } : {}), count, seed, events_per_second: speed, crypto_fraction: mix / 100,
            } }); }}>
              <Select label="Traffic mode" value={mode} options={modes} onChange={setMode}/>
              {mode === "scenario" && <Select label="Fraud scenario" value={scenario} options={scenarioList.map(value =>
                ({ value, label: readable(value) }))} onChange={setScenario}/>}
              <div className="form-grid three">
                <label className="form-field">Event count<input type="number" required min={1} max={20000} value={count} onChange={event => setCount(Number(event.target.value))}/></label>
                <label className="form-field">Random seed<input type="number" required min={0} max={4294967295} value={seed} onChange={event => setSeed(Number(event.target.value))}/></label>
                <label className="form-field">Events per second<input type="number" required min={.2} max={100} step={.2} value={speed} onChange={event => setSpeed(Number(event.target.value))}/></label>
              </div>
              <label className="form-field">Crypto share of normal traffic ({mix}%)<input type="range" min={0} max={100} value={mix} onChange={event => setMix(Number(event.target.value))}/></label>
              {mode === "scenario" && <p className="muted text-small">Targeted card and crypto scenarios retain their own payment type.</p>}
              <div className="group-line"><Button variant="primary" type="submit" disabled={active || mutation.isPending}><Play size={14}/> Start replay</Button>
                <Button type="button" onClick={() => { setMode("scenario"); setScenario("card_testing"); setCount(90); setSeed(43); setSpeed(8); setMix(33);
                  toast.info("Guided settings loaded. Start replay to score the events."); }}><Zap size={14}/> Load guided demo</Button></div>
            </form>
          </div>
        </Panel>
        <Panel title="Replay status" subtitle="Live progress reported by the backend">
          <div className="panel-body stack">
            {state && <><div className="group-line"><Pill tone={state.state === "running" || state.state === "completed" ? "success" : state.error ? "danger" : "violet"}>
              <span className="pill-dot"/>{readable(state.state)}</Pill>{state.stream && <span className="code">{state.stream}</span>}</div>
              <div className="progress-track" role="progressbar" aria-label="Replay completion" aria-valuenow={state.processed} aria-valuemin={0} aria-valuemax={Math.max(state.total, 1)}>
                <span style={{ width: percent(state.total ? state.processed / state.total : 0, 2) }}/></div>
              <KeyValue label="Processed" value={`${whole(state.processed)} / ${whole(state.total)}`}/>
              <KeyValue label="Current speed" value={number(state.events_per_second) + " events/s"}/>
              {(state.state === "running" || state.state === "paused") && <div className="group-line">
                <Button disabled={mutation.isPending} onClick={() => command(state.state === "paused" ? "resume" : "pause")}>
                  {state.state === "paused" ? <Play size={14}/> : <Pause size={14}/>} {state.state === "paused" ? "Resume replay" : "Pause replay"}</Button>
                <Button disabled={mutation.isPending} onClick={() => command("speed")}><Gauge size={14}/> Apply speed</Button>
                <Button disabled={mutation.isPending} variant="danger" onClick={() => command("stop")}><Square size={14}/> Stop replay</Button>
              </div>}
              {state.error && <ErrorBox error={new Error(state.error)}/>}
              {state.stream ? <div className="group-line">
                <Button asChild variant="primary"><Link href="/transactions" onClick={() => setStream(state.stream!)}><Forward>Watch transactions</Forward></Link></Button>
                <Button asChild><Link href="/" onClick={() => setStream(state.stream!)}>Open replay overview</Link></Button>
              </div> : <Empty title="No replay active" text="Start a replay to generate scored activity."/>}
            </>}
          </div>
        </Panel>
      </div>
      {state?.stream && <div className="metric-grid"><Metric label="Processed events" value={whole(state.processed)} icon={<FlaskConical size={16}/>}/>
        <Metric label="Completion" value={percent(state.total ? state.processed / state.total : 0)} tone="green"/>
        <Metric label="Target throughput" value={number(state.events_per_second)} detail="Events per second" tone="blue"/>
        <Metric label="Traffic mode" value={state.mode ? readable(state.mode) : "—"} tone="amber"/></div>}
    </div>
  </>;
}
