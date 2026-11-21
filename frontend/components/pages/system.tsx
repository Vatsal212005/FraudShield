"use client";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Activity, CircleHelp, Database, KeyRound, LogOut, ShieldCheck, UserRound } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { api, request } from "@/lib/api";
import { domainNames, modelName, type Versions } from "@/lib/types";
import { useWorkspace } from "@/lib/workspace";
import { Empty, ErrorBox, Heading, KeyValue, Metric, Panel, Pill, Skeleton } from "../common";
import { Button } from "../ui/button";
import { useHealth, useSession } from "../console";

export default function System({ view }: { view: "settings" | "health" }) {
  const health = useHealth();
  const session = useSession();
  const client = useQueryClient();
  const [key, setKey] = useState("");
  const [user, setUser] = useState("");
  const analyst = useWorkspace(state => state.analyst);
  const setAnalyst = useWorkspace(state => state.setAnalyst);
  const mutation = useMutation({
    mutationFn: (logout: boolean) => request("/api/session", logout ? { method: "DELETE" } :
      { method: "POST", body: JSON.stringify({ key }) }),
    onSuccess: (_, logout) => { setKey(""); void client.invalidateQueries(); toast.success(logout ? "Signed out" : "Signed in"); },
    onError: error => toast.error(error.message),
  });
  const versions = useQuery({ queryKey: ["versions"], queryFn: ({ signal }) => api<Versions>("v1/models/versions", {}, undefined, signal),
    enabled: view === "health" && !!session.data?.role });
  const role = session.data?.role;
  const status = health.data;
  if (view === "settings") return <>
    <Heading title="Settings" description="Workspace identity and local demo access."/>
    <div className="section-grid equal">
      <Panel title="Workspace access" subtitle="Credentials are validated against the backend">
        <div className="panel-body stack">
          {session.isPending && <Skeleton/>}
          {session.error && <ErrorBox error={session.error}/>}
          {session.data && <>
            <KeyValue label="Current role" value={<Pill tone={role ? "success" : "warning"}>{role === "administrator" ? "Risk Administrator" :
              role === "analyst" ? "Fraud Analyst" : "Signed out"}</Pill>}/>
            {(session.data.loginRequired || session.data.adminConfigured) &&
              <form className="stack" onSubmit={event => { event.preventDefault(); mutation.mutate(false); }}>
                <label className="form-field">Access key<input type="password" autoComplete="current-password" required
                  value={key} placeholder="Enter your workspace key" onChange={event => setKey(event.target.value)}/></label>
                <div className="group-line"><Button variant="primary" type="submit" disabled={mutation.isPending || !key}><KeyRound size={14}/> Sign in</Button>
                  {role && (session.data.loginRequired || role === "administrator") &&
                    <Button type="button" disabled={mutation.isPending} onClick={() => mutation.mutate(true)}><LogOut size={14}/> Sign out</Button>}</div>
              </form>}
            {!session.data.loginRequired && <p className="muted">Local analyst access is enabled. Administrative actions require a configured administrator key.</p>}
            {mutation.error && <ErrorBox error={mutation.error}/>}
          </>}
        </div>
      </Panel>
      <Panel title="Analyst identifier" subtitle="Included in new notes, feedback, and policy audit records">
        <form className="panel-body stack" onSubmit={event => {
          event.preventDefault(); const value = user.trim(); setAnalyst(value); localStorage.setItem("fraudshield-analyst", value); setUser("");
          toast.success("Analyst identifier saved");
        }}><KeyValue label="Current identifier" value={analyst}/>
          <label className="form-field">New analyst identifier<input value={user} onChange={event => setUser(event.target.value)}
            pattern="[A-Za-z0-9_.:\-]{1,80}" maxLength={80} required placeholder="e.g. risk-analyst"/></label>
          <div><Button type="submit" disabled={!user.trim()}><UserRound size={14}/> Save identifier</Button></div></form>
      </Panel>
    </div>
  </>;
  return <>
    <Heading title="System Health" description="Check backend readiness, storage, and loaded scoring bundles."
      actions={<Button onClick={() => void health.refetch()}><Activity size={15}/> Refresh status</Button>}/>
    <div className="stack">
      {health.isPending && <Skeleton/>}{health.error && <ErrorBox error={health.error} retry={() => void health.refetch()}/>}
      {status && <div className="metric-grid">
        <Metric label="API readiness" value={status.status === "ready" ? "Ready" : status.status} icon={<Activity size={17}/>} tone="green"/>
        <Metric label="Database" value={status.database ?? "—"} icon={<Database size={17}/>} tone="blue"/>
        <Metric label="Redis" value={status.redis ?? "—"} icon={<CircleHelp size={17}/>} tone="violet"/>
        <Metric label="Scoring bundles" value={versions.data?.active.length ?? status.models?.length ?? status.model_domains?.length ?? "—"}
          icon={<ShieldCheck size={17}/>} tone="green"/>
      </div>}
      <Panel title="Active scoring bundles" subtitle="The live decision engine reports version and provenance">
        <div className="panel-body">
          {versions.error && <ErrorBox error={versions.error}/>}
          {versions.data?.active.map(active => <KeyValue key={active.version} label={domainNames[active.domain]}
            value={<>{modelName(active.model)} <span className="code">{active.version}</span></>}/>)}
          {!versions.data?.active.length && !versions.isLoading &&
            <Empty title="Model details unavailable" text="Sign in or check that the backend loaded its serving artifacts."/>}
        </div>
      </Panel>
    </div>
  </>;
}
