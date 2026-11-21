"use client";

import Link from "next/link";
import dynamic from "next/dynamic";
import { usePathname } from "next/navigation";
import { useQuery, QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Activity, BellRing, ChartNoAxesCombined, ChevronRight, CircleHelp, CreditCard, FlaskConical, FolderSearch,
  GitCompareArrows, LayoutGrid, Menu, Moon, Network, Radio, Settings, Shield, ShieldCheck, SlidersHorizontal,
  Sun, UserRound, Waypoints, X } from "lucide-react";
import { Suspense, useEffect, useState, type ReactNode } from "react";
import { Toaster } from "sonner";
import { api, request } from "@/lib/api";
import { type Health, type Session, streamsSchema } from "@/lib/types";
import { useWorkspace } from "@/lib/workspace";
import { Button, cn } from "./ui/button";
import { Select, Skeleton } from "./common";

const groups = [
  { label: "Overview", links: [
    { path: "/", name: "Risk Overview", icon: LayoutGrid },
    { path: "/transactions", name: "Live Transactions", icon: CreditCard },
    { path: "/alerts", name: "Fraud Alerts", icon: BellRing },
  ] },
  { label: "Investigation", links: [
    { path: "/cases", name: "Investigation Cases", icon: FolderSearch },
    { path: "/accounts", name: "Account Risk Profiles", icon: UserRound },
    { path: "/network", name: "Crypto Network Explorer", icon: Network },
  ] },
  { label: "Machine Learning", links: [
    { path: "/models", name: "Model Performance", icon: ChartNoAxesCombined },
    { path: "/experiments", name: "Experiment Comparison", icon: GitCompareArrows },
    { path: "/features", name: "Feature Intelligence", icon: Waypoints },
    { path: "/monitoring", name: "Drift Monitoring", icon: Activity },
  ] },
  { label: "Administration", links: [
    { path: "/policies", name: "Risk Policies", icon: SlidersHorizontal },
    { path: "/simulator", name: "Transaction Simulator", icon: FlaskConical },
    { path: "/health", name: "System Health", icon: Radio },
    { path: "/settings", name: "Settings", icon: Settings },
  ] },
];
const loading = () => <Skeleton count={5} />;
const Overview = dynamic(() => import("./pages/overview"), { loading });
const Transactions = dynamic(() => import("./pages/transactions"), { loading });
const Investigation = dynamic(() => import("./pages/investigation"), { loading });
const Cases = dynamic(() => import("./pages/cases"), { loading });
const Profiles = dynamic(() => import("./pages/profiles"), { loading });
const NetworkPage = dynamic(() => import("./pages/network"), { loading });
const Benchmarks = dynamic(() => import("./pages/benchmarks"), { loading });
const Monitoring = dynamic(() => import("./pages/monitoring"), { loading });
const Policies = dynamic(() => import("./pages/policies"), { loading });
const Simulator = dynamic(() => import("./pages/simulator"), { loading });
const System = dynamic(() => import("./pages/system"), { loading });

export const useSession = () => useQuery({ queryKey: ["session"], queryFn: () => request<Session>("/api/session"), staleTime: 30000 });
export const useStreams = (enabled = true) => useQuery({
  queryKey: ["streams"], queryFn: ({ signal }) => api("v1/console/streams", {}, streamsSchema, signal), refetchInterval: 15000, enabled,
});
export const useHealth = () => useQuery({
  queryKey: ["health"], queryFn: ({ signal }) => api<Health>("readyz", {}, undefined, signal), refetchInterval: 15000,
});
export const streamName = (key: string) => key === "live" ? "Live scoring" : "Replay · " + key.slice(7, 15);

function Screen({ view }: { view: string[] }) {
  switch (view[0]) {
    case "transactions": return view[1] ? <Investigation id={view[1]} /> : <Transactions/>;
    case "alerts": return <Transactions alerts/>;
    case "cases": return <Cases/>;
    case "accounts": return <Profiles id={view[1]}/>;
    case "network": return <NetworkPage id={view[1]}/>;
    case "models": case "experiments": case "features": return <Benchmarks view={view[0]}/>;
    case "monitoring": return <Monitoring/>;
    case "policies": return <Policies/>;
    case "simulator": return <Simulator/>;
    case "settings": case "health": return <System view={view[0]}/>;
    default: return <Overview/>;
  }
}

function WorkspaceShell({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const selected = groups.flatMap(group => group.links.map(link => ({ ...link, group: group.label })))
    .find(link => link.path === "/" ? pathname === "/" : pathname.startsWith(link.path));
  const [open, setOpen] = useState(false);
  const [dark, setDark] = useState(false);
  const stream = useWorkspace(state => state.stream);
  const setStream = useWorkspace(state => state.setStream);
  const session = useSession();
  const health = useHealth();
  const streams = useStreams(Boolean(session.data?.role));
  const known = streams.data ?? [{ stream: "live", count: 0, updated_at: null }];
  const options = known.some(item => item.stream === stream) ? known : [...known, { stream, count: 0, updated_at: null }];
  const status = health.isPending ? "Checking" : health.data?.status === "ready" ? "System operational" : "Backend unavailable";

  useEffect(() => {
    document.documentElement.dataset.theme = window.localStorage.getItem("fraudshield-theme") ?? "light";
    const analyst = window.localStorage.getItem("fraudshield-analyst");
    if (analyst) useWorkspace.getState().setAnalyst(analyst);
    const savedStream = new URLSearchParams(window.location.search).get("stream") ?? window.localStorage.getItem("fraudshield-stream");
    if (savedStream && /^(live|replay-[a-f0-9]{32})$/.test(savedStream)) useWorkspace.getState().setStream(savedStream);
  }, []);
  function toggleTheme() {
    const next = document.documentElement.dataset.theme !== "dark";
    setDark(next);
    document.documentElement.dataset.theme = next ? "dark" : "light";
    localStorage.setItem("fraudshield-theme", next ? "dark" : "light");
  }
  return <div className="workspace">
    <a className="skip-link" href="#main">Skip to content</a>
    {open && <button type="button" className="sidebar-overlay" aria-label="Close sidebar" onClick={() => setOpen(false)}/>}
    <aside className={cn("sidebar", open && "sidebar-open")} aria-label="Workspace navigation">
      <Link href="/" className="brand" onClick={() => setOpen(false)}><span className="brand-icon"><ShieldCheck size={21} strokeWidth={2.2}/></span>
        <span><strong>FraudShield</strong><small>Risk Intelligence</small></span></Link>
      <Button className="sidebar-close" variant="ghost" size="icon" aria-label="Close navigation" onClick={() => setOpen(false)}><X size={18}/></Button>
      <nav>{groups.map(group => <div className="nav-group" key={group.label}><div className="nav-label">{group.label}</div>
        {group.links.map(({ path, name, icon: Icon }) => <Link key={path} href={path} prefetch={false}
          aria-current={selected?.path === path ? "page" : undefined} className={cn("nav-link", selected?.path === path && "active")}
          onClick={() => setOpen(false)}><Icon size={17} strokeWidth={1.8}/><span>{name}</span></Link>)}
      </div>)}</nav>
      <div className="sidebar-bottom">
        <Link href="/settings" className="operator"><span className="avatar"><Shield size={16}/></span>
          <span><strong>{session.data?.role === "administrator" ? "Risk Administrator" : "Fraud Analyst"}</strong>
          <small>Local workspace</small></span><ChevronRight size={14}/></Link>
      </div>
    </aside>
    <div className="main-zone">
      <header className="topbar">
        <Button className="mobile-menu" variant="ghost" size="icon" aria-label="Open navigation" onClick={() => setOpen(true)}><Menu size={19}/></Button>
        <div className="breadcrumb"><span>{selected?.group ?? "Workspace"}</span><ChevronRight size={13}/><strong>{selected?.name ?? "Risk Overview"}</strong></div>
        <div className="top-tools">
          <Link className="top-health" href="/health"><span className={cn("status-dot", health.data?.status !== "ready" && "status-wait")}/>{status}</Link>
          <span className="top-divider"/>
          <Button variant="ghost" size="icon" aria-label="Toggle color theme" onClick={toggleTheme}>{dark ? <Sun size={18}/> : <Moon size={18}/>}</Button>
          <Button asChild variant="ghost" size="icon"><Link href="/health" aria-label="Open system health"><CircleHelp size={18}/></Link></Button>
          <Select label="Data stream" compact value={stream} options={options.map(item => ({ value: item.stream, label: streamName(item.stream) }))}
            onChange={setStream}/>
        </div>
      </header>
      <main id="main" className="content" tabIndex={-1}>
        {session.isPending ? <Skeleton count={5}/> : session.data?.role || pathname === "/settings" || pathname === "/health"
          ? children : <System view="settings"/>}
      </main>
    </div>
  </div>;
}

export default function Console({ view }: { view: string[] }) {
  const [client] = useState(() => new QueryClient({ defaultOptions: { queries: {
    staleTime: 12000, refetchOnWindowFocus: false, retry: (failureCount, error) =>
      failureCount < 1 && (!("status" in error) || Number(error.status) >= 500),
  } } }));
  return <QueryClientProvider client={client}><WorkspaceShell><Suspense fallback={<Skeleton count={5}/>}>
    <Screen view={view}/></Suspense></WorkspaceShell><Toaster position="bottom-right" richColors/></QueryClientProvider>;
}
