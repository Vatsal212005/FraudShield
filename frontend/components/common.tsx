"use client";

import { AlertCircle, ArrowRight, ChevronDown, Database, ShieldCheck } from "lucide-react";
import type { ReactNode } from "react";
import { Button, cn } from "./ui/button";
import { type Decision, decisionNames } from "@/lib/types";

export function Heading({ title, description, actions }: { title: string; description: string; actions?: ReactNode }) {
  return <div className="page-heading"><div><h1>{title}</h1><p>{description}</p></div>
    {actions && <div className="page-actions">{actions}</div>}</div>;
}
export function Panel({ title, subtitle, action, children, className }: { title?: string; subtitle?: string; action?: ReactNode;
  children: ReactNode; className?: string }) {
  return <section className={cn("panel", className)}>
    {(title || action) && <div className="panel-heading"><div>{title && <h2>{title}</h2>}
      {subtitle && <p>{subtitle}</p>}</div>{action}</div>}
    {children}
  </section>;
}
export function Empty({ title, text, children }: { title: string; text?: string; children?: ReactNode }) {
  return <div className="empty-state"><span className="empty-icon"><Database size={21}/></span><strong>{title}</strong>
    {text && <p>{text}</p>}{children}</div>;
}
export function ErrorBox({ error, retry }: { error: unknown; retry?: () => void }) {
  return <div className="notice error" role="alert"><AlertCircle size={17}/><span>{error instanceof Error
    ? error.message : "This request could not be completed."}</span>{retry && <Button size="sm" onClick={retry}>Retry</Button>}</div>;
}
export function Skeleton({ count = 3 }: { count?: number }) {
  return <div className="skeleton-group" aria-label="Loading" role="status">{Array.from({ length: count },
    (_, i) => <div className="skeleton" key={i} />)}</div>;
}
export function Pill({ children, tone = "neutral" }: { children: ReactNode; tone?: string }) {
  return <span className={cn("pill", "pill-" + tone)}>{children}</span>;
}
export function DecisionPill({ value }: { value: Decision }) {
  return <Pill tone={value === "approve" ? "success" : value === "block" ? "danger" : "warning"}>
    <span className="pill-dot"/>{decisionNames[value]}
  </Pill>;
}
export function Select({ label, value, options, onChange, compact = false }: { label: string; value: string;
  options: { value: string; label: string }[]; onChange: (value: string) => void; compact?: boolean }) {
  return <label className={cn("select-field", compact && "select-compact")}>{!compact && <span>{label}</span>}
    <span className="select-wrapper"><select value={value} aria-label={label} onChange={event => onChange(event.target.value)}>
      {options.map(option => <option value={option.value} key={option.value}>{option.label}</option>)}
    </select><ChevronDown size={14} aria-hidden="true"/></span>
  </label>;
}
export function Metric({ label, value, detail, icon, tone = "violet" }: { label: string; value: ReactNode; detail?: string;
  icon?: ReactNode; tone?: string }) {
  return <div className="metric-card"><div className="metric-top"><span className={cn("metric-icon", "tone-" + tone)}>
    {icon ?? <ShieldCheck size={18}/>}</span><span>{label}</span></div><strong>{value}</strong>{detail && <small>{detail}</small>}</div>;
}
export function Forward({ children }: { children: ReactNode }) { return <>{children} <ArrowRight size={15}/></>; }
export function KeyValue({ label, value }: { label: ReactNode; value: ReactNode }) {
  return <div className="key-value"><span>{label}</span><strong>{value ?? "—"}</strong></div>;
}
