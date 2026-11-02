import { z } from "zod";

export const decisionNames = { approve: "Approved", manual_review: "In review", block: "Blocked" } as const;
export const domainNames = { payment: "Debit card", crypto: "Cryptocurrency" } as const;
export const typeNames = { debit_card: "Debit card", crypto_purchase: "Crypto purchase", crypto_transfer: "Crypto transfer" } as const;
export const datasets = {
  ieee: "IEEE-CIS Fraud Detection", handbook: "Fraud Detection Handbook", elliptic_tx: "Elliptic Transactions",
  elliptic_wallet: "Elliptic Wallets", synthetic_payment: "Synthetic Debit Card", synthetic_crypto: "Synthetic Crypto",
} as const;
export const protocols = { temporal: "Leakage-controlled temporal", reference: "Published reference" } as const;
export type Protocol = keyof typeof protocols;
export type Dataset = keyof typeof datasets;
export type Domain = keyof typeof domainNames;
const decision = z.enum(["approve", "manual_review", "block"]);
export type Decision = z.infer<typeof decision>;

export const scoreSchema = z.object({
  seq: z.number(), stream: z.string(), transaction_id: z.string(), occurred_at: z.string(),
  domain: z.enum(["payment", "crypto"]), decision, risk_probability: z.number(), risk_score: z.number(),
  model_name: z.string(), model_version: z.string(), policy_version: z.string(), feature_schema: z.string(),
  provenance: z.string(), indicators: z.array(z.string()), model_inference_ms: z.number(), decision_latency_ms: z.number(),
  simulation_label: z.number().nullable(), simulation_scenario: z.string().nullable(),
});
export type Score = z.infer<typeof scoreSchema>;

const eventSchema = z.object({
  transaction_id: z.string(), account_id: z.string(), device_id: z.string(), amount_usd: z.number(),
  occurred_at: z.string(), account_opened_at: z.string(), transaction_type: z.enum(["debit_card", "crypto_purchase", "crypto_transfer"]),
  merchant_id: z.string().nullish(), country: z.string().nullish(), wallet_id: z.string().nullish(),
  recipient_wallet_id: z.string().nullish(), latitude: z.number().nullish(), longitude: z.number().nullish(),
});
export const recordSchema = z.object({ event: eventSchema, prediction: scoreSchema });
export type RecordRow = z.infer<typeof recordSchema>;
export const recordsSchema = z.object({ items: z.array(recordSchema), total: z.number(), cursor: z.number() });
export const detailSchema = recordSchema.extend({
  point_in_time_features: z.record(z.string(), z.number()), sql_velocity: z.record(z.string(), z.number()), recorded_at: z.string(),
});
const countsSchema = z.record(z.string(), z.number());
export const overviewSchema = z.object({
  stream: z.string(), total: z.number(), decisions: countsSchema, domains: countsSchema, open_cases: z.number(),
  p95_ms: z.number().nullable(), suspected_amount: z.number(), confirmed_amount: z.number(),
  label_source: z.enum(["analyst_feedback", "simulated_ground_truth"]), labeled: z.number(), positives: z.number(),
  confirmed_rate: z.number().nullable(), precision: z.number().nullable(), recall: z.number().nullable(), fpr: z.number().nullable(),
  timeline: z.array(z.object({ time: z.string(), total: z.number(), alerts: z.number(), labeled: z.number(), positives: z.number(),
    true_positives: z.number().optional(), false_positives: z.number().optional() })),
  histogram: z.array(z.object({ range: z.string(), count: z.number() })),
  accounts: z.array(z.object({ account_id: z.string(), risk: z.number(), alert_count: z.number() })),
  alerts: z.array(recordSchema),
});
export const streamsSchema = z.array(z.object({ stream: z.string(), count: z.number(), updated_at: z.string().nullable() }));
export type CaseStatus = "open" | "investigating" | "escalated" | "closed";
export type Investigation = {
  case_id: string; transaction_id: string; stream: string; reason: string; status: CaseStatus; created_at: string; updated_at: string;
};
export type Note = { note_id: string; actor: string; message: string; kind: string; recorded_at: string };
export type Feedback = { feedback_id: string; analyst_id: string; outcome: string; recorded_at: string };
export type Explanation = { method: string; output_scale: string; base_value: number; contributions: { feature: string; value: number; shap_value: number }[] };
export type Profile = { event_count: number; decisions: Record<string, number>; latest_related_prediction: Score };
export type WalletClassification = { wallet_id: string; classification: string; known_at: string | null };
export type WalletGraph = { center: string; nodes: string[]; edges: { source: string; target: string }[]; edge_limit: number };

const metricsSchema = z.object({
  precision: z.number().nullish(), recall: z.number().nullish(), f1: z.number().nullish(),
  pr_auc: z.number().nullish(), roc_auc: z.number().nullish(), false_positive_rate: z.number().nullish(),
  false_negative_rate: z.number().nullish(), fraud_amount_recall: z.number().nullish(),
  confusion_matrix: z.array(z.array(z.number())).nullish(), n: z.number().nullish(), positives: z.number().nullish(),
  inference_ms: z.number().nullish(), brier: z.number().nullish(), estimated_loss: z.number().nullish(),
  estimated_proxy_cost: z.number().nullish(), precision_at_k: z.number().nullish(), review_k: z.number().nullish(),
  fixed_fpr_recall: z.array(z.object({ target_fpr: z.number(), test_roc_recall_at_target_fpr: z.number(),
    test_recall_at_validation_threshold: z.number(), test_fpr_at_validation_threshold: z.number() })).nullish(),
}).passthrough();
export type Metrics = z.infer<typeof metricsSchema>;
const splitSchema = z.record(z.string(), z.object({
  n: z.number().optional(), rows: z.number().optional(), positives: z.number(),
  first_time: z.number().optional(), last_time: z.number().optional(),
}));
export const reportSchema = z.object({
  dataset: z.string(), run_id: z.string(), selected: z.string(), metrics: z.record(z.string(), metricsSchema),
  total_rows: z.number().optional(), target: z.string(), provenance: z.string(), feature_schema: z.string().optional(),
  feature_availability: z.string().optional(), protocol_description: z.string().optional(),
  benchmark_protocol: z.string().optional(), features: z.array(z.string()).optional(), split: splitSchema,
  development_comparison: z.record(z.string(), z.object({ ap: z.number(), roc_auc: z.number().optional() })).optional(),
  candidate_models: z.object({ weights: z.record(z.string(), z.number()) }).optional(),
  reference_check: z.object({ model: z.string(), ap: z.number(), roc_auc: z.number(), f1: z.number(), n: z.number() }).optional(),
});
export const performanceSchema = z.object({
  model: z.string(), run_id: z.string(), metrics: metricsSchema, split: splitSchema, provenance: z.string(),
  feature_schema: z.string().optional(), benchmark_protocol: z.string().optional(),
});
export type Report = z.infer<typeof reportSchema>;
export type Importance = { feature: string; importance: number };
export type Version = { domain: Domain; version: string; model: string; feature_schema: string; provenance: string;
  recommended_thresholds: { review: number; block: number } };
export type Versions = { active: Version[]; available: Record<Domain, string[]> };
export type Health = { status: string; database?: string; redis?: string; models?: string[]; model_domains?: string[] };
export type Simulation = { state: string; stream: string | null; mode: string | null; processed: number; total: number;
  events_per_second: number; error: string | null };
export type Policy = { version: string; domain: Domain; model_version: string; review: number; block: number; changed_by: string; created_at: string };
export type Preview = { n: number; model_version: string; precision: number | null; recall: number | null; fpr: number | null;
  review_count: number; missed_amount: number; review_cost: number; false_decline_cost: number; estimated_cost: number;
  review_recovery: number; cost_per_review: number; cost_per_false_decline: number };
export type Monitoring = {
  stream: string; version: string; current_rows: number; previous_rows: number; p95_ms: number | null;
  histogram: { range: string; current: number; previous: number }[];
  features: { feature: string; baseline_mean: number | null; current_mean: number | null; standardized_shift: number | null; missing_rate: number }[];
};
export type Session = { role: "analyst" | "administrator" | null; loginRequired: boolean; adminConfigured: boolean };

export const number = (value: number | null | undefined) => value == null ? "—" : new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 }).format(value);
export const whole = (value: number | null | undefined) => value == null ? "—" : new Intl.NumberFormat("en-US").format(value);
export const money = (value: number | null | undefined, max = 2) => value == null ? "—" :
  new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", minimumFractionDigits: max, maximumFractionDigits: max }).format(value);
export const percent = (value: number | null | undefined, digits = 1) => value == null ? "—" : `${(100 * value).toFixed(digits)}%`;
export const modelName = (name?: string) => ({
  weighted_ensemble: "Weighted ensemble", lightgbm: "LightGBM", xgboost: "XGBoost", random_forest: "Random forest",
  logistic: "Logistic regression", rules: "Rule-based baseline", isolation_forest: "Isolation forest", transformer: "Transformer",
  handbook_tree: "Decision tree", weber_random_forest: "Weber random forest", catboost: "CatBoost",
}[name ?? ""] ?? (name ? name.replaceAll("_", " ") : "—"));
export const readable = (value: string) => value.replaceAll("_", " ");
export const date = (value: string) => new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric",
  hour: "numeric", minute: "2-digit", timeZone: "UTC" }).format(new Date(value));
export const dateOnly = (value: string) => new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric",
  year: "numeric", timeZone: "UTC" }).format(new Date(value));
export const benchmarkClock = (dataset: Dataset, value?: number) => value === undefined ? "—" :
  dataset === "ieee" ? `Day ${(value / 86400).toFixed(1)}` :
  dataset.startsWith("elliptic") ? `Snapshot ${value}` : dateOnly(new Date(value * 1000).toISOString());
