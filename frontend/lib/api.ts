import { type z } from "zod";

export class ApiError extends Error {
  constructor(message: string, readonly status: number) { super(message); }
}
type Parameters = Record<string, string | number | boolean | undefined | null>;
export function service(path: string, params?: Parameters) {
  const search = new URLSearchParams();
  if (params) for (const [key, value] of Object.entries(params)) if (value !== "" && value != null) search.set(key, String(value));
  return "/api/service/" + path + (search.size ? "?" + search : "");
}

export async function request<T>(url: string, init?: RequestInit, schema?: z.ZodType<T>): Promise<T> {
  const response = await fetch(url, { ...init, headers: { ...(init?.body ? { "Content-Type": "application/json" } : {}), ...init?.headers } });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = data?.detail;
    throw new ApiError(typeof detail === "string" ? detail : Array.isArray(detail)
      ? detail.map((issue: { message: string }) => issue.message).join(". ") : "Request failed. Retry in a moment.", response.status);
  }
  if (schema) {
    const checked = schema.safeParse(data);
    if (!checked.success) throw new ApiError("Unexpected response format from FraudShield.", 502);
    return checked.data;
  }
  return data as T;
}
export const api = <T>(path: string, params?: Parameters, schema?: z.ZodType<T>, signal?: AbortSignal) =>
  request<T>(service(path, params), { signal }, schema);
export const send = <T>(path: string, body: unknown, method = "POST", params?: Parameters) =>
  request<T>(service(path, params), { method, body: JSON.stringify(body) });
