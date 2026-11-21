import { createHmac, timingSafeEqual } from "node:crypto";
import { cookies } from "next/headers";

export type Role = "analyst" | "administrator";
export const sessionCookie = "fraudshield_session";
export const lifetime = 8 * 60 * 60;

export function credentials() {
  return { analyst: process.env.FRAUDSHIELD_OPERATOR_KEY ?? "", administrator: process.env.FRAUDSHIELD_ADMIN_KEY ?? "" };
}

export function same(a: string, b: string) {
  const x = Buffer.from(a);
  const y = Buffer.from(b);
  return x.length === y.length && timingSafeEqual(x, y);
}

function signature(value: string) {
  const keys = credentials();
  const secret = process.env.FRAUDSHIELD_SESSION_SECRET || keys.administrator || keys.analyst;
  return secret ? createHmac("sha256", secret).update(value).digest("base64url") : null;
}

export function issue(role: Role) {
  const value = [role, Date.now() + lifetime * 1000].join(".");
  return value + "." + signature(value);
}

export async function role(): Promise<Role | null> {
  const raw = (await cookies()).get(sessionCookie)?.value;
  const keys = credentials();
  if (raw) {
    const [level, expiry, hash] = raw.split(".");
    const valid = signature(level + "." + expiry);
    if ((level === "analyst" || level === "administrator") && keys[level] &&
        Number(expiry) > Date.now() && valid && hash && same(valid, hash)) return level;
  }
  return keys.analyst ? null : "analyst";
}

export function sameOrigin(request: Request) {
  const origin = request.headers.get("origin");
  if (!origin) return true;
  try {
    return new URL(origin).host === (request.headers.get("host") || new URL(request.url).host);
  } catch {
    return false;
  }
}

export const backend = () => new URL(process.env.BACKEND_URL ?? "http://127.0.0.1:8000");

export async function boundedBody(request: Request, limit: number): Promise<string> {
  const declared = request.headers.get("content-length");
  if (declared && (!/^\d+$/.test(declared) || Number(declared) > limit)) throw new RangeError("Request is too large");
  const reader = request.body?.getReader();
  if (!reader) return "";
  const chunks: Uint8Array[] = [];
  let size = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > limit) {
        await reader.cancel();
        throw new RangeError("Request is too large");
      }
      chunks.push(value);
    }
    return Buffer.concat(chunks, size).toString("utf8");
  } finally {
    reader.releaseLock();
  }
}
