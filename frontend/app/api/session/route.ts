import { NextResponse } from "next/server";
import { z } from "zod";
import { backend, boundedBody, credentials, issue, lifetime, role, same, sameOrigin, sessionCookie } from "@/lib/server-auth";

export async function GET() {
  const keys = credentials();
  return NextResponse.json({ role: await role(), loginRequired: !!keys.analyst, adminConfigured: !!keys.administrator });
}

export async function POST(request: Request) {
  if (!sameOrigin(request)) return NextResponse.json({ detail: "Origin rejected" }, { status: 403 });
  let body: unknown;
  try {
    body = JSON.parse(await boundedBody(request, 2048));
  } catch (error) {
    if (error instanceof RangeError) return NextResponse.json({ detail: "Request is too large" }, { status: 413 });
  }
  const input = z.object({ key: z.string().min(1).max(512) }).safeParse(body);
  if (!input.success) return NextResponse.json({ detail: "Enter a valid access key" }, { status: 422 });
  const keys = credentials();
  const candidate = input.data.key;
  const level = keys.administrator && same(keys.administrator, candidate) ? "administrator" :
    keys.analyst && same(keys.analyst, candidate) ? "analyst" : null;
  if (!level) return NextResponse.json({ detail: "Access key rejected" }, { status: 401 });

  try {
    const target = level === "administrator" ? "/v1/console/access/admin" : "/v1/console/access";
    const verified = await fetch(new URL(target, backend()), {
      headers: { "X-API-Key": candidate }, cache: "no-store", signal: AbortSignal.timeout(5000),
    });
    if (!verified.ok) return NextResponse.json({ detail: "Backend rejected these credentials" }, { status: verified.status });
  } catch {
    return NextResponse.json({ detail: "Backend is unavailable" }, { status: 503 });
  }
  const response = NextResponse.json({ role: level });
  response.cookies.set(sessionCookie, issue(level), {
    httpOnly: true, sameSite: "strict", secure: new URL(request.url).protocol === "https:", path: "/", maxAge: lifetime,
  });
  return response;
}

export async function DELETE(request: Request) {
  if (!sameOrigin(request)) return NextResponse.json({ detail: "Origin rejected" }, { status: 403 });
  const response = NextResponse.json({ ok: true });
  response.cookies.delete(sessionCookie);
  return response;
}
