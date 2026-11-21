import { backend, boundedBody, credentials, role, sameOrigin } from "@/lib/server-auth";

type Context = { params: Promise<{ path: string[] }> };
const key = "[A-Za-z0-9_.:-]+";
const reads = [
  /^v1\/(dashboard|stream|simulation|transactions|alerts|cases)$/,
  /^v1\/console\/(streams|records|export|overview|monitoring)$/,
  /^v1\/models\/(comparisons|performance|versions|visuals)$/,
  /^v1\/policies\/(payment|crypto)(\/history)?$/,
  new RegExp("^v1/transactions/" + key + "(/(explanation|feedback))?$"),
  new RegExp("^v1/(accounts|wallets)/" + key + "/risk$"),
  new RegExp("^v1/crypto/graph/" + key + "$"),
  new RegExp("^v1/console/wallets/" + key + "/classification$"),
  new RegExp("^v1/console/transactions/" + key + "/notes$"),
];
const posts = [
  /^v1\/(transactions|cases|feedback)$/, /^v1\/simulation\/(start|control)$/, /^v1\/console\/policy-preview$/,
  new RegExp("^v1/console/transactions/" + key + "/notes$"),
];

async function proxy(request: Request, context: Context) {
  const { path } = await context.params;
  if (path.some(segment => segment === "." || segment === "..")) return Response.json({ detail: "Unknown route" }, { status: 404 });
  const route = path.join("/");
  const { method } = request;
  const health = method === "GET" && ["readyz", "healthz"].includes(route);
  const admin = (method === "PUT" && /^v1\/policies\/(payment|crypto)$/.test(route)) ||
    (method === "POST" && route === "v1/admin/illicit-wallets");
  const allowed = health || admin || (method === "GET" && reads.some(regex => regex.test(route))) ||
    (method === "POST" && posts.some(regex => regex.test(route))) ||
    (method === "PATCH" && new RegExp("^v1/cases/" + key + "$").test(route));
  if (!allowed) return Response.json({ detail: "Unknown console operation" }, { status: 404 });
  if (method !== "GET" && !sameOrigin(request)) return Response.json({ detail: "Origin rejected" }, { status: 403 });
  const level = health ? null : await role();
  if (!health && !level) return Response.json({ detail: "Sign in to the workspace" }, { status: 401 });
  if (admin && level !== "administrator") return Response.json({ detail: "Risk Administrator access required" }, { status: 403 });

  const params = new URL(request.url).search;
  const target = new URL("/" + path.map(encodeURIComponent).join("/") + params, backend());
  const headers = new Headers();
  const keys = credentials();
  const access = admin ? keys.administrator : keys.analyst;
  if (!health && access) headers.set("X-API-Key", access);
  if (route === "v1/stream" && request.headers.get("last-event-id")) {
    headers.set("Last-Event-ID", request.headers.get("last-event-id")!);
  }
  const hasBody = method !== "GET";
  if (hasBody) headers.set("Content-Type", "application/json");
  try {
    const signal = route === "v1/stream" || route === "v1/console/export"
      ? request.signal : AbortSignal.any([request.signal, AbortSignal.timeout(25000)]);
    const response = await fetch(target, {
      method, headers, body: hasBody ? await boundedBody(request, 1048576) : undefined, signal, cache: "no-store", redirect: "error",
    });
    const output = new Headers({ "Cache-Control": "no-store" });
    for (const name of ["content-type", "content-disposition", "server-timing", "x-accel-buffering"]) {
      const value = response.headers.get(name);
      if (value) output.set(name, value);
    }
    return new Response(response.body, { status: response.status, headers: output });
  } catch (error) {
    if (error instanceof RangeError) return Response.json({ detail: "Request is too large" }, { status: 413 });
    return Response.json({ detail: "FraudShield backend is unavailable. Check System Health and retry." }, { status: 503 });
  }
}

export { proxy as GET, proxy as POST, proxy as PUT, proxy as PATCH };
