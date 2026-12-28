// The browser never sees the Citera API key. It calls /api/ask on this site, and this code adds the key on the
// server and forwards the question to the FastAPI service on Cloud Run.

export const MAX_QUERY_CHARS = 2000;

// Each team has its own API key, and the API decides from the key which documents a question may search. This is a
// demo, so the visitor picks the team. With real users it would come from their sign-in.
export type Team = "both" | "ricoh" | "ibm";
export type TeamKeys = Partial<Record<Team, string>>;

export function keysFrom(env: Record<string, string | undefined>): TeamKeys {
  return { both: env.CITERA_API_KEY, ricoh: env.CITERA_API_KEY_RICOH, ibm: env.CITERA_API_KEY_IBM };
}

// headers from the API that the page uses: how long to wait after a 429, and why an answer is degraded
const PASSED_HEADERS = ["retry-after", "x-citera-degraded", "x-request-id"];

function json(body: unknown, status: number): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

export interface ProxyEnv {
  apiUrl?: string;
  apiKeys?: TeamKeys;
}

export async function forwardQuestion(request: Request, env: ProxyEnv, fetchImpl: typeof fetch = fetch): Promise<Response> {
  if (!env.apiUrl || !env.apiKeys) return json({ detail: "The demo is not configured." }, 500);

  let query = "";
  let team: unknown = "both";
  try {
    const body = await request.json();
    query = typeof body?.query === "string" ? body.query.trim() : "";
    team = body?.team ?? "both";
  } catch {
    // fall through to the 400 below
  }
  if (!query || query.length > MAX_QUERY_CHARS) {
    return json({ detail: `Ask a question of 1 to ${MAX_QUERY_CHARS} characters.` }, 400);
  }

  if (team !== "both" && team !== "ricoh" && team !== "ibm") return json({ detail: "Unknown team." }, 400);
  const apiKey = env.apiKeys[team];
  if (!apiKey) return json({ detail: "The demo is not configured." }, 500); // never fall back to a key that sees more

  let upstream: Response;
  try {
    upstream = await fetchImpl(`${env.apiUrl.replace(/\/$/, "")}/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-API-Key": apiKey },
      body: JSON.stringify({ query }),
      // a cold start (about 30 s) plus an answer (about 10 s) fits, and the function is allowed 60 s
      signal: AbortSignal.timeout(55_000),
    });
  } catch {
    return json({ detail: "The answer service did not respond in time. Please try again." }, 504);
  }

  const headers = new Headers({ "Content-Type": "application/json" });
  for (const name of PASSED_HEADERS) {
    const value = upstream.headers.get(name);
    if (value) headers.set(name, value);
  }
  return new Response(await upstream.text(), { status: upstream.status, headers });
}

// /ready is open on the API, so a page load can wake a scaled-to-zero instance while the visitor types
export async function wakeUp(env: ProxyEnv, fetchImpl: typeof fetch = fetch): Promise<Response> {
  if (!env.apiUrl) return json({ status: "not_configured" }, 500);
  try {
    const upstream = await fetchImpl(`${env.apiUrl.replace(/\/$/, "")}/ready`, { signal: AbortSignal.timeout(55_000) });
    return json({ status: upstream.ok ? "ready" : "starting" }, upstream.ok ? 200 : 503);
  } catch {
    return json({ status: "starting" }, 503);
  }
}
