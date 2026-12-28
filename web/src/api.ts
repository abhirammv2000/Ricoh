import type { Team } from "../lib/proxy";

export interface Source {
  document: string;
  page: number | string;
  excerpt: string;
  score: number;
}

export interface QueryResult {
  answer: string;
  cost_usd: number;
  llm_calls: number;
  latency_seconds: number;
  degraded?: boolean;
  sources?: Source[];
}

export class AskError extends Error {}

// turns every failure into a sentence a visitor can act on
export async function ask(query: string, team: Team): Promise<QueryResult> {
  let response: Response;
  try {
    response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, team }),
    });
  } catch {
    throw new AskError("Could not reach the demo. Check your connection and try again.");
  }
  if (response.ok) return (await response.json()) as QueryResult;

  let detail = "";
  try {
    const body = await response.json();
    if (typeof body.detail === "string") detail = body.detail;
  } catch {
    // keep the generic messages below
  }
  if (response.status === 429) {
    const wait = response.headers.get("retry-after");
    throw new AskError(`The demo is at its rate limit.${wait ? ` Try again in ${wait} seconds.` : " Try again shortly."}`);
  }
  if (response.status === 400 && detail) throw new AskError(detail);
  if (response.status === 503 || response.status === 504) {
    throw new AskError(detail || "The answer service is busy or starting. Try again in a moment.");
  }
  throw new AskError("Something went wrong on the demo's side. Try again later.");
}

export function wake(): void {
  // fire and forget: starts a scaled-to-zero API instance while the visitor reads and types
  fetch("/api/ready").catch(() => undefined);
}
