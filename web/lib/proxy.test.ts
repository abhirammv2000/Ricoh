import { describe, expect, it, vi } from "vitest";
import { forwardQuestion, wakeUp } from "./proxy";

const env = { apiUrl: "https://citera-api.example/", apiKeys: { both: "secret-key", ricoh: "ricoh-key" } };

function post(body: unknown): Request {
  return new Request("http://site/api/ask", { method: "POST", body: JSON.stringify(body) });
}

describe("forwardQuestion", () => {
  it("adds the key on the server and passes the answer and headers through", async () => {
    const upstream = vi.fn().mockResolvedValue(
      new Response('{"answer":"ok"}', { status: 200, headers: { "X-Request-ID": "r1", "Set-Cookie": "x=1" } }),
    );
    const response = await forwardQuestion(post({ query: "  What is media matching?  " }), env, upstream);

    const [url, init] = upstream.mock.calls[0];
    expect(url).toBe("https://citera-api.example/query");
    expect(init.headers["X-API-Key"]).toBe("secret-key");
    expect(JSON.parse(init.body)).toEqual({ query: "What is media matching?" });
    expect(response.status).toBe(200);
    expect(response.headers.get("x-request-id")).toBe("r1");
    expect(response.headers.get("set-cookie")).toBeNull();
    expect(await response.text()).toBe('{"answer":"ok"}');
  });

  it("refuses an empty or too long question without calling the API", async () => {
    const upstream = vi.fn();
    expect((await forwardQuestion(post({ query: "   " }), env, upstream)).status).toBe(400);
    expect((await forwardQuestion(post({ query: "x".repeat(2001) }), env, upstream)).status).toBe(400);
    expect((await forwardQuestion(new Request("http://site", { method: "POST", body: "not json" }), env, upstream)).status).toBe(400);
    expect(upstream).not.toHaveBeenCalled();
  });

  it("sends the key of the team that is asking, and never another team's", async () => {
    const upstream = vi.fn().mockImplementation(() => Promise.resolve(new Response("{}")));
    await forwardQuestion(post({ query: "q", team: "ricoh" }), env, upstream);
    expect(upstream.mock.calls[0][1].headers["X-API-Key"]).toBe("ricoh-key");

    expect((await forwardQuestion(post({ query: "q", team: "ibm" }), env, upstream)).status).toBe(500); // no key set
    for (const team of ["admin", "constructor", 1, ["both"]]) {
      expect((await forwardQuestion(post({ query: "q", team }), env, upstream)).status).toBe(400);
    }
    expect(upstream).toHaveBeenCalledTimes(1);
  });

  it("passes a rate limit through with its Retry-After", async () => {
    const upstream = vi.fn().mockResolvedValue(new Response('{"detail":"rate limit exceeded"}', { status: 429, headers: { "Retry-After": "7" } }));
    const response = await forwardQuestion(post({ query: "q" }), env, upstream);
    expect(response.status).toBe(429);
    expect(response.headers.get("retry-after")).toBe("7");
  });

  it("answers 504 when the API does not respond, and 500 when it is not configured", async () => {
    const upstream = vi.fn().mockRejectedValue(new Error("timeout"));
    expect((await forwardQuestion(post({ query: "q" }), env, upstream)).status).toBe(504);
    expect((await forwardQuestion(post({ query: "q" }), {}, upstream)).status).toBe(500);
  });
});

describe("wakeUp", () => {
  it("reports ready or starting without exposing the API's body", async () => {
    const ok = vi.fn().mockResolvedValue(new Response('{"status":"ready","chunks":88}', { status: 200 }));
    expect(await (await wakeUp(env, ok)).json()).toEqual({ status: "ready" });
    const down = vi.fn().mockRejectedValue(new Error("down"));
    expect((await wakeUp(env, down)).status).toBe(503);
  });
});
