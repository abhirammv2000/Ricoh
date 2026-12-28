import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "./App";

function mockFetch(ask: () => Response) {
  const fetchMock = vi.fn((url: string) =>
    Promise.resolve(url === "/api/ready" ? new Response('{"status":"ready"}') : ask()),
  );
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

describe("App", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("wakes the API on load and shows a cited answer with its cost and time", async () => {
    const fetchMock = mockFetch(() =>
      Response.json({ answer: "It schedules jobs [media.pdf, Page 2].", cost_usd: 0.0005, llm_calls: 1, latency_seconds: 11.43 }),
    );
    render(<App />);
    expect(fetchMock).toHaveBeenCalledWith("/api/ready");

    await userEvent.click(screen.getByRole("button", { name: "What does the media matching feature do?" }));

    expect(await screen.findByText("media.pdf, p. 2")).toHaveClass("cite");
    expect(screen.getByText(/11\.4 s · \$0\.0005 · 1 model call/)).toBeInTheDocument();
  });

  it("explains a refusal instead of showing the raw marker", async () => {
    mockFetch(() => Response.json({ answer: "Information unavailable in provided documents.", cost_usd: 0.0002, llm_calls: 1, latency_seconds: 8.5 }));
    render(<App />);
    await userEvent.click(screen.getByRole("button", { name: "What is the capital of France?" }));
    expect(await screen.findByText(/declined instead of guessing/)).toBeInTheDocument();
  });

  it("asks as the team that was picked and says so on the answer", async () => {
    const fetchMock = mockFetch(() => Response.json({ answer: "Information unavailable in provided documents.", cost_usd: 0, llm_calls: 1, latency_seconds: 2 }));
    render(<App />);
    await userEvent.click(screen.getByRole("radio", { name: /IBM support/ }));
    await userEvent.click(screen.getByRole("button", { name: "What does the media matching feature do?" }));
    expect(await screen.findByText("Asked as IBM support")).toBeInTheDocument();
    const call = fetchMock.mock.calls.find(([url]) => url === "/api/ask") as unknown as [string, RequestInit];
    expect(JSON.parse(call[1].body as string).team).toBe("ibm");
  });

  it("tells the visitor how long to wait at the rate limit", async () => {
    mockFetch(() => new Response('{"detail":"rate limit exceeded"}', { status: 429, headers: { "Retry-After": "9" } }));
    render(<App />);
    await userEvent.type(screen.getByLabelText("Your question"), "How do I add a printer?{Enter}");
    expect(await screen.findByRole("alert")).toHaveTextContent("Try again in 9 seconds.");
  });
});
