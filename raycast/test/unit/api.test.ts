import { describe, expect, it } from "vitest";

import {
  ApiError,
  BadServerUrlError,
  Egemma2Client,
  errorDetail,
  normalizeServerUrl,
  ServerUnavailableError,
} from "../../src/lib/api";

describe("normalizeServerUrl", () => {
  it("defaults, trims and drops trailing slashes", () => {
    expect(normalizeServerUrl(undefined)).toBe("http://127.0.0.1:8174");
    expect(normalizeServerUrl("  ")).toBe("http://127.0.0.1:8174");
    expect(normalizeServerUrl("http://localhost:9000/")).toBe("http://localhost:9000");
    expect(normalizeServerUrl("127.0.0.1:8174")).toBe("http://127.0.0.1:8174");
    expect(normalizeServerUrl("http://[::1]:8174")).toBe("http://[::1]:8174");
  });

  it("refuses addresses that aren't this computer", () => {
    expect(() => normalizeServerUrl("http://example.com:8174")).toThrow(BadServerUrlError);
    expect(() => normalizeServerUrl("http://192.168.1.4:8174")).toThrow(BadServerUrlError);
    expect(() => normalizeServerUrl("ftp://127.0.0.1")).toThrow(BadServerUrlError);
    expect(() => normalizeServerUrl("http://")).toThrow(BadServerUrlError);
  });
});

describe("errorDetail", () => {
  it("reads FastAPI's two error shapes", () => {
    expect(errorDetail({ detail: "No such chunk" }, 404)).toBe("No such chunk");
    expect(
      errorDetail({ detail: [{ loc: ["body", "top_k"], msg: "Input should be less than or equal to 100" }] }, 422),
    ).toBe("top_k: Input should be less than or equal to 100");
    expect(errorDetail("oops", 500)).toBe("HTTP 500");
  });
});

type Call = { url: string; init?: RequestInit };

function fakeFetch(handler: (call: Call) => Response | Promise<Response>) {
  const calls: Call[] = [];
  const fetch = async (url: string, init?: RequestInit) => {
    const call = { url, init };
    calls.push(call);
    return handler(call);
  };
  return { fetch, calls };
}

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

describe("Egemma2Client", () => {
  it("posts searches as JSON without an Origin header", async () => {
    const { fetch, calls } = fakeFetch(() => json({ query: "x", dim: 768, count: 0, hits: [] }));
    const client = new Egemma2Client("http://127.0.0.1:8174/", { fetch });
    const result = await client.search({ query: "tax receipts", top_k: 5 });
    expect(result.count).toBe(0);
    expect(calls[0].url).toBe("http://127.0.0.1:8174/v1/search");
    expect(calls[0].init?.method).toBe("POST");
    expect(JSON.parse(String(calls[0].init?.body))).toEqual({ query: "tax receipts", top_k: 5 });
    const headers = new Headers(calls[0].init?.headers);
    expect(headers.has("Origin")).toBe(false);
  });

  it("encodes paths in query strings", async () => {
    const { fetch, calls } = fakeFetch(() => new Response(new Uint8Array([0xff, 0xd8, 0xff]), { status: 200 }));
    const client = new Egemma2Client(undefined, { fetch });
    const bytes = await client.thumbnail("/Users/me/My Photos/a&b #1.jpg", 3, 256);
    expect(Array.from(bytes)).toEqual([0xff, 0xd8, 0xff]);
    const url = new URL(calls[0].url);
    expect(url.pathname).toBe("/v1/thumbnail");
    expect(url.searchParams.get("path")).toBe("/Users/me/My Photos/a&b #1.jpg");
    expect(url.searchParams.get("chunk_index")).toBe("3");
    expect(url.searchParams.get("size")).toBe("256");
  });

  it("turns error statuses into ApiError with the server's words", async () => {
    const { fetch } = fakeFetch(() => json({ detail: "Watch is already running (started outside the server)." }, 409));
    const client = new Egemma2Client(undefined, { fetch });
    const error = await client.startWatchRun(false).catch((e) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error.status).toBe(409);
    expect(error.detail).toMatch(/already running/);
  });

  it("reports a refused connection as the server not running", async () => {
    const { fetch } = fakeFetch(() => {
      const cause = Object.assign(new Error("connect ECONNREFUSED 127.0.0.1:8174"), { code: "ECONNREFUSED" });
      throw Object.assign(new TypeError("fetch failed"), { cause });
    });
    const client = new Egemma2Client(undefined, { fetch });
    await expect(client.health()).rejects.toBeInstanceOf(ServerUnavailableError);
  });

  it("reports a real refused connection the same way", async () => {
    // Port 9 (discard) is closed on CI machines and developer laptops alike.
    const client = new Egemma2Client("http://127.0.0.1:9", { timeoutMs: 5000 });
    await expect(client.watchSummary()).rejects.toBeInstanceOf(ServerUnavailableError);
  });

  it("unwraps the job envelope of the run routes", async () => {
    const job = { id: "a1", dry_run: true, state: "running" };
    const { fetch, calls } = fakeFetch((call) =>
      call.url.endsWith("/cancel") ? json({ job: { ...job, state: "cancelled" } }) : json({ job }, 202),
    );
    const client = new Egemma2Client(undefined, { fetch });
    expect((await client.startWatchRun(true)).id).toBe("a1");
    expect(JSON.parse(String(calls[0].init?.body))).toEqual({ dry_run: true });
    expect((await client.cancelWatchRun())?.state).toBe("cancelled");
  });
});
