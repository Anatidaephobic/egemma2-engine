/**
 * The extension's client against a real `egemma2 serve`, with a tiny random-weight model and a
 * small indexed folder (see fixture.py). Needs the repo's Python environment:
 *
 *   uv sync            # or the CPU install in .github/workflows/ci.yml
 *   cd raycast && npm run test:server
 *
 * EGEMMA2_PYTHON picks another interpreter. Without one, these tests are skipped.
 */

import { ChildProcess, execFile, spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { promisify } from "node:util";
import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { ApiError, Egemma2Client, WatchJob } from "../../src/lib/api";
import { hitLocation } from "../../src/lib/format";
import { cachedThumbnail } from "../../src/lib/thumbnails";
import { formToConfig, valuesFrom } from "../../src/lib/watch-form";

const REPO = resolve(__dirname, "../../..");
const PYTHON =
  process.env.EGEMMA2_PYTHON ??
  [join(REPO, ".venv", "bin", "python"), join(REPO, ".venv", "Scripts", "python.exe")].find((p) => existsSync(p));

const ENV = {
  ...process.env,
  EGEMMA2_BACKEND: "torch",
  EGEMMA2_DEVICE: "cpu",
  EGEMMA2_DTYPE: "fp32",
  HF_HUB_OFFLINE: "1",
  TRANSFORMERS_OFFLINE: "1",
  PYTHONUTF8: "1",
};

interface Fixture {
  model: string;
  db: string;
  root: string;
  config: string;
  state_dir: string;
}

function freePort(): Promise<number> {
  return new Promise((ok, fail) => {
    const server = createServer();
    server.on("error", fail);
    server.listen(0, "127.0.0.1", () => {
      const address = server.address();
      server.close(() => (typeof address === "object" && address ? ok(address.port) : fail(new Error("no port"))));
    });
  });
}

async function waitFor<T>(what: string, check: () => Promise<T | undefined>, timeoutMs: number): Promise<T> {
  const deadline = Date.now() + timeoutMs;
  let lastError: unknown;
  while (Date.now() < deadline) {
    try {
      const value = await check();
      if (value !== undefined) return value;
    } catch (error) {
      lastError = error;
    }
    await new Promise((r) => setTimeout(r, 500));
  }
  throw new Error(`Timed out waiting for ${what}: ${String(lastError)}`);
}

describe.skipIf(!PYTHON)("client against egemma2 serve", () => {
  let work: string;
  let fixture: Fixture;
  let server: ChildProcess;
  let client: Egemma2Client;
  let serverLog = "";

  beforeAll(async () => {
    work = await mkdtemp(join(tmpdir(), "egemma2-raycast-"));
    const { stdout } = await promisify(execFile)(PYTHON!, [join(__dirname, "fixture.py"), work], {
      env: ENV,
      maxBuffer: 64 * 1024 * 1024,
    });
    fixture = JSON.parse(stdout.trim().split("\n").pop()!);

    const port = await freePort();
    server = spawn(
      PYTHON!,
      [
        "-m",
        "egemma2.cli",
        "serve",
        "--model",
        fixture.model,
        "--db",
        fixture.db,
        "--watch-config",
        fixture.config,
        "--state-dir",
        fixture.state_dir,
        "--port",
        String(port),
        "--log-level",
        "warning",
      ],
      { env: ENV, stdio: ["ignore", "pipe", "pipe"] },
    );
    server.stdout?.on("data", (d) => (serverLog += d));
    server.stderr?.on("data", (d) => (serverLog += d));
    client = new Egemma2Client(`http://127.0.0.1:${port}`);
    await waitFor("the server", () => client.health(), 120_000);
  }, 300_000);

  afterAll(async () => {
    if (server && server.exitCode === null) {
      server.kill("SIGTERM");
      await new Promise((r) => server.once("exit", r));
    }
    if (process.env.EGEMMA2_KEEP_FIXTURE !== "1" && work) await rm(work, { recursive: true, force: true });
    if (process.env.EGEMMA2_SHOW_SERVER_LOG === "1") console.log(serverLog);
  });

  it("reports the model and API version", async () => {
    const health = await client.health();
    expect(health.api_version).toBe("1");
    expect(health.model_id).toBe(fixture.model);
    expect(health.db_path).toBe(fixture.db);
  });

  it("refuses a request that carries an Origin header, which the client never sends", async () => {
    const response = await fetch(client.url("/health"), { headers: { Origin: "https://example.com" } });
    expect(response.status).toBe(403);
  });

  it("Search Files finds a text file with its passage and lines", async () => {
    const result = await client.search({ query: "cat photo", scope: "all", top_k: 10 });
    const cat = result.hits.find((h) => h.file_name === "cat.txt");
    expect(cat).toBeDefined();
    expect(cat!.exists).toBe(true);
    expect(cat!.preview).toContain("cat");
    expect(cat!.thumbnail).toBeNull();
    expect(hitLocation(cat!)).toMatch(/^Lines? \d/);
  }, 120_000);

  it("filters by kind and rejects bad requests with a readable message", async () => {
    const images = await client.search({ query: "red picture", scope: "all", formats: ["image"], top_k: 10 });
    expect(images.hits.every((h) => h.kind === "image")).toBe(true);
    const error = await client.search({ query: "x", top_k: 1000 }).catch((e) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error.status).toBe(422);
    expect(error.detail).toMatch(/top_k/);
  }, 120_000);

  it("Search Images gets hits with pictures and turns them into cached JPEGs", async () => {
    const result = await client.search({
      query: "red",
      scope: "all",
      modalities: ["image", "video", "composite_vision"],
      with_thumbnail_only: true,
      group_by_file: false,
      top_k: 20,
    });
    expect(result.hits.length).toBeGreaterThan(0);
    for (const hit of result.hits) expect(hit.thumbnail).not.toBeNull();
    const path = await cachedThumbnail(client, join(work, "thumbs"), result.hits[0], 128);
    const bytes = await readFile(path!);
    expect(bytes[0]).toBe(0xff);
    expect(bytes[1]).toBe(0xd8);
  }, 120_000);

  it("Find Similar and the surrounding text work from a hit", async () => {
    const result = await client.search({ query: "dog", scope: "all", top_k: 10 });
    const hit = result.hits[0];
    const similar = await client.similar({ path: hit.file_path, chunk_index: hit.chunk_index!, scope: "all" });
    expect(similar.path).toBe(hit.file_path);
    expect(similar.count).toBe(similar.hits.length);
    expect(similar.hits.every((h) => h.file_path !== hit.file_path)).toBe(true);
    const context = await client.context(hit.file_path, hit.chunk_index!, 2);
    expect(context.found).toBe(true);
    expect(context.chunks.some((c) => c.chunk_index === hit.chunk_index)).toBe(true);
    const missing = await client.similar({ path: join(fixture.root, "nope.txt"), chunk_index: 0 }).catch((e) => e);
    expect(missing).toBeInstanceOf(ApiError);
    expect(missing.status).toBe(404);
    expect((await client.folderNotes()).contexts).toEqual([]);
  }, 120_000);

  it("Manage Watch reads, saves and checks the settings", async () => {
    const current = await client.watchConfig();
    expect(current.saved).toBe(true);
    expect(current.config.folders).toEqual([fixture.root]);
    expect(current.rules).toEqual([{ flag: "deny", path: join(fixture.root, "notes", "secret"), status: "missing" }]);

    const values = valuesFrom(current.config);
    const saved = await client.saveWatchConfig(
      formToConfig({ ...values, allow: "", deny: join(fixture.root, "notes", "hola.txt"), maxMinutes: "2" }),
    );
    expect(saved.config.max_minutes).toBe(2);
    expect(saved.rules[0].status).toBe("applies");

    const bad = await client.saveWatchConfig({ ...saved.config, folders: ["relative/path"] }).catch((e) => e);
    expect(bad).toBeInstanceOf(ApiError);
    expect(bad.status).toBe(400);
  });

  async function finish(job: WatchJob): Promise<WatchJob> {
    return waitFor(
      `job ${job.id}`,
      async () => {
        const current = await client.watchRun();
        return current && current.id === job.id && current.state !== "running" ? current : undefined;
      },
      240_000,
    );
  }

  it("Dry Run plans without indexing, and cancel answers 404 when nothing runs", async () => {
    const job = await finish(await client.startWatchRun(true));
    expect(job.state).toBe("finished");
    expect(job.result?.dry_run).toBe(true);
    expect(job.result?.files_discovered).toBe(4); // hola.txt is denied now
    const cancel = await client.cancelWatchRun().catch((e) => e);
    expect(cancel).toBeInstanceOf(ApiError);
    expect(cancel.status).toBe(404);
  }, 300_000);

  it("Run Now indexes, and Watch Status and the widget summary report it", async () => {
    const job = await finish(await client.startWatchRun(false));
    expect(job.state, job.stderr_tail ?? "").toBe("finished");

    const summary = await client.watchSummary();
    expect(summary.state).toBe("idle");
    expect(summary.last_run?.state).toBe("finished");
    expect(summary.last_run?.trigger).toBe("server");
    expect(summary.files_indexed).toBeGreaterThanOrEqual(4);

    const status = await client.watchStatus();
    expect(status.running).toBe(false);
    expect(status.index.exists).toBe(true);
    expect(status.folders[0].path).toBe(fixture.root);
    expect(status.folders[0].files_indexed).toBeGreaterThanOrEqual(4);
    expect(status.job?.id).toBe(job.id);
  }, 300_000);

  it("Model Info can unload the model", async () => {
    await client.search({ query: "cat", scope: "all", top_k: 1 });
    expect((await client.health()).loaded).toBe(true);
    const after = await client.unload();
    expect(after.loaded).toBe(false);
  }, 120_000);
});
