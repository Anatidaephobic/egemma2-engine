/**
 * A small client for the egemma2 server (`egemma2 serve`, see docs/SERVER_API.md).
 *
 * This file has no Raycast imports, so the unit and server tests can use it under plain Node.
 * Node's fetch sends no `Origin` header and sets `Host` from the URL, which is what the server's
 * local-only checks want.
 */

export const DEFAULT_SERVER_URL = "http://127.0.0.1:8174";

export type Scope = "personal" | "code" | "all";

export type ThumbnailKind = "image" | "video_frame" | "pdf_page";

export interface FolderNote {
  path_prefix: string;
  description: string;
}

export interface SearchHit {
  rank: number;
  file_path: string;
  file_name: string;
  folder: string;
  exists: boolean;
  scope: string;
  kind: string;
  centering_bucket: string | null;
  score: number;
  z: number;
  z_dir: number;
  z_eff: number;
  cov: number;
  weak: boolean;
  chunk_index: number | null;
  loc_start: number | null;
  loc_end: number | null;
  preview: string;
  contexts: FolderNote[];
  matched_terms: string[];
  is_lookup: boolean;
  metadata: Record<string, unknown>;
  thumbnail: ThumbnailKind | null;
  thumbnail_url: string | null;
}

export interface SearchResponse {
  query: string | null;
  dim: number;
  count: number;
  hits: SearchHit[];
}

/** Find Similar answers with the chunk it started from instead of a query. */
export interface SimilarResponse {
  path: string;
  chunk_index: number;
  count: number;
  hits: SearchHit[];
}

export interface SearchRequest {
  query?: string | null;
  image?: string | null;
  audio?: string | null;
  video?: string | null;
  modalities?: string[] | null;
  formats?: string[] | null;
  scope?: Scope;
  top_k?: number;
  min_z?: number | null;
  languages?: string[] | null;
  roles?: string[] | null;
  exclude_noise?: boolean;
  confident_only?: boolean;
  group_by_file?: boolean;
  with_thumbnail_only?: boolean;
}

export interface SimilarRequest {
  path: string;
  chunk_index: number;
  modalities?: string[] | null;
  scope?: Scope;
  top_k?: number;
  include_same_file?: boolean;
  with_thumbnail_only?: boolean;
}

export interface ContextChunk {
  chunk_index: number;
  centering_bucket: string | null;
  loc_start: number | null;
  loc_end: number | null;
  preview: string;
  metadata: Record<string, unknown>;
}

export interface ContextResponse {
  path: string;
  chunk_index: number;
  window: number;
  found: boolean;
  scope: string | null;
  kind: string | null;
  contexts: FolderNote[];
  chunks: ContextChunk[];
}

export interface Health {
  status: string;
  model_id: string;
  loaded: boolean;
  active_mode: string | null;
  load_seconds: number | null;
  backend: string;
  device?: string;
  dtype?: string | null;
  active_mb?: number;
  peak_mb?: number;
  cache_mb?: number;
  mlx_active_mb?: number;
  mlx_peak_mb?: number;
  mlx_cache_mb?: number;
  idle_timeout_seconds?: number;
  api_version: string;
  db_path: string;
}

export interface WatchConfig {
  version: number;
  folders: string[];
  allow: string[];
  deny: string[];
  include: string[];
  scope: "personal" | "code";
  max_minutes: number;
  on_battery: boolean;
}

export interface WatchRule {
  flag: "allow" | "deny";
  path: string;
  status: "applies" | "outside_roots" | "missing";
}

export interface WatchConfigResponse {
  path: string;
  saved: boolean;
  config: WatchConfig;
  rules: WatchRule[];
}

export interface WatchRunStats {
  state: string;
  trigger?: string;
  started_at?: string | null;
  finished_at?: string | null;
  duration_seconds?: number | null;
  files_scanned?: number;
  chunks_embedded?: number;
  chunks_backfilled?: number;
  files_deleted?: number;
  files_quarantined?: number;
  quarantined_files?: string[];
  audio_waiting_files?: number;
  missing_audio_tools?: string[];
  timed_out?: boolean;
  held?: boolean;
  hold_reason?: string | null;
  error?: string | null;
  [key: string]: unknown;
}

export interface WatchSummary {
  state: "running" | "idle" | "never_run";
  files_indexed: number;
  last_run: WatchRunStats | null;
  problems: string[];
}

export interface WatchJob {
  id: string;
  dry_run: boolean;
  state: "running" | "finished" | "failed" | "cancelled";
  started_at: string | null;
  finished_at: string | null;
  exit_code: number | null;
  result: Record<string, unknown> | null;
  error: string | null;
  stderr_tail: string | null;
}

export interface WatchStatus {
  running: boolean;
  config_path: string;
  config_saved: boolean;
  config: WatchConfig;
  rules: WatchRule[];
  index: {
    db_path: string;
    exists: boolean;
    model_id?: string | null;
    dim?: number | null;
    files?: number;
    chunks?: number;
    vectors?: number;
  };
  folders: { path: string; exists: boolean; files_indexed: number }[];
  last_run: (WatchRunStats & { stats?: Record<string, unknown>; files_indexed?: number }) | null;
  job: WatchJob | null;
  problems: string[];
}

/** The server isn't answering at all: not started, wrong port, or still starting. */
export class ServerUnavailableError extends Error {
  readonly baseUrl: string;
  constructor(baseUrl: string, cause?: unknown) {
    super(`egemma2 isn't running at ${baseUrl}`);
    this.name = "ServerUnavailableError";
    this.baseUrl = baseUrl;
    if (cause !== undefined) (this as { cause?: unknown }).cause = cause;
  }
}

/** The server answered with an error status. `detail` is its readable message. */
export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;
  constructor(status: number, detail: string) {
    super(detail || `egemma2 answered with HTTP ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

/** The preference holds something that isn't a URL to this computer. */
export class BadServerUrlError extends Error {
  constructor(value: string) {
    super(`"${value}" isn't a local server address. Use something like ${DEFAULT_SERVER_URL}.`);
    this.name = "BadServerUrlError";
  }
}

const LOCAL_HOSTS = new Set(["127.0.0.1", "localhost", "[::1]"]);

/** Turns the Server URL preference into a base URL without a trailing slash. Only loopback hosts pass. */
export function normalizeServerUrl(value: string | undefined | null): string {
  const raw = (value ?? "").trim() || DEFAULT_SERVER_URL;
  const withScheme = /^[a-z]+:\/\//i.test(raw) ? raw : `http://${raw}`;
  let url: URL;
  try {
    url = new URL(withScheme);
  } catch {
    throw new BadServerUrlError(raw);
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") throw new BadServerUrlError(raw);
  if (!LOCAL_HOSTS.has(url.hostname.toLowerCase())) throw new BadServerUrlError(raw);
  const path = url.pathname.replace(/\/+$/, "");
  return `${url.protocol}//${url.host}${path}`;
}

/** FastAPI errors are `{detail: "text"}`, or `{detail: [...]}` for validation errors. */
export function errorDetail(body: unknown, status: number): string {
  if (body && typeof body === "object" && "detail" in body) {
    const detail = (body as { detail: unknown }).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      const parts = detail.map((d) => {
        if (d && typeof d === "object") {
          const loc = Array.isArray((d as { loc?: unknown }).loc)
            ? ((d as { loc: unknown[] }).loc.filter((p) => p !== "body").join(".") as string)
            : "";
          const msg = String((d as { msg?: unknown }).msg ?? "");
          return loc ? `${loc}: ${msg}` : msg;
        }
        return String(d);
      });
      return parts.filter(Boolean).join("; ");
    }
  }
  return `HTTP ${status}`;
}

function isConnectionError(error: unknown): boolean {
  if (!(error instanceof Error)) return false;
  const code = (error as { code?: string }).code ?? (error as { cause?: { code?: string } }).cause?.code;
  if (code && ["ECONNREFUSED", "ECONNRESET", "EHOSTUNREACH", "ENOTFOUND", "EADDRNOTAVAIL"].includes(code)) {
    return true;
  }
  return error.name === "TypeError" && /fetch failed/i.test(error.message);
}

export type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

export interface ClientOptions {
  fetch?: FetchLike;
  /** Milliseconds before a quick request (status, config) gives up. */
  timeoutMs?: number;
  /** Milliseconds before a search gives up. The first search after the model unloads loads it again. */
  searchTimeoutMs?: number;
}

export class Egemma2Client {
  readonly baseUrl: string;
  private readonly fetchImpl: FetchLike;
  private readonly timeoutMs: number;
  private readonly searchTimeoutMs: number;

  constructor(serverUrl?: string | null, options: ClientOptions = {}) {
    this.baseUrl = normalizeServerUrl(serverUrl);
    this.fetchImpl = options.fetch ?? ((input, init) => fetch(input, init));
    this.timeoutMs = options.timeoutMs ?? 15_000;
    this.searchTimeoutMs = options.searchTimeoutMs ?? 180_000;
  }

  url(pathAndQuery: string): string {
    return `${this.baseUrl}${pathAndQuery.startsWith("/") ? "" : "/"}${pathAndQuery}`;
  }

  private async send(
    method: string,
    pathAndQuery: string,
    body?: unknown,
    timeoutMs = this.timeoutMs,
    signal?: AbortSignal,
  ): Promise<Response> {
    const signals = [AbortSignal.timeout(timeoutMs)];
    if (signal) signals.push(signal);
    let response: Response;
    try {
      response = await this.fetchImpl(this.url(pathAndQuery), {
        method,
        headers: body === undefined ? { Accept: "application/json" } : { "Content-Type": "application/json" },
        body: body === undefined ? undefined : JSON.stringify(body),
        signal: AbortSignal.any(signals),
      });
    } catch (error) {
      if (isConnectionError(error)) throw new ServerUnavailableError(this.baseUrl, error);
      throw error;
    }
    if (!response.ok) {
      let parsed: unknown = undefined;
      try {
        parsed = await response.json();
      } catch {
        // not JSON
      }
      throw new ApiError(response.status, errorDetail(parsed, response.status));
    }
    return response;
  }

  private async json<T>(
    method: string,
    pathAndQuery: string,
    body?: unknown,
    timeoutMs?: number,
    signal?: AbortSignal,
  ): Promise<T> {
    const response = await this.send(method, pathAndQuery, body, timeoutMs, signal);
    return (await response.json()) as T;
  }

  health(): Promise<Health> {
    return this.json("GET", "/health");
  }

  unload(): Promise<Health & { status: string }> {
    return this.json("POST", "/v1/unload");
  }

  search(request: SearchRequest, signal?: AbortSignal): Promise<SearchResponse> {
    return this.json("POST", "/v1/search", request, this.searchTimeoutMs, signal);
  }

  similar(request: SimilarRequest, signal?: AbortSignal): Promise<SimilarResponse> {
    return this.json("POST", "/v1/search/similar", request, this.searchTimeoutMs, signal);
  }

  context(path: string, chunkIndex: number, window = 2): Promise<ContextResponse> {
    const query = new URLSearchParams({ path, chunk_index: String(chunkIndex), window: String(window) });
    return this.json("GET", `/v1/context?${query}`);
  }

  folderNotes(): Promise<{ contexts: FolderNote[] }> {
    return this.json("GET", "/v1/contexts");
  }

  /** The JPEG bytes of a hit's picture, at most `size` pixels on the long side. */
  async thumbnail(path: string, chunkIndex: number, size = 256): Promise<Uint8Array> {
    const query = new URLSearchParams({ path, chunk_index: String(chunkIndex), size: String(size) });
    const response = await this.send("GET", `/v1/thumbnail?${query}`, undefined, 60_000);
    return new Uint8Array(await response.arrayBuffer());
  }

  watchConfig(): Promise<WatchConfigResponse> {
    return this.json("GET", "/v1/watch/config");
  }

  saveWatchConfig(config: WatchConfig): Promise<WatchConfigResponse> {
    return this.json("PUT", "/v1/watch/config", config);
  }

  async resetWatchConfig(): Promise<void> {
    await this.send("DELETE", "/v1/watch/config");
  }

  watchStatus(): Promise<WatchStatus> {
    return this.json("GET", "/v1/watch/status");
  }

  watchSummary(): Promise<WatchSummary> {
    return this.json("GET", "/v1/watch/summary");
  }

  async startWatchRun(dryRun: boolean): Promise<WatchJob> {
    const body = await this.json<{ job: WatchJob }>("POST", "/v1/watch/run", { dry_run: dryRun });
    return body.job;
  }

  async watchRun(): Promise<WatchJob | null> {
    const body = await this.json<{ job: WatchJob | null }>("GET", "/v1/watch/run");
    return body.job;
  }

  async cancelWatchRun(): Promise<WatchJob | null> {
    const body = await this.json<{ job?: WatchJob | null }>("POST", "/v1/watch/run/cancel");
    return body.job ?? null;
  }
}
