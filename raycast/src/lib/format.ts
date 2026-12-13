/** Plain helpers for labels and markdown. No Raycast imports, so they're unit-tested under Node. */

import type { ContextChunk, FolderNote, SearchHit, WatchRunStats } from "./api";

const KIND_LABELS: Record<string, string> = {
  doc: "Document",
  pdf: "PDF",
  html: "Web page",
  code: "Code",
  image: "Photo",
  video: "Video",
  audio: "Audio",
  ts: "Transcript",
  folder: "Folder",
};

export function kindLabel(kind: string | null | undefined): string {
  if (!kind) return "File";
  return KIND_LABELS[kind] ?? kind.charAt(0).toUpperCase() + kind.slice(1);
}

/** Kinds whose text parts are located by line. */
const TEXT_KINDS = new Set(["doc", "code", "html", "ts"]);

/** "0:42" or "1:02:03" for seconds. */
export function formatTimestamp(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const two = (n: number) => String(n).padStart(2, "0");
  return h > 0 ? `${h}:${two(m)}:${two(s)}` : `${m}:${two(s)}`;
}

/** Where in the file a hit is: "Page 3", "Pages 3–4", "0:42", "Lines 10–20", or null. */
export function hitLocation(
  hit: Pick<SearchHit, "kind" | "centering_bucket" | "loc_start" | "loc_end">,
): string | null {
  const { loc_start: start, loc_end: end } = hit;
  if (start === null || start === undefined) return null;
  const timed = hit.kind === "video" || hit.kind === "audio" || hit.centering_bucket === "audio";
  if (timed) {
    return end !== null && end !== undefined && end > start
      ? `${formatTimestamp(start)}–${formatTimestamp(end)}`
      : formatTimestamp(start);
  }
  if (hit.kind === "pdf") {
    if (start < 1) return null;
    return end !== null && end !== undefined && end > start ? `Pages ${start}–${end}` : `Page ${start}`;
  }
  if (TEXT_KINDS.has(hit.kind) && (hit.centering_bucket === "text" || !hit.centering_bucket) && start >= 1) {
    const first = Math.floor(start);
    const last = end !== null && end !== undefined ? Math.floor(end) : first;
    return last > first ? `Lines ${first}–${last}` : `Line ${first}`;
  }
  return null;
}

/** A score as a short percentage-like number, e.g. 0.613 → "0.61". */
export function formatScore(score: number): string {
  return Number.isFinite(score) ? score.toFixed(2) : "–";
}

/** Replaces the home folder with "~" for shorter subtitles. */
export function shortenPath(path: string, home: string): string {
  if (!home) return path;
  const sep = path.includes("\\") ? "\\" : "/";
  const trimmedHome = home.replace(/[\\/]+$/, "");
  if (path === trimmedHome) return "~";
  if (path.startsWith(trimmedHome + sep)) return "~" + path.slice(trimmedHome.length);
  return path;
}

/** Escapes text so markdown doesn't treat it as formatting. */
export function escapeMarkdown(text: string): string {
  return text.replace(/([\\`*_{}[\]()#+!|<>~])/g, "\\$1");
}

/** A preview as a markdown block quote, kept to a sensible length. */
export function quotePreview(text: string, maxChars = 1500): string {
  const cleaned = text.replace(/\r\n?/g, "\n").trim();
  const clipped = cleaned.length > maxChars ? cleaned.slice(0, maxChars).trimEnd() + " …" : cleaned;
  if (!clipped) return "";
  return clipped
    .split("\n")
    .map((line) => `> ${escapeMarkdown(line)}`)
    .join("\n");
}

/** A `file://` URL for an image in Raycast markdown, with an optional height hint. */
export function markdownImage(filePath: string, alt: string, height?: number): string {
  const url = fileUrl(filePath) + (height ? `?raycast-height=${height}` : "");
  return `![${escapeMarkdown(alt)}](${url})`;
}

/** `file://` URL for an absolute path on macOS or Windows, percent-encoding what needs it. */
export function fileUrl(filePath: string): string {
  let p = filePath.replace(/\\/g, "/");
  if (/^[A-Za-z]:\//.test(p)) p = "/" + p;
  return (
    "file://" +
    p
      .split("/")
      .map((part, i) => (i === 1 && /^[A-Za-z]:$/.test(part) ? part : encodeURIComponent(part)))
      .join("/")
  );
}

/** Markdown for a hit's detail pane: picture (if any), matching passage and folder notes. */
export function hitMarkdown(hit: SearchHit, thumbnailPath?: string | null): string {
  const parts: string[] = [];
  if (thumbnailPath) parts.push(markdownImage(thumbnailPath, hit.file_name, 180));
  const where = hitLocation(hit);
  parts.push(`### ${escapeMarkdown(hit.file_name)}${where ? ` · ${where}` : ""}`);
  const quote = quotePreview(hit.preview);
  if (quote) parts.push(quote);
  if (!hit.exists) parts.push("_This file isn't there any more. Watch removes it on its next run._");
  return parts.join("\n\n");
}

export function notesMarkdown(notes: FolderNote[]): string {
  return notes.map((n) => `- **${escapeMarkdown(n.path_prefix)}**: ${escapeMarkdown(n.description)}`).join("\n");
}

/** Markdown for the chunks around a hit, the hit itself marked. */
export function contextMarkdown(
  fileName: string,
  kind: string | null,
  chunks: ContextChunk[],
  focus: number,
  notes: FolderNote[],
): string {
  const parts = [`# ${escapeMarkdown(fileName)}`];
  if (notes.length) parts.push(notesMarkdown(notes));
  for (const chunk of chunks) {
    const where = hitLocation({ ...chunk, kind: kind ?? "" });
    const label = `${chunk.chunk_index === focus ? "**Match** · " : ""}Part ${chunk.chunk_index + 1}${where ? ` · ${where}` : ""}`;
    parts.push(`---\n\n${label}\n\n${quotePreview(chunk.preview, 3000) || "_(no text)_"}`);
  }
  return parts.join("\n\n");
}

/** "just now", "5 min ago", "3 h ago", "2 days ago", or a date for older times. */
export function relativeTime(iso: string | null | undefined, now: Date = new Date()): string | null {
  if (!iso) return null;
  const then = new Date(iso);
  if (Number.isNaN(then.getTime())) return null;
  const seconds = Math.round((now.getTime() - then.getTime()) / 1000);
  if (seconds < 0) return "just now";
  if (seconds < 45) return "just now";
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours} h ago`;
  const days = Math.round(hours / 24);
  if (days < 14) return days === 1 ? "yesterday" : `${days} days ago`;
  return then.toLocaleDateString();
}

export function formatDuration(seconds: number | null | undefined): string | null {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return null;
  if (seconds < 1) return "under a second";
  if (seconds < 60) return `${Math.round(seconds)} s`;
  const minutes = Math.floor(seconds / 60);
  const rest = Math.round(seconds % 60);
  return rest ? `${minutes} min ${rest} s` : `${minutes} min`;
}

export function formatCount(n: number | null | undefined): string {
  return typeof n === "number" && Number.isFinite(n) ? n.toLocaleString("en-US") : "–";
}

const RUN_STATE_LABELS: Record<string, string> = {
  running: "Running",
  finished: "Finished",
  failed: "Failed",
  cancelled: "Cancelled",
  interrupted: "Stopped early",
};

export function runStateLabel(state: string | null | undefined): string {
  if (!state) return "Never run";
  return RUN_STATE_LABELS[state] ?? state;
}

/** One line about a Watch run, e.g. "Finished 5 min ago · 12 files scanned · 30 parts embedded". */
export function runSummaryLine(run: WatchRunStats | null | undefined, now: Date = new Date()): string {
  if (!run) return "Watch hasn't run yet";
  const when = relativeTime(run.state === "running" ? run.started_at : (run.finished_at ?? run.started_at), now);
  const bits = [`${runStateLabel(run.state)}${when ? ` ${run.state === "running" ? "since " + when : when}` : ""}`];
  if (typeof run.files_scanned === "number") bits.push(`${formatCount(run.files_scanned)} files scanned`);
  if (typeof run.chunks_embedded === "number") bits.push(`${formatCount(run.chunks_embedded)} parts embedded`);
  if (run.held) bits.push("waited");
  if (run.timed_out) bits.push("hit the time cap");
  return bits.join(" · ");
}

/** Megabytes as "512 MB" or "1.4 GB". */
export function formatMegabytes(mb: number | null | undefined): string | null {
  if (mb === null || mb === undefined || !Number.isFinite(mb)) return null;
  return mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${Math.round(mb)} MB`;
}

/** Lines of text into a clean list of paths, dropping blanks and repeats. */
export function parsePathLines(text: string): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || seen.has(line)) continue;
    seen.add(line);
    out.push(line);
  }
  return out;
}
