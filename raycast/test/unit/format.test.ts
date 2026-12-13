import { describe, expect, it } from "vitest";

import {
  escapeMarkdown,
  fileUrl,
  formatDuration,
  formatMegabytes,
  formatTimestamp,
  hitLocation,
  parsePathLines,
  quotePreview,
  relativeTime,
  runSummaryLine,
  shortenPath,
} from "../../src/lib/format";
import { expandHome, formToConfig, valuesFrom } from "../../src/lib/watch-form";

describe("hitLocation", () => {
  it("names pages, times and lines", () => {
    expect(hitLocation({ kind: "pdf", centering_bucket: "composite_vision", loc_start: 3, loc_end: 3 })).toBe("Page 3");
    expect(hitLocation({ kind: "pdf", centering_bucket: "text", loc_start: 2, loc_end: 4 })).toBe("Pages 2–4");
    expect(hitLocation({ kind: "video", centering_bucket: "video", loc_start: 42, loc_end: 42 })).toBe("0:42");
    expect(hitLocation({ kind: "audio", centering_bucket: "audio", loc_start: 30, loc_end: 3725 })).toBe(
      "0:30–1:02:05",
    );
    expect(hitLocation({ kind: "doc", centering_bucket: "text", loc_start: 1, loc_end: 3 })).toBe("Lines 1–3");
    expect(hitLocation({ kind: "image", centering_bucket: "image", loc_start: null, loc_end: null })).toBeNull();
  });
});

describe("small formatters", () => {
  it("formats times, sizes and durations", () => {
    expect(formatTimestamp(3725)).toBe("1:02:05");
    expect(formatMegabytes(512.4)).toBe("512 MB");
    expect(formatMegabytes(1536)).toBe("1.5 GB");
    expect(formatDuration(41.2)).toBe("41 s");
    expect(formatDuration(125)).toBe("2 min 5 s");
  });

  it("shortens home paths on macOS and Windows", () => {
    expect(shortenPath("/Users/me/Documents/a.txt", "/Users/me")).toBe("~/Documents/a.txt");
    expect(shortenPath("/Users/meg/a.txt", "/Users/me")).toBe("/Users/meg/a.txt");
    expect(shortenPath("C:\\Users\\me\\Pictures", "C:\\Users\\me")).toBe("~\\Pictures");
  });

  it("builds file URLs that Raycast markdown can load", () => {
    expect(fileUrl("/Users/me/Library/Application Support/x/a b.jpg")).toBe(
      "file:///Users/me/Library/Application%20Support/x/a%20b.jpg",
    );
    expect(fileUrl("C:\\Users\\me\\AppData\\thumb.jpg")).toBe("file:///C:/Users/me/AppData/thumb.jpg");
  });

  it("keeps previews from turning into markdown", () => {
    expect(escapeMarkdown("# not a heading *x*")).toBe("\\# not a heading \\*x\\*");
    expect(quotePreview("line one\nline two")).toBe("> line one\n> line two");
    expect(quotePreview("a".repeat(20), 10)).toBe("> aaaaaaaaaa …");
  });

  it("says how long ago", () => {
    const now = new Date("2026-12-13T12:00:00Z");
    expect(relativeTime("2026-12-13T11:59:50Z", now)).toBe("just now");
    expect(relativeTime("2026-12-13T11:55:00Z", now)).toBe("5 min ago");
    expect(relativeTime("2026-12-13T09:00:00Z", now)).toBe("3 h ago");
    expect(relativeTime("2026-12-12T10:00:00Z", now)).toBe("yesterday");
    expect(relativeTime(null, now)).toBeNull();
  });

  it("sums up a run in one line", () => {
    const now = new Date("2026-12-13T12:00:00Z");
    expect(runSummaryLine(null, now)).toBe("Watch hasn't run yet");
    expect(
      runSummaryLine(
        { state: "finished", finished_at: "2026-12-13T11:55:00Z", files_scanned: 12, chunks_embedded: 1200 },
        now,
      ),
    ).toBe("Finished 5 min ago · 12 files scanned · 1,200 parts embedded");
  });
});

describe("Manage Watch form", () => {
  const base = valuesFrom({
    version: 1,
    folders: ["/Users/me/Documents"],
    allow: ["/Users/me/Documents/.notes"],
    deny: [],
    include: ["system"],
    scope: "personal",
    max_minutes: 5,
    on_battery: false,
  });

  it("round-trips saved settings", () => {
    expect(formToConfig(base, "/Users/me")).toEqual({
      version: 1,
      folders: ["/Users/me/Documents"],
      allow: ["/Users/me/Documents/.notes"],
      deny: [],
      include: ["system"],
      scope: "personal",
      max_minutes: 5,
      on_battery: false,
    });
  });

  it("cleans path lists and expands ~", () => {
    const config = formToConfig({ ...base, deny: "\n~/Documents/Private\n~/Documents/Private\n  \n" }, "/Users/me");
    expect(config.deny).toEqual(["/Users/me/Documents/Private"]);
    expect(parsePathLines("a\r\nb\n\na")).toEqual(["a", "b"]);
    expect(expandHome("~", "/h")).toBe("/h");
  });

  it("explains what's wrong", () => {
    expect(() => formToConfig({ ...base, folders: [] })).toThrow(/at least one folder/);
    expect(() => formToConfig({ ...base, deny: "Private" })).toThrow(/full paths/);
    expect(() => formToConfig({ ...base, deny: "/Users/me/Documents/.notes" })).toThrow(/both allowed and denied/);
    expect(() => formToConfig({ ...base, maxMinutes: "2.5" })).toThrow(/whole number/);
    expect(formToConfig({ ...base, maxMinutes: "" }).max_minutes).toBe(0);
  });
});
