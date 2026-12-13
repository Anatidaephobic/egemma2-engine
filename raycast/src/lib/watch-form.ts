import { homedir } from "node:os";
import { isAbsolute, join } from "node:path";

import type { WatchConfig } from "./api";
import { parsePathLines } from "./format";

export interface FormValues {
  folders: string[];
  allow: string;
  deny: string;
  includeSystem: boolean;
  includeApps: boolean;
  scope: string;
  maxMinutes: string;
  onBattery: boolean;
}

/** "~/x" → "<home>/x"; other paths unchanged. */
export function expandHome(path: string, home: string): string {
  if (path === "~") return home;
  if (path.startsWith("~/") || path.startsWith("~\\")) return join(home, path.slice(2));
  return path;
}

/** Turns the form into the saved-settings body the server takes. Throws with a readable message. */
export function formToConfig(values: FormValues, home: string = homedir()): WatchConfig {
  const folders = values.folders ?? [];
  if (!folders.length) throw new Error("Pick at least one folder for Watch to index.");
  const allow = parsePathLines(values.allow ?? "").map((p) => expandHome(p, home));
  const deny = parsePathLines(values.deny ?? "").map((p) => expandHome(p, home));
  const relative = [...allow, ...deny].filter((p) => !isAbsolute(p));
  if (relative.length) throw new Error(`Use full paths in the rules: ${relative.join(", ")}`);
  const both = allow.filter((p) => deny.includes(p));
  if (both.length) throw new Error(`A path can't be both allowed and denied: ${both.join(", ")}`);
  const minutesText = (values.maxMinutes ?? "").trim();
  const minutes = minutesText === "" ? 0 : Number(minutesText);
  if (!Number.isInteger(minutes) || minutes < 0) throw new Error("Time cap must be a whole number of minutes, or 0.");
  const include = [values.includeSystem ? "system" : null, values.includeApps ? "apps" : null].filter(
    (v): v is string => v !== null,
  );
  return {
    version: 1,
    folders,
    allow,
    deny,
    include,
    scope: values.scope === "code" ? "code" : "personal",
    max_minutes: minutes,
    on_battery: values.onBattery,
  };
}

export function valuesFrom(config: WatchConfig): FormValues {
  return {
    folders: config.folders ?? [],
    allow: (config.allow ?? []).join("\n"),
    deny: (config.deny ?? []).join("\n"),
    includeSystem: (config.include ?? []).includes("system"),
    includeApps: (config.include ?? []).includes("apps"),
    scope: config.scope ?? "personal",
    maxMinutes: String(config.max_minutes ?? 5),
    onBattery: !!config.on_battery,
  };
}
