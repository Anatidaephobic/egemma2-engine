import { environment, getPreferenceValues } from "@raycast/api";
import { join } from "node:path";

import { ApiError, BadServerUrlError, Egemma2Client, Scope, ServerUnavailableError } from "./api";

export function preferences(): Preferences {
  return getPreferenceValues<Preferences>();
}

export function getClient(): Egemma2Client {
  return new Egemma2Client(preferences().serverUrl);
}

export function searchScope(): Scope {
  const scope = preferences().scope;
  return scope === "code" || scope === "all" ? scope : "personal";
}

export function thumbnailDir(): string {
  return join(environment.supportPath, "thumbnails");
}

export const isWindows = process.platform === "win32";
export const revealTitle = isWindows ? "Show in Explorer" : "Show in Finder";
export const START_COMMAND = "egemma2 serve";

export type ProblemKind = "offline" | "bad-url" | "model-mismatch" | "no-index" | "other";

/** What went wrong, in words for an empty view or a toast. */
export function describeError(error: unknown): { kind: ProblemKind; title: string; description: string } {
  if (error instanceof ServerUnavailableError) {
    return {
      kind: "offline",
      title: "egemma2 isn't running",
      description: `Nothing answered at ${error.baseUrl}. Start the server with \`${START_COMMAND}\`, or change the Server URL in the extension's preferences.`,
    };
  }
  if (error instanceof BadServerUrlError) {
    return { kind: "bad-url", title: "Server URL needs fixing", description: error.message };
  }
  if (error instanceof ApiError) {
    if (error.status === 409 && /index was built with/i.test(error.detail)) {
      return { kind: "model-mismatch", title: "The index doesn't match the server's model", description: error.detail };
    }
    if (error.status === 409 && /no vector/i.test(error.detail)) {
      return { kind: "other", title: "Nothing to compare yet", description: error.detail };
    }
    if (error.status === 403) {
      return {
        kind: "bad-url",
        title: "egemma2 refused the request",
        description: `${error.detail}. Use 127.0.0.1, localhost or [::1] in the Server URL.`,
      };
    }
    if (error.status === 404 && /index|database|db/i.test(error.detail)) {
      return { kind: "no-index", title: "No index yet", description: error.detail };
    }
    return { kind: "other", title: `egemma2 answered with an error (${error.status})`, description: error.detail };
  }
  if (error instanceof Error && (error.name === "TimeoutError" || error.name === "AbortError")) {
    return {
      kind: "other",
      title: "egemma2 took too long",
      description: "The model may still be loading. Try again in a moment.",
    };
  }
  return { kind: "other", title: "Something went wrong", description: String(error) };
}
