import { Action, ActionPanel, Icon, launchCommand, LaunchType, showHUD, Widget } from "@raycast/api";
import { useCallback, useEffect, useState } from "react";

import type { WatchSummary } from "../lib/api";
import { formatCount, relativeTime, runStateLabel } from "../lib/format";
import { describeError, getClient, START_COMMAND } from "../lib/raycast";

/** How often the card refreshes while it's on screen. The manifest interval covers hidden refreshes. */
const VISIBLE_REFRESH_MS = 15_000;

type State =
  { kind: "loading" } | { kind: "ok"; summary: WatchSummary } | { kind: "problem"; title: string; subtitle: string };

export default function WatchWidget() {
  const [state, setState] = useState<State>({ kind: "loading" });

  const load = useCallback(async () => {
    try {
      setState({ kind: "ok", summary: await getClient().watchSummary() });
    } catch (error) {
      const problem = describeError(error);
      setState({
        kind: "problem",
        title: problem.title,
        subtitle: problem.kind === "offline" ? `Start it with ${START_COMMAND}` : problem.description,
      });
    }
  }, []);

  useEffect(() => {
    load();
    const timer = setInterval(load, VISIBLE_REFRESH_MS);
    return () => clearInterval(timer);
  }, [load]);

  async function runNow() {
    try {
      await getClient().startWatchRun(false);
      await showHUD("Watch started");
    } catch (error) {
      await showHUD(describeError(error).title);
    }
    load();
  }

  const openStatus = () => launchCommand({ name: "watch-status", type: LaunchType.UserInitiated });
  const actions = (
    <ActionPanel>
      <Action title="Open Watch Status" icon={Icon.List} onAction={openStatus} />
      {state.kind === "ok" && state.summary.state !== "running" ? (
        <Action title="Run Watch Now" icon={Icon.Play} onAction={runNow} />
      ) : null}
      <Action title="Refresh" icon={Icon.ArrowClockwise} onAction={load} />
    </ActionPanel>
  );

  if (state.kind !== "ok") {
    return (
      <Widget.Stats isLoading={state.kind === "loading"} actions={actions}>
        {state.kind === "problem" ? <Widget.EmptyState title={state.title} subtitle={state.subtitle} /> : null}
      </Widget.Stats>
    );
  }

  const { summary } = state;
  const run = summary.last_run;
  const when = relativeTime(run?.finished_at ?? run?.started_at);
  const problems = summary.problems.length;
  return (
    <Widget.Stats isLoading={false} actions={actions}>
      <Widget.Stats.Item
        id="files"
        title="Files indexed"
        value={formatCount(summary.files_indexed)}
        actions={<Action title="Open Watch Status" icon={Icon.List} onAction={openStatus} />}
      />
      <Widget.Stats.Item
        id="last-run"
        title={summary.state === "running" ? "Running now" : `Last run${when ? `, ${when}` : ""}`}
        value={
          summary.state === "never_run"
            ? "Never run"
            : summary.state === "running"
              ? "Running"
              : runStateLabel(run?.state)
        }
        tooltip={
          run && typeof run.files_scanned === "number"
            ? `${formatCount(run.files_scanned)} files scanned, ${formatCount(run.chunks_embedded)} parts embedded`
            : undefined
        }
        actions={<Action title="Open Watch Status" icon={Icon.List} onAction={openStatus} />}
      />
      <Widget.Stats.Item
        id="problems"
        title={problems === 1 ? "Problem" : "Problems"}
        value={String(problems)}
        tooltip={problems ? summary.problems.join("\n") : "Nothing needs attention"}
        actions={<Action title="Open Watch Status" icon={Icon.List} onAction={openStatus} />}
      />
    </Widget.Stats>
  );
}
