import {
  Action,
  ActionPanel,
  Alert,
  Color,
  confirmAlert,
  Detail,
  Icon,
  Keyboard,
  List,
  showToast,
  Toast,
  useNavigation,
} from "@raycast/api";
import { usePromise } from "@raycast/utils";
import { homedir } from "node:os";
import { useEffect, useMemo } from "react";

import { ProblemActions } from "./components/ProblemActions";
import type { Egemma2Client, WatchJob, WatchRunStats } from "./lib/api";
import {
  formatCount,
  formatDuration,
  relativeTime,
  runStateLabel,
  runSummaryLine,
  shortenPath,
  escapeMarkdown,
} from "./lib/format";
import { describeError, getClient, revealTitle } from "./lib/raycast";
import { shortcut } from "./lib/shortcuts";
import ManageWatch from "./manage-watch";

const HOME = homedir();

async function loadStatus(client: Egemma2Client) {
  const [status, summary] = await Promise.all([client.watchStatus(), client.watchSummary()]);
  return { status, summary };
}

export default function WatchStatus() {
  const client = useMemo(() => {
    try {
      return getClient();
    } catch {
      return null;
    }
  }, []);
  const { data, isLoading, error, revalidate } = usePromise(async () => loadStatus(client ?? getClient()), []);

  const job = data?.status.job ?? null;
  const busy = job?.state === "running" || data?.summary.state === "running";

  // Poll while a run is going, so the list follows it.
  useEffect(() => {
    if (!busy) return;
    const timer = setInterval(revalidate, 1500);
    return () => clearInterval(timer);
  }, [busy, revalidate]);

  const problem = error ? describeError(error) : null;
  if (problem || !client) {
    return (
      <List isLoading={isLoading}>
        <List.EmptyView
          icon={problem?.kind === "offline" ? Icon.Plug : Icon.Warning}
          title={problem?.title ?? "Loading…"}
          description={problem?.description}
          actions={<ProblemActions onRetry={revalidate} />}
        />
      </List>
    );
  }

  const status = data?.status;
  const summary = data?.summary;
  const run = summary?.last_run ?? null;
  const actions = (extra?: React.ReactNode) => (
    <RunActions client={client} job={job} busy={!!busy} onChange={revalidate}>
      {extra}
    </RunActions>
  );

  return (
    <List isLoading={isLoading} searchBarPlaceholder="Filter folders and rules">
      {status && summary ? (
        <>
          <List.Section title="Watch">
            <List.Item
              title={
                busy ? "Watch is running" : summary.state === "never_run" ? "Watch hasn't run yet" : "Watch is idle"
              }
              subtitle={runSummaryLine(run)}
              icon={
                busy
                  ? { source: Icon.CircleProgress50, tintColor: Color.Blue }
                  : run?.state === "failed" || run?.state === "interrupted"
                    ? { source: Icon.XMarkCircle, tintColor: Color.Red }
                    : { source: Icon.CheckCircle, tintColor: Color.Green }
              }
              accessories={[{ text: `${formatCount(summary.files_indexed)} files indexed` }]}
              actions={actions(
                run ? (
                  <Action.Push title="Show Last Run" icon={Icon.Document} target={<RunDetail run={run} />} />
                ) : null,
              )}
            />
            {job ? <JobItem job={job} actions={actions()} /> : null}
            <List.Item
              title="Index"
              subtitle={shortenPath(status.index.db_path, HOME)}
              icon={Icon.HardDrive}
              accessories={
                status.index.exists
                  ? [
                      { text: `${formatCount(status.index.files)} files` },
                      { text: `${formatCount(status.index.chunks)} parts` },
                    ]
                  : [{ tag: { value: "not made yet", color: Color.Orange } }]
              }
              actions={actions(
                status.index.exists ? <Action.ShowInFinder title={revealTitle} path={status.index.db_path} /> : null,
              )}
            />
          </List.Section>
          {summary.problems.length ? (
            <List.Section title="Problems">
              {summary.problems.map((p, i) => (
                <List.Item
                  key={i}
                  title={p}
                  icon={{ source: Icon.Warning, tintColor: Color.Orange }}
                  actions={actions(<Action.CopyToClipboard title="Copy Problem" content={p} />)}
                />
              ))}
            </List.Section>
          ) : null}
          <List.Section title="Folders" subtitle={status.config_saved ? undefined : "defaults, not saved yet"}>
            {status.folders.map((f) => (
              <List.Item
                key={f.path}
                title={shortenPath(f.path, HOME)}
                icon={f.exists ? { fileIcon: f.path } : { source: Icon.Folder, tintColor: Color.SecondaryText }}
                accessories={[
                  f.exists
                    ? { text: `${formatCount(f.files_indexed)} files` }
                    : { tag: { value: "missing", color: Color.Red } },
                ]}
                actions={actions(
                  <>
                    <Action.Open title="Open Folder" target={f.path} />
                    <Action.ShowInFinder title={revealTitle} path={f.path} />
                  </>,
                )}
              />
            ))}
          </List.Section>
          {status.rules.length ? (
            <List.Section title="Rules">
              {status.rules.map((r) => (
                <List.Item
                  key={`${r.flag}:${r.path}`}
                  title={shortenPath(r.path, HOME)}
                  icon={
                    r.flag === "allow"
                      ? { source: Icon.CheckCircle, tintColor: Color.Green }
                      : { source: Icon.MinusCircle, tintColor: Color.Red }
                  }
                  subtitle={r.flag === "allow" ? "Allow" : "Deny"}
                  accessories={
                    r.status === "applies"
                      ? []
                      : [
                          {
                            tag: {
                              value: r.status === "missing" ? "path not found" : "outside watched folders",
                              color: Color.Orange,
                            },
                          },
                        ]
                  }
                  actions={actions()}
                />
              ))}
            </List.Section>
          ) : null}
        </>
      ) : null}
    </List>
  );
}

function JobItem(props: { job: WatchJob; actions: React.ReactNode }) {
  const { job } = props;
  const label = job.dry_run ? "Dry run" : "Run started here";
  const when = relativeTime(job.state === "running" ? job.started_at : (job.finished_at ?? job.started_at));
  const found = job.result?.files_discovered;
  const files = job.dry_run && typeof found === "number" ? found : null;
  return (
    <List.Item
      title={`${label}: ${runStateLabel(job.state)}`}
      subtitle={[when, files !== null ? `${formatCount(files)} files would be indexed` : null, job.error]
        .filter(Boolean)
        .join(" · ")}
      icon={job.state === "running" ? Icon.CircleProgress50 : job.state === "failed" ? Icon.XMarkCircle : Icon.Clock}
      actions={props.actions}
    />
  );
}

function RunActions(props: {
  client: Egemma2Client;
  job: WatchJob | null;
  busy: boolean;
  onChange: () => void;
  children?: React.ReactNode;
}) {
  const { client, job } = props;
  const { push } = useNavigation();

  async function start(dryRun: boolean) {
    const toast = await showToast({
      style: Toast.Style.Animated,
      title: dryRun ? "Starting a dry run…" : "Starting Watch…",
    });
    try {
      await client.startWatchRun(dryRun);
      toast.style = Toast.Style.Success;
      toast.title = dryRun ? "Dry run started" : "Watch started";
      toast.message = dryRun ? "Nothing is indexed in a dry run." : undefined;
    } catch (error) {
      const problem = describeError(error);
      toast.style = Toast.Style.Failure;
      toast.title = dryRun ? "Couldn't start the dry run" : "Couldn't start Watch";
      toast.message = problem.description;
    }
    props.onChange();
  }

  async function cancel() {
    const confirmed = await confirmAlert({
      title: "Stop this Watch run?",
      message: "What it has indexed so far stays. The next run picks up the rest.",
      primaryAction: { title: "Stop Run", style: Alert.ActionStyle.Destructive },
    });
    if (!confirmed) return;
    try {
      await client.cancelWatchRun();
      await showToast({ style: Toast.Style.Success, title: "Watch run stopped" });
    } catch (error) {
      await showToast({
        style: Toast.Style.Failure,
        title: "Couldn't stop it",
        message: describeError(error).description,
      });
    }
    props.onChange();
  }

  return (
    <ActionPanel>
      <ActionPanel.Section>
        {props.children}
        {!props.busy ? (
          <>
            <Action title="Run Now" icon={Icon.Play} shortcut={shortcut("enter")} onAction={() => start(false)} />
            <Action title="Dry Run" icon={Icon.Eye} shortcut={shortcut("enter", true)} onAction={() => start(true)} />
          </>
        ) : null}
        {job?.state === "running" ? (
          <Action title="Stop Run" icon={Icon.Stop} style={Action.Style.Destructive} onAction={cancel} />
        ) : null}
        {job?.dry_run && job.state === "finished" && job.result ? (
          <Action
            title="Show Dry Run Plan"
            icon={Icon.List}
            shortcut={shortcut("o", true)}
            onAction={() => push(<DryRunPlan job={job} />)}
          />
        ) : null}
      </ActionPanel.Section>
      <ActionPanel.Section>
        <Action.Push
          title="Manage Watch"
          icon={Icon.Gear}
          shortcut={shortcut("m", true)}
          target={<ManageWatch onSaved={props.onChange} />}
        />
        <Action
          title="Refresh"
          icon={Icon.ArrowClockwise}
          shortcut={Keyboard.Shortcut.Common.Refresh}
          onAction={props.onChange}
        />
      </ActionPanel.Section>
    </ActionPanel>
  );
}

function RunDetail(props: { run: WatchRunStats }) {
  const { run } = props;
  const quarantined = run.quarantined_files ?? [];
  const markdown = [
    `# Last Watch run`,
    runSummaryLine(run),
    quarantined.length
      ? `## Set aside\n\nThese couldn't be read. Watch tries them again once they change.\n\n${quarantined
          .map((p) => `- ${escapeMarkdown(p)}`)
          .join("\n")}`
      : "",
    run.missing_audio_tools?.length
      ? `## Waiting for ffmpeg\n\n${formatCount(run.audio_waiting_files)} audio or video files wait for ${run.missing_audio_tools.join(", ")}.`
      : "",
  ]
    .filter(Boolean)
    .join("\n\n");
  return (
    <Detail
      markdown={markdown}
      metadata={
        <Detail.Metadata>
          <Detail.Metadata.Label title="State" text={runStateLabel(run.state)} />
          <Detail.Metadata.Label
            title="Started by"
            text={run.trigger === "server" ? "Raycast or the server" : "Schedule or command line"}
          />
          <Detail.Metadata.Label title="Started" text={relativeTime(run.started_at) ?? "–"} />
          <Detail.Metadata.Label title="Took" text={formatDuration(run.duration_seconds) ?? "–"} />
          <Detail.Metadata.Separator />
          <Detail.Metadata.Label title="Files scanned" text={formatCount(run.files_scanned)} />
          <Detail.Metadata.Label title="Parts embedded" text={formatCount(run.chunks_embedded)} />
          <Detail.Metadata.Label title="Parts filled in" text={formatCount(run.chunks_backfilled)} />
          <Detail.Metadata.Label title="Files removed" text={formatCount(run.files_deleted)} />
          <Detail.Metadata.Label title="Files set aside" text={formatCount(run.files_quarantined)} />
          {run.held ? <Detail.Metadata.Label title="Waited" text={run.hold_reason ?? "yes"} /> : null}
          {run.timed_out ? <Detail.Metadata.Label title="Time cap" text="Reached; the next run carries on" /> : null}
        </Detail.Metadata>
      }
    />
  );
}

function DryRunPlan(props: { job: WatchJob }) {
  const result = props.job.result ?? {};
  const list = (key: string) => (Array.isArray(result[key]) ? (result[key] as unknown[]).map(String) : []);
  const roots = list("roots");
  const skips = result.discovery_skips && typeof result.discovery_skips === "object" ? result.discovery_skips : {};
  const skipLines = Object.entries(skips as Record<string, unknown>)
    .filter(([, n]) => typeof n === "number" && n > 0)
    .map(([why, n]) => `- ${escapeMarkdown(why.replace(/_/g, " "))}: ${formatCount(n as number)}`);
  const notes = Array.isArray(result.allow_notes)
    ? (result.allow_notes as { path?: unknown; reason?: unknown }[]).map(
        (n) =>
          `- ${escapeMarkdown(shortenPath(String(n.path ?? ""), HOME))}: ${escapeMarkdown(String(n.reason ?? ""))}`,
      )
    : [];
  const markdown = [
    "# Dry run",
    `Watch would look at **${formatCount(result.files_discovered as number)}** files. Nothing was indexed.`,
    roots.length ? `## Folders\n\n${roots.map((r) => `- ${escapeMarkdown(shortenPath(r, HOME))}`).join("\n")}` : "",
    skipLines.length ? `## Skipped\n\n${skipLines.join("\n")}` : "",
    notes.length ? `## Rule notes\n\n${notes.join("\n")}` : "",
  ]
    .filter(Boolean)
    .join("\n\n");
  return (
    <Detail
      navigationTitle="Dry Run Plan"
      markdown={markdown}
      actions={
        <ActionPanel>
          <Action.CopyToClipboard title="Copy Plan as JSON" content={JSON.stringify(result, null, 2)} />
        </ActionPanel>
      }
    />
  );
}
