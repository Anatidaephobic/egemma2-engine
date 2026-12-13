import { Action, ActionPanel, Color, Detail, Icon, Keyboard, List, showToast, Toast } from "@raycast/api";
import { usePromise } from "@raycast/utils";
import { homedir } from "node:os";

import { ProblemActions } from "./components/ProblemActions";
import type { Health } from "./lib/api";
import { formatDuration, formatMegabytes, shortenPath } from "./lib/format";
import { describeError, getClient } from "./lib/raycast";

/** Memory figures from either backend: MLX reports mlx_*, PyTorch reports process or GPU memory. */
export function memoryRows(h: Health): { title: string; text: string }[] {
  const rows: { title: string; text: string }[] = [];
  const add = (title: string, mb: number | undefined) => {
    const text = formatMegabytes(mb);
    if (text) rows.push({ title, text });
  };
  if (h.backend === "mlx") {
    add("Memory in use", h.mlx_active_mb);
    add("Peak memory", h.mlx_peak_mb);
    add("MLX cache", h.mlx_cache_mb);
  } else {
    const gpu = (h.device ?? "").startsWith("cuda");
    add(gpu ? "GPU memory in use" : "Process memory", h.active_mb);
    add(gpu ? "GPU peak" : "Peak process memory", h.peak_mb);
    add("GPU reserved", h.cache_mb);
  }
  return rows;
}

export default function ModelInfo() {
  const { data, isLoading, error, revalidate, mutate } = usePromise(() => getClient().health());

  async function unload() {
    const toast = await showToast({ style: Toast.Style.Animated, title: "Unloading the model…" });
    try {
      await mutate(getClient().unload(), { shouldRevalidateAfter: true });
      toast.style = Toast.Style.Success;
      toast.title = "Model unloaded";
      toast.message = "It loads again on the next search.";
    } catch (e) {
      toast.style = Toast.Style.Failure;
      toast.title = "Couldn't unload";
      toast.message = describeError(e).description;
    }
  }

  const problem = error ? describeError(error) : null;
  if (problem) {
    return (
      <List>
        <List.EmptyView
          icon={problem.kind === "offline" ? Icon.Plug : Icon.Warning}
          title={problem.title}
          description={problem.description}
          actions={<ProblemActions onRetry={revalidate} />}
        />
      </List>
    );
  }

  const h = data;
  const markdown = h
    ? [
        `# ${h.loaded ? "Model loaded" : "Model not loaded"}`,
        h.loaded
          ? `egemma2 has **${h.model_id}** in memory${h.active_mode ? ` (${h.active_mode} towers)` : ""}.`
          : `egemma2 loads **${h.model_id}** on the next search and unloads it after it sits idle.`,
      ].join("\n\n")
    : "";

  return (
    <Detail
      isLoading={isLoading}
      markdown={markdown}
      metadata={
        h ? (
          <Detail.Metadata>
            <Detail.Metadata.TagList title="State">
              <Detail.Metadata.TagList.Item
                text={h.loaded ? "Loaded" : "Not loaded"}
                color={h.loaded ? Color.Green : Color.SecondaryText}
              />
            </Detail.Metadata.TagList>
            <Detail.Metadata.Label title="Model" text={h.model_id} />
            <Detail.Metadata.Label
              title="Backend"
              text={[h.backend === "mlx" ? "MLX" : "PyTorch", h.device, h.dtype].filter(Boolean).join(" · ")}
            />
            {h.active_mode ? <Detail.Metadata.Label title="Towers loaded" text={h.active_mode} /> : null}
            {h.load_seconds ? (
              <Detail.Metadata.Label title="Load time" text={formatDuration(h.load_seconds) ?? "–"} />
            ) : null}
            {memoryRows(h).map((r) => (
              <Detail.Metadata.Label key={r.title} title={r.title} text={r.text} />
            ))}
            <Detail.Metadata.Separator />
            <Detail.Metadata.Label
              title="Unloads after idle"
              text={h.idle_timeout_seconds ? (formatDuration(h.idle_timeout_seconds) ?? "–") : "never"}
            />
            <Detail.Metadata.Label title="Index" text={shortenPath(h.db_path, homedir())} />
            <Detail.Metadata.Label title="API version" text={h.api_version} />
          </Detail.Metadata>
        ) : null
      }
      actions={
        <ActionPanel>
          {h?.loaded ? <Action title="Unload Model" icon={Icon.Eject} onAction={unload} /> : null}
          <Action
            title="Refresh"
            icon={Icon.ArrowClockwise}
            shortcut={Keyboard.Shortcut.Common.Refresh}
            onAction={revalidate}
          />
          {h ? <Action.CopyToClipboard title="Copy Model ID" content={h.model_id} /> : null}
        </ActionPanel>
      }
    />
  );
}
