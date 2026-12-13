import { Action, ActionPanel, Detail, Icon, Keyboard } from "@raycast/api";
import { usePromise } from "@raycast/utils";
import { useEffect, useState } from "react";

import type { Egemma2Client, SearchHit } from "../lib/api";
import { contextMarkdown, kindLabel } from "../lib/format";
import { describeError, revealTitle, thumbnailDir } from "../lib/raycast";
import { shortcut } from "../lib/shortcuts";
import { fetchThumbnails, pruneThumbnails } from "../lib/thumbnails";

let pruned = false;

/** Thumbnails for the hits that have a picture, filled in as they arrive. Keyed by `hitKey`. */
export function useThumbnails(client: Egemma2Client | null, hits: SearchHit[] | undefined, limit = 60) {
  const [paths, setPaths] = useState<Record<string, string>>({});
  useEffect(() => {
    if (!client || !hits?.length) return;
    const controller = new AbortController();
    const dir = thumbnailDir();
    fetchThumbnails(
      client,
      dir,
      hits.slice(0, limit),
      (key, path) => setPaths((current) => (current[key] === path ? current : { ...current, [key]: path })),
      { signal: controller.signal },
    ).then(() => {
      if (!pruned) {
        pruned = true;
        pruneThumbnails(dir).catch(() => undefined);
      }
    });
    return () => controller.abort();
  }, [client, hits, limit]);
  return paths;
}

/** The actions every hit gets, in Search Files, Search Images and Find Similar. */
export function HitActions(props: {
  hit: SearchHit;
  client: Egemma2Client;
  similarTarget?: React.ReactNode;
  extra?: React.ReactNode;
  quickLook?: boolean;
}) {
  const { hit } = props;
  return (
    <ActionPanel title={hit.file_name}>
      <ActionPanel.Section>
        <Action.Open title="Open" target={hit.file_path} />
        <Action.ShowInFinder title={revealTitle} path={hit.file_path} />
        {props.quickLook && process.platform === "darwin" ? (
          <Action.ToggleQuickLook shortcut={Keyboard.Shortcut.Common.ToggleQuickLook} />
        ) : null}
      </ActionPanel.Section>
      <ActionPanel.Section>
        {props.similarTarget && hit.chunk_index !== null ? (
          <Action.Push
            title="Find Similar"
            icon={Icon.MagnifyingGlass}
            shortcut={shortcut("s", true)}
            target={props.similarTarget}
          />
        ) : null}
        {hit.chunk_index !== null ? (
          <Action.Push
            title="Show Surrounding Text"
            icon={Icon.Text}
            shortcut={shortcut("t", true)}
            target={<HitContext client={props.client} hit={hit} />}
          />
        ) : null}
        {props.extra}
      </ActionPanel.Section>
      <ActionPanel.Section>
        <Action.CopyToClipboard title="Copy Path" content={hit.file_path} shortcut={Keyboard.Shortcut.Common.Copy} />
        <Action.CopyToClipboard
          title="Copy File Name"
          content={hit.file_name}
          shortcut={Keyboard.Shortcut.Common.CopyName}
        />
        <Action.CopyToClipboard title="Copy Folder Path" content={hit.folder} />
      </ActionPanel.Section>
    </ActionPanel>
  );
}

/** The parts of the file around a hit, with the hit marked. */
export function HitContext(props: { client: Egemma2Client; hit: SearchHit }) {
  const { hit, client } = props;
  const { data, isLoading, error } = usePromise(() => client.context(hit.file_path, hit.chunk_index ?? 0, 2));
  let markdown = "";
  if (error) {
    const problem = describeError(error);
    markdown = `# ${problem.title}\n\n${problem.description}`;
  } else if (data && !data.found) {
    markdown = `# ${hit.file_name}\n\nThis part isn't in the index any more.`;
  } else if (data) {
    markdown = contextMarkdown(hit.file_name, data.kind, data.chunks, hit.chunk_index ?? 0, data.contexts);
  }
  return (
    <Detail
      navigationTitle={hit.file_name}
      isLoading={isLoading}
      markdown={markdown}
      metadata={
        <Detail.Metadata>
          <Detail.Metadata.Label title="Kind" text={kindLabel(hit.kind)} />
          <Detail.Metadata.Label title="Folder" text={hit.folder} />
        </Detail.Metadata>
      }
      actions={
        <ActionPanel>
          <Action.Open title="Open" target={hit.file_path} />
          <Action.ShowInFinder title={revealTitle} path={hit.file_path} />
          <Action.CopyToClipboard title="Copy Path" content={hit.file_path} />
        </ActionPanel>
      }
    />
  );
}
