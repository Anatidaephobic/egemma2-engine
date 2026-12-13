import { Action, Icon, List } from "@raycast/api";
import { usePromise } from "@raycast/utils";
import { homedir } from "node:os";
import { useMemo, useRef, useState } from "react";

import { HitActions, useThumbnails } from "./components/hits";
import { ProblemActions } from "./components/ProblemActions";
import type { Egemma2Client, SearchHit, SearchRequest } from "./lib/api";
import { formatScore, hitLocation, hitMarkdown, kindLabel, shortenPath } from "./lib/format";
import { describeError, getClient, searchScope } from "./lib/raycast";
import { shortcut } from "./lib/shortcuts";
import { hitKey } from "./lib/thumbnails";

const HOME = homedir();

/** The kind filter in the search bar, as request fields. */
const FILTERS: Record<string, { title: string; request: Partial<SearchRequest> }> = {
  all: { title: "All Files", request: {} },
  docs: { title: "Documents", request: { formats: ["doc", "html", "ts"] } },
  pdf: { title: "PDFs", request: { formats: ["pdf"] } },
  image: { title: "Photos", request: { formats: ["image"] } },
  video: { title: "Videos", request: { formats: ["video"] } },
  audio: { title: "Audio", request: { formats: ["audio"] } },
  code: { title: "Code", request: { formats: ["code"], scope: "code" } },
};

function useClient(): { client: Egemma2Client | null; clientError: unknown } {
  return useMemo(() => {
    try {
      return { client: getClient(), clientError: null };
    } catch (error) {
      return { client: null, clientError: error };
    }
  }, []);
}

export default function SearchFiles() {
  const { client, clientError } = useClient();
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState("all");
  const [showDetail, setShowDetail] = useState(true);
  const abortable = useRef<AbortController>(null);

  // A cheap check on open, so a stopped server shows up before the first search.
  const health = usePromise(async (c: Egemma2Client | null) => (c ? c.health() : null), [client], {
    execute: client !== null,
  });

  const search = usePromise(
    async (c: Egemma2Client | null, text: string, kind: string) => {
      if (!c || !text.trim()) return null;
      return c.search(
        {
          query: text.trim(),
          scope: searchScope(),
          top_k: 30,
          group_by_file: true,
          ...FILTERS[kind].request,
        },
        abortable.current?.signal,
      );
    },
    [client, query, filter],
    { abortable, execute: client !== null && query.trim().length > 0 },
  );

  const hits = query.trim() ? search.data?.hits : undefined;
  const thumbnails = useThumbnails(client, hits, 20);
  const error = clientError ?? (query.trim() ? search.error : null) ?? health.error;
  const problem = error ? describeError(error) : null;

  return (
    <List
      isLoading={health.isLoading || search.isLoading}
      isShowingDetail={showDetail && !!hits?.length}
      searchBarPlaceholder="Search your files by meaning"
      onSearchTextChange={setQuery}
      throttle
      searchBarAccessory={
        <List.Dropdown tooltip="Kind of file" storeValue onChange={setFilter}>
          {Object.entries(FILTERS).map(([value, f]) => (
            <List.Dropdown.Item key={value} title={f.title} value={value} />
          ))}
        </List.Dropdown>
      }
    >
      {problem ? (
        <List.EmptyView
          icon={problem.kind === "offline" ? Icon.Plug : Icon.Warning}
          title={problem.title}
          description={problem.description}
          actions={<ProblemActions onRetry={() => (query.trim() ? search.revalidate() : health.revalidate())} />}
        />
      ) : !query.trim() ? (
        <List.EmptyView
          icon={Icon.MagnifyingGlass}
          title="Search your files"
          description={
            health.data
              ? `Type what you're looking for. egemma2 finds it by meaning, not just by words.`
              : "Checking egemma2…"
          }
        />
      ) : (
        <List.EmptyView
          icon={Icon.MagnifyingGlass}
          title="Nothing found"
          description="Try other words, or All Files."
        />
      )}
      {client && hits
        ? hits.map((hit) => (
            <HitItem
              key={hitKey(hit)}
              hit={hit}
              client={client}
              thumbnail={thumbnails[hitKey(hit)]}
              showDetail={showDetail}
              toggleDetail={() => setShowDetail((v) => !v)}
            />
          ))
        : null}
    </List>
  );
}

function HitItem(props: {
  hit: SearchHit;
  client: Egemma2Client;
  thumbnail?: string;
  showDetail: boolean;
  toggleDetail: () => void;
}) {
  const { hit, showDetail } = props;
  const where = hitLocation(hit);
  return (
    <List.Item
      title={hit.file_name}
      subtitle={showDetail ? undefined : shortenPath(hit.folder, HOME)}
      icon={{ fileIcon: hit.file_path }}
      keywords={hit.matched_terms}
      accessories={
        showDetail
          ? undefined
          : [
              ...(where ? [{ text: where }] : []),
              { tag: kindLabel(hit.kind) },
              { text: formatScore(hit.score), tooltip: "Score" },
            ]
      }
      detail={<HitDetail hit={hit} thumbnail={props.thumbnail} />}
      actions={
        <HitActions
          hit={hit}
          client={props.client}
          similarTarget={<SimilarFiles client={props.client} hit={hit} />}
          extra={
            <Action
              title={showDetail ? "Hide Details" : "Show Details"}
              icon={Icon.Sidebar}
              shortcut={shortcut("d", true)}
              onAction={props.toggleDetail}
            />
          }
        />
      }
    />
  );
}

function HitDetail(props: { hit: SearchHit; thumbnail?: string }) {
  const { hit } = props;
  const where = hitLocation(hit);
  return (
    <List.Item.Detail
      markdown={hitMarkdown(hit, props.thumbnail)}
      metadata={
        <List.Item.Detail.Metadata>
          <List.Item.Detail.Metadata.Label title="Kind" text={kindLabel(hit.kind)} />
          {where ? <List.Item.Detail.Metadata.Label title="Where" text={where} /> : null}
          <List.Item.Detail.Metadata.Label
            title="Score"
            text={`${formatScore(hit.score)}${hit.weak ? " (weak match)" : ""}`}
          />
          <List.Item.Detail.Metadata.Label title="Folder" text={shortenPath(hit.folder, HOME)} />
          {hit.matched_terms.length ? (
            <List.Item.Detail.Metadata.TagList title="Matched Words">
              {hit.matched_terms.map((t) => (
                <List.Item.Detail.Metadata.TagList.Item key={t} text={t} />
              ))}
            </List.Item.Detail.Metadata.TagList>
          ) : null}
          {hit.contexts.length ? <List.Item.Detail.Metadata.Separator /> : null}
          {hit.contexts.map((note) => (
            <List.Item.Detail.Metadata.Label
              key={note.path_prefix}
              title={`Note on ${shortenPath(note.path_prefix, HOME)}`}
              text={note.description}
            />
          ))}
        </List.Item.Detail.Metadata>
      }
    />
  );
}

/** Find Similar: files near one hit, from the stored vector, so no model load. */
export function SimilarFiles(props: { client: Egemma2Client; hit: SearchHit }) {
  const { client, hit } = props;
  const [showDetail, setShowDetail] = useState(true);
  const { data, isLoading, error, revalidate } = usePromise(() =>
    client.similar({ path: hit.file_path, chunk_index: hit.chunk_index ?? 0, scope: "all", top_k: 30 }),
  );
  const thumbnails = useThumbnails(client, data?.hits, 20);
  const problem = error ? describeError(error) : null;
  return (
    <List
      navigationTitle={`Similar to ${hit.file_name}`}
      isLoading={isLoading}
      isShowingDetail={showDetail && !!data?.hits.length}
      searchBarPlaceholder="Filter similar files"
    >
      {problem ? (
        <List.EmptyView
          icon={Icon.Warning}
          title={problem.title}
          description={problem.description}
          actions={<ProblemActions onRetry={revalidate} />}
        />
      ) : (
        <List.EmptyView icon={Icon.MagnifyingGlass} title="No similar files" />
      )}
      {(data?.hits ?? []).map((h) => (
        <HitItem
          key={hitKey(h)}
          hit={h}
          client={client}
          thumbnail={thumbnails[hitKey(h)]}
          showDetail={showDetail}
          toggleDetail={() => setShowDetail((v) => !v)}
        />
      ))}
    </List>
  );
}
