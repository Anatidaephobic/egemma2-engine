import { Grid, Icon } from "@raycast/api";
import { usePromise } from "@raycast/utils";
import { useMemo, useRef, useState } from "react";

import { HitActions, useThumbnails } from "./components/hits";
import { ProblemActions } from "./components/ProblemActions";
import type { Egemma2Client, SearchHit } from "./lib/api";
import { hitLocation, kindLabel } from "./lib/format";
import { describeError, getClient, searchScope } from "./lib/raycast";
import { hitKey } from "./lib/thumbnails";

/** Chunk buckets that hold pictures: photos, video frames and rendered PDF pages. */
export const VISUAL_MODALITIES = ["image", "video", "composite_vision"];

const FILTERS: Record<string, { title: string; formats: string[] | null }> = {
  all: { title: "Photos, Videos and PDFs", formats: null },
  image: { title: "Photos", formats: ["image"] },
  video: { title: "Video Frames", formats: ["video"] },
  pdf: { title: "PDF Pages", formats: ["pdf"] },
};

export default function SearchImages() {
  const client = useMemo(() => {
    try {
      return getClient();
    } catch {
      return null;
    }
  }, []);
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState("all");
  const abortable = useRef<AbortController>(null);

  const health = usePromise(async () => (client ? client.health() : getClient().health()), []);
  const search = usePromise(
    async (text: string, kind: string) => {
      if (!client || !text.trim()) return null;
      return client.search(
        {
          query: text.trim(),
          scope: searchScope(),
          modalities: VISUAL_MODALITIES,
          formats: FILTERS[kind].formats,
          with_thumbnail_only: true,
          group_by_file: false,
          top_k: 48,
        },
        abortable.current?.signal,
      );
    },
    [query, filter],
    { abortable, execute: client !== null && query.trim().length > 0 },
  );

  const hits = query.trim() ? search.data?.hits : undefined;
  const thumbnails = useThumbnails(client, hits, 48);
  const error = (query.trim() ? search.error : null) ?? health.error;
  const problem = error ? describeError(error) : null;

  return (
    <Grid
      columns={5}
      aspectRatio="1"
      fit={Grid.Fit.Contain}
      inset={Grid.Inset.Small}
      isLoading={health.isLoading || search.isLoading}
      searchBarPlaceholder="Describe the picture you're looking for"
      onSearchTextChange={setQuery}
      throttle
      searchBarAccessory={
        <Grid.Dropdown tooltip="Kind of picture" storeValue onChange={setFilter}>
          {Object.entries(FILTERS).map(([value, f]) => (
            <Grid.Dropdown.Item key={value} title={f.title} value={value} />
          ))}
        </Grid.Dropdown>
      }
    >
      {problem ? (
        <Grid.EmptyView
          icon={problem.kind === "offline" ? Icon.Plug : Icon.Warning}
          title={problem.title}
          description={problem.description}
          actions={<ProblemActions onRetry={() => (query.trim() ? search.revalidate() : health.revalidate())} />}
        />
      ) : !query.trim() ? (
        <Grid.EmptyView
          icon={Icon.Image}
          title="Search your pictures"
          description="Photos, video frames and PDF pages, found by what's in them."
        />
      ) : (
        <Grid.EmptyView icon={Icon.Image} title="No pictures found" description="Try other words." />
      )}
      {client && hits ? <ImageItems client={client} hits={hits} thumbnails={thumbnails} /> : null}
    </Grid>
  );
}

function ImageItems(props: { client: Egemma2Client; hits: SearchHit[]; thumbnails: Record<string, string> }) {
  return (
    <>
      {props.hits.map((hit) => {
        const key = hitKey(hit);
        const thumb = props.thumbnails[key];
        const where = hitLocation(hit);
        return (
          <Grid.Item
            key={key}
            id={key}
            content={{ value: thumb ? { source: thumb } : { fileIcon: hit.file_path }, tooltip: hit.file_path }}
            title={hit.file_name}
            subtitle={where ?? kindLabel(hit.kind)}
            quickLook={{ path: hit.file_path, name: hit.file_name }}
            actions={
              <HitActions
                hit={hit}
                client={props.client}
                quickLook
                similarTarget={<SimilarImages client={props.client} hit={hit} />}
              />
            }
          />
        );
      })}
    </>
  );
}

/** Find Similar for a picture: other pictures near it, from its stored vector. */
export function SimilarImages(props: { client: Egemma2Client; hit: SearchHit }) {
  const { client, hit } = props;
  const { data, isLoading, error, revalidate } = usePromise(() =>
    client.similar({
      path: hit.file_path,
      chunk_index: hit.chunk_index ?? 0,
      modalities: VISUAL_MODALITIES,
      scope: "all",
      top_k: 48,
      with_thumbnail_only: true,
    }),
  );
  const thumbnails = useThumbnails(client, data?.hits, 48);
  const problem = error ? describeError(error) : null;
  return (
    <Grid
      navigationTitle={`Similar to ${hit.file_name}`}
      columns={5}
      aspectRatio="1"
      fit={Grid.Fit.Contain}
      inset={Grid.Inset.Small}
      isLoading={isLoading}
      searchBarPlaceholder="Filter similar pictures"
    >
      {problem ? (
        <Grid.EmptyView
          icon={Icon.Warning}
          title={problem.title}
          description={problem.description}
          actions={<ProblemActions onRetry={revalidate} />}
        />
      ) : (
        <Grid.EmptyView icon={Icon.Image} title="No similar pictures" />
      )}
      {data ? <ImageItems client={client} hits={data.hits} thumbnails={thumbnails} /> : null}
    </Grid>
  );
}
