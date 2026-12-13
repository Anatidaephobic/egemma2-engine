/**
 * Thumbnail cache. Raycast images and markdown can show a local file but can't send headers or
 * reach the server themselves, so the extension fetches each JPEG once with Node and keeps it in
 * the extension's support folder. The key covers the file's path, size and modification time,
 * so a changed photo gets a new picture.
 *
 * No Raycast imports: the cache folder is passed in, so this runs under plain Node in tests.
 */

import { createHash } from "node:crypto";
import { mkdir, readdir, rename, stat, unlink, writeFile } from "node:fs/promises";
import { join } from "node:path";

import type { Egemma2Client, SearchHit } from "./api";

export const THUMBNAIL_SIZE = 384;
const MAX_CACHED = 600;

export function thumbnailKey(path: string, chunkIndex: number, size: number, mtimeMs: number, fileSize: number) {
  return createHash("sha1").update(`${path}\0${chunkIndex}\0${size}\0${mtimeMs}\0${fileSize}`).digest("hex");
}

/** Path of a hit's cached thumbnail, fetching it first if needed. Null when the hit has no picture. */
export async function cachedThumbnail(
  client: Egemma2Client,
  cacheDir: string,
  hit: Pick<SearchHit, "file_path" | "chunk_index" | "thumbnail">,
  size = THUMBNAIL_SIZE,
): Promise<string | null> {
  if (!hit.thumbnail || hit.chunk_index === null) return null;
  let info;
  try {
    info = await stat(hit.file_path);
  } catch {
    return null; // the file is gone; the server would answer 404 anyway
  }
  const key = thumbnailKey(hit.file_path, hit.chunk_index, size, Math.floor(info.mtimeMs), info.size);
  const target = join(cacheDir, `${key}.jpg`);
  try {
    await stat(target);
    return target;
  } catch {
    // not cached yet
  }
  const bytes = await client.thumbnail(hit.file_path, hit.chunk_index, size);
  await mkdir(cacheDir, { recursive: true });
  const partial = `${target}.${process.pid}.${Date.now()}.part`;
  await writeFile(partial, bytes);
  await rename(partial, target);
  return target;
}

/**
 * Fetches thumbnails for many hits, a few at a time, calling `onReady` as each one lands.
 * Hits without a picture, or whose picture fails, are skipped quietly.
 */
export async function fetchThumbnails(
  client: Egemma2Client,
  cacheDir: string,
  hits: Pick<SearchHit, "file_path" | "chunk_index" | "thumbnail">[],
  onReady: (hitKey: string, path: string) => void,
  options: { concurrency?: number; size?: number; signal?: AbortSignal } = {},
): Promise<void> {
  const queue = hits.filter((h) => h.thumbnail && h.chunk_index !== null);
  const concurrency = Math.max(1, options.concurrency ?? 4);
  let next = 0;
  async function worker() {
    while (next < queue.length && !options.signal?.aborted) {
      const hit = queue[next++];
      try {
        const path = await cachedThumbnail(client, cacheDir, hit, options.size);
        if (path && !options.signal?.aborted) onReady(hitKey(hit), path);
      } catch {
        // a picture that can't be made just falls back to the file icon
      }
    }
  }
  await Promise.all(Array.from({ length: Math.min(concurrency, queue.length) }, worker));
}

export function hitKey(hit: Pick<SearchHit, "file_path" | "chunk_index">): string {
  return `${hit.file_path}#${hit.chunk_index ?? ""}`;
}

/** Keeps the cache to the newest `max` pictures. */
export async function pruneThumbnails(cacheDir: string, max = MAX_CACHED): Promise<number> {
  let names: string[];
  try {
    names = (await readdir(cacheDir)).filter((n) => n.endsWith(".jpg"));
  } catch {
    return 0;
  }
  if (names.length <= max) return 0;
  const withTimes = await Promise.all(
    names.map(async (name) => {
      try {
        return { name, time: (await stat(join(cacheDir, name))).mtimeMs };
      } catch {
        return { name, time: 0 };
      }
    }),
  );
  withTimes.sort((a, b) => b.time - a.time);
  const old = withTimes.slice(max);
  await Promise.all(old.map((f) => unlink(join(cacheDir, f.name)).catch(() => undefined)));
  return old.length;
}
