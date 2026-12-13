import { mkdtemp, readdir, readFile, utimes, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

import { Egemma2Client } from "../../src/lib/api";
import { cachedThumbnail, fetchThumbnails, hitKey, pruneThumbnails } from "../../src/lib/thumbnails";

async function setup() {
  const dir = await mkdtemp(join(tmpdir(), "egemma2-thumbs-"));
  const photo = join(dir, "photo.jpg");
  await writeFile(photo, "not really a jpeg");
  let calls = 0;
  const client = new Egemma2Client(undefined, {
    fetch: async () => {
      calls += 1;
      return new Response(new Uint8Array([1, 2, 3, calls]), { status: 200 });
    },
  });
  return { dir, photo, client, calls: () => calls };
}

describe("thumbnail cache", () => {
  it("fetches once and reuses the file until the photo changes", async () => {
    const { dir, photo, client, calls } = await setup();
    const cache = join(dir, "cache");
    const hit = { file_path: photo, chunk_index: 0, thumbnail: "image" as const };
    const first = await cachedThumbnail(client, cache, hit);
    const again = await cachedThumbnail(client, cache, hit);
    expect(first).toBe(again);
    expect(calls()).toBe(1);
    expect(Array.from(await readFile(first!))).toEqual([1, 2, 3, 1]);

    const later = new Date(Date.now() + 60_000);
    await utimes(photo, later, later);
    const changed = await cachedThumbnail(client, cache, hit);
    expect(changed).not.toBe(first);
    expect(calls()).toBe(2);
  });

  it("skips hits without a picture or whose file is gone", async () => {
    const { dir, client, calls } = await setup();
    expect(await cachedThumbnail(client, dir, { file_path: join(dir, "x"), chunk_index: 0, thumbnail: null })).toBe(
      null,
    );
    expect(
      await cachedThumbnail(client, dir, { file_path: join(dir, "gone.jpg"), chunk_index: 0, thumbnail: "image" }),
    ).toBe(null);
    expect(calls()).toBe(0);
  });

  it("reports each picture as it lands and keeps the cache small", async () => {
    const { dir, photo, client } = await setup();
    const cache = join(dir, "cache");
    const hits = [0, 1, 2].map((i) => ({ file_path: photo, chunk_index: i, thumbnail: "image" as const }));
    const ready: Record<string, string> = {};
    await fetchThumbnails(client, cache, hits, (key, path) => (ready[key] = path), { concurrency: 2 });
    expect(Object.keys(ready).sort()).toEqual(hits.map(hitKey).sort());
    expect(await pruneThumbnails(cache, 1)).toBe(2);
    expect((await readdir(cache)).length).toBe(1);
  });
});
