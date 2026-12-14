# egemma2-engine

An ultralight, local-first **multimodal embeddings engine** for Apple Silicon (macOS) powered by **Google EmbeddingGemma 2** and **Apple MLX**.

> **Windows and Linux:** a PyTorch backend and Windows and Linux versions of Watch's file, power and scheduling code. Apple Silicon still uses MLX with no PyTorch. See [docs/WINDOWS_PORT.md](docs/WINDOWS_PORT.md) and [docs/LINUX.md](docs/LINUX.md) for install steps, what changed and what is still untested on real hardware.

Maps **text, code, images, audio, video, and interleaved combinations** into one shared 768-dimensional vector space—with **zero PyTorch**, **selective modality loading**, and **Matryoshka dimension truncation**.

**v0.2.0** adds chunk-level SQLite indexing, hybrid keyword and vector search, time-bounded background indexing on macOS, and a read-only stdio MCP server. The v0.1 single-vector index and on-demand OpenAI-compatible HTTP server are still available.

## Why This Stack for Apple M1 (8 GB RAM)

- **Native Apple Metal (MLX):** Uses `mlx` + `mlx-vlm` (zero `torch`, `torchvision`, or `torchaudio`).
- **8-bit Quantized Default (`mlx-community/embeddinggemma-2-8bit`):** 1.23 GB full checkpoint with **>= 0.9998 cosine similarity vs FP32** across text, image, audio, video, and interleaved inputs.
- **Selective Tower Loading:** Drops unused weights before loading another profile. These are approximate 8-bit loaded-model footprints, not inference peaks:
  - `text_probe_only` (early-exit Layer-2 text classifier only, layers 0–2): ~158 MB RAM
  - `text` (full text & code backbone): ~280 MB RAM
  - `vision` (text + images + video): ~620 MB RAM
  - `audio` (text + audio): ~880 MB RAM
  - `all` (full multimodal): ~1.23 GB RAM
- **No Resident Daemon by Default:** Run as a fast CLI or start the local HTTP server on demand (`egemma2 serve`) with automatic idle unload (`--idle-timeout 300`).
- **Matryoshka Representation Learning (MRL):** Truncate vectors cleanly to `512`, `256`, or `128` dimensions with automatic L2 re-normalization.
- **Audio & Text Language / Content Probes (Mid-Pass & Standalone):**
  - **Audio (`egemma2 probe-audio` / `/v1/audio/probe`):** Uses only `audio_tower` (RMS silence `≤ 0.003` skips model load). Prefers `assets/audio_lid_probe_v3.npz` (20 classes: 17 spoken languages + `other_speech` + `music` + `non_speech`, published at [`Zenbu/embeddinggemma-2-audio-lid-probe`](https://huggingface.co/Zenbu/embeddinggemma-2-audio-lid-probe); see [v3 release eval](docs/evals/PROBE_V3_RELEASE_EVAL.md), [v3 OOD eval](docs/evals/PROBE_V3_OOD_EVAL.md), and [v3 training report](docs/audio_lid_report_v3.json)); falls back to v2/v1 if absent.
  - **Text (`egemma2 probe-text` / `/v1/text/probe`):** Reads Layer 2 (`layers[2]`, 512-d) via early-exit `text_probe_only` (~158 MB RAM, 10.7x faster than running all 24 layers) or mid-pass during `embed_texts`, `embed_items`, `embed_file`, and `index`. Bundles `assets/text_lid_probe_v1.npz` (20 classes: 17 written languages + `other_lang` + `code` + `noise`) plus an optional experimental 7-class `content_role` head (`assets/text_role_probe_v1.npz`), published at [`Zenbu/embeddinggemma-2-text-lid-probe`](https://huggingface.co/Zenbu/embeddinggemma-2-text-lid-probe) (verified `16/16` exact prediction parity on Colab PyTorch T4 `bfloat16`/`float32` vs. MLX 8-bit, min Layer-2 feature cosine `0.999887`; see [text release eval](docs/evals/TEXT_PROBE_V1_RELEASE_EVAL.md), [text OOD eval](docs/evals/TEXT_PROBE_V1_OOD_EVAL.md), and [training report](docs/text_lid_report_v1.json)).
  - **Interleaved multimodal behavior:** Layers 0–4 use bidirectional `sliding_window = 512` attention, but boundary shift against `<|image|>` or `<|audio|>` stays localized once trailing media-adjacent space tokens are masked (`build_body_token_mask`), keeping `>= 5`-token captions/pages accurate mid-pass without a second text-only forward pass. Pure `<|image|>`/`<|audio|>` items with no text return `None` (`text_probe` runs on extracted/OCR text instead).

## Quick Start

From this repo, run `uv run egemma2` or install an editable global CLI with `uv tool install --editable .`. The examples below assume `egemma2` is on your `PATH`.

### 1. Check Backend & Cache

```bash
egemma2 info
```

### 2. Embed Any Modality (CLI)

```bash
# Text / Code with task prefixes + Matryoshka 256d truncation
egemma2 embed "Which planet is known as the Red Planet?" --task SearchQuery --dim 256 --summary
egemma2 embed --file src/egemma2/engine.py --dim 256 --out engine_vec.npy

# Image, Audio (WAV/MP3/FLAC/M4A/OGG), and Video (MP4/MOV/MKV/WebM)
egemma2 embed --image photo.jpg --summary
egemma2 embed --audio voice_memo.m4a --summary
egemma2 probe-audio voice_memo.m4a podcast_pt.mp3 tone.wav
egemma2 probe-text --file README.md --file src/egemma2/engine.py --json
egemma2 probe-text "RT @dev_user: aumentar a luminosidade https://t.co/abc" --mask-social --json
egemma2 embed --video clip.mp4 --fps 1 --with-audio --summary

# Interleaved multimodal input (single shared vector)
egemma2 embed "Trail running shoes <|image|> demo clip <|video|>" --image shoe.jpg --video demo.mp4 --summary
```

With a v2 or v3 head, `label` is the primary (dominant) spoken language (including `other_speech`), `music`, or `non_speech`. A few borrowed words in another language do not change the dominant language. `language_confident` says whether to rely on a named `primary_language`: it is true only when that language clears its calibrated threshold, music does not outweigh speech, and at least 2 s of speech were heard (accuracy on conversational English/Mandarin drops from ~98% at 3 s or more to 30–60% under 1.5 s). It never changes `label`. `has_music` / `music_ratio` / `p_music` report generic music; the probe does **not** tell sung vocals from an instrumental backing (on MUSDB18 both fire `music`). Use `has_english_speech` for inclusive search and `is_pure_english_speech` (also `is_english_speech`) for English-only reranking; a bilingual clip can pass the first and fail the second. `speech_ratio` and `music_ratio` are fractions of **overlapping windows**, and `speech_seconds` is that ratio times the clip duration, so both are approximate. `p_en_speech` is a purity-weighted score over speech-active windows when present, not a fraction of the clip. In v1, language and gate decisions still use one global window.

### 3. Cross-Modal Similarity Matrix

```bash
egemma2 similarity \
  -q "cats sleeping on a couch" \
  -q "a voice reading a sentence" \
  --image cats.jpg \
  --audio speech.wav \
  --video clip.mp4
```

### 4. Local Multimodal Index & Cross-Modal Search (SQLite)

```bash
# Build the v0.2 chunk index (directory roots; default index_v2.db and 256d float16)
egemma2 index --deep ~/Documents/notes ~/Pictures/refs
egemma2 index --deep --scope code ~/Projects/example

# Use the v0.2 index for hybrid, media-only, and scoped code search
egemma2 search --v2 "quarterly revenue" --format pdf,md --lang en --confident-only
egemma2 search --v2 --image reference.jpg --bucket image,video --min-z 0
egemma2 search --v2 --scope code "binary search implementation" --task CodeRetrieval

# Add inherited folder context; use `context list` and `context rm` to manage it
egemma2 context add ~/Documents/notes "Personal research notes"

# Legacy one-vector-per-file indexing remains the default without --deep
egemma2 index ~/Documents/notes --dim 256
egemma2 search "quarterly revenue" --db ~/.local/share/egemma2/index.db
```

The default database paths are `~/.local/share/egemma2/index_v2.db` for `index --deep`, `watch`, `context`, and `mcp`, and `~/.local/share/egemma2/index.db` for plain `index`. Without `--db`, `search` prefers the v0.2 index when present, otherwise falls back to v0.1 unless v0.2 is required. `--deep` does not overwrite or convert a v0.1 index; re-index the source directories into a separate database. Pass `--db` to use a custom index consistently across commands.

### 5. Time-Bounded Background Indexing (macOS, Windows, Linux)

On Windows, Watch uses Task Scheduler instead of a LaunchAgent, skips OneDrive placeholders and Windows system folders, and replaces the Swift helper with pypdfium2, Windows OCR and headless Edge. See [docs/WINDOWS_PORT.md](docs/WINDOWS_PORT.md#scheduled-watch-on-windows).

On Linux, Watch uses a systemd user timer, reads power, thermal and idle state from `/sys` and the desktop, skips `/usr`, `/opt`, `/run` and network mounts, and uses the same in-process helper with tesseract or RapidOCR and headless Chromium. See [docs/LINUX.md](docs/LINUX.md#background-runs-with-systemd).

```bash
# Preview discovery without modifying the configured index or watch state
egemma2 watch ~/Documents/notes --dry-run --json
# Run one resumable slice, then exit
egemma2 watch ~/Documents/notes --max-minutes 10
# Preview the native helper and LaunchAgent setup without changing the host
egemma2 watch ~/Documents/notes --setup --dry-run --json
```

With no paths, `egemma2 watch` scans `~/Documents`, not `/`. On local APFS, Watch saves its place **inside** a large directory and feeds newly discovered files to the index in small batches. You can search opening chunks before discovery finishes. Point later slices at the same roots, `--db`, and `--state-dir` to resume. Keep the database and state outside the scanned roots when possible so their own writes don’t invalidate a directory checkpoint. An interrupted crawl, denied directory, or disconnected volume is not treated as a deletion.

`--dry-run` previews filesystem eligibility with the same time limit, in a throwaway database. It does not open the configured index or extraction journal, load the model, or save a checkpoint for a real run. Watch’s JSON separates roots complete, partial, or skipped (`roots_complete`, `roots_partial`, `roots_skipped`) from queued work, skip reasons, discovery time, and embedded chunk counts. A timed-out run with no embeddings is not necessarily done finding files.

On macOS, Watch and `index --deep` can search text from single-file iWork documents with an IWA archive layout, as well as legacy Keynote archives with `index.apxl`. They use the built-in iWork Spotlight importer on a temporary copy in test mode, which does not add the document to the Spotlight index. Private keys and unrecognized `.key` files still stay out of the index. Directory packages, encrypted archives, and files the native importer cannot read remain unsupported. The ZIP check caps both the file size and the expanded ZIP contents at 128 MiB.

macOS system folders (`/System`, `/Library`, `/usr`, `/bin`, `/sbin`, `/etc`) and installed apps (`/Applications` and `.app`, `.framework`, `.bundle`, `.kext`, `.pkg` bundles) are skipped by default; on Windows the same goes for `C:\Windows` and `ProgramData` (system) and `Program Files`, Store and Steam folders (apps), and on Linux for `/usr`, `/etc`, `/boot`, `/lib` (system) and `/opt`, `/snap` (apps). Human-readable output says how many were skipped and which flag lifts them. `--include system` and `--include apps` index a category (`--include-system` and `--include-apps` are shorthands for each one; system never includes apps). `--allow PATH` indexes one folder or file that a built-in rule would skip, such as an app's folder in `~/Library` or `AppData`, and `--deny PATH` keeps one out. The most specific `--allow`/`--deny` entry wins and a tie goes to deny; rules that match inside an allowed folder still apply. Nothing lifts the hard floor: Watch's own database and state, device paths, links, pipes, cloud placeholders and other mounted volumes. See [docs/WINDOWS_PORT.md](docs/WINDOWS_PORT.md#choosing-what-watch-indexes) for the full rule and examples. Taking a flag away stops new indexing there but does not remove files already indexed. Unsupported filesystems are reported as partial in a timed run; an explicitly uncapped run can use a slower filesystem walk.

Watch indexes the opening chunks first and backfills the rest as time and system conditions allow. Watch stops on battery by default (`--on-battery` opts in), in Low Power Mode, or under serious/critical thermal pressure.

**Process priority.** By default (`--priority low`, or `"priority": "low"` in saved settings) a Watch run lowers its own priority when it starts. Every operating system decides which program gets the processor next; low priority tells it "when anything else wants the processor or the disk, serve that first, and give Watch what's left over." So Watch keeps working on a busy computer, only more slowly, and your apps don't slow down because of it. It doesn't make Watch do less in total; it changes who waits. On macOS this is the background band that Time Machine and Spotlight use (efficiency cores, disk reads wait behind everyone else's); on Linux niceness 19 and the idle scheduling class; on Windows below-normal priority. It affects only Watch and the helpers it starts and needs no administrator rights. At low priority Watch no longer pauses just because the CPU is busy. With `--priority normal`, or when lowering fails, it pauses while other programs use most of the CPU (90% on 8 or more cores) and checks again within the same time limit; if the computer stays busy, the run is deferred and a later run resumes.

**Catch-up mode.** The twice-daily 10-minute schedule keeps an index fresh but would take days to build a first index of a whole home folder. While an index still has a backlog (a watched folder hasn't finished its first pass, or found files are waiting), an hourly catch-up job (`egemma2 watch --catch-up`) does more, as the saved `catch_up` setting says: `overnight` (default) runs from 01:00 to 07:00 (`overnight_hours`) at normal priority without pausing for busy CPU and keeps the computer awake while it works (caffeinate on macOS, systemd-inhibit on Linux, the system "keep awake" request on Windows); `idle` runs up to 55 minutes at low priority once nobody has touched the keyboard or mouse for 15 minutes; `off` does nothing. With no backlog a catch-up run ends at once without loading the model. Battery, Low Power and heat holds always apply, and nothing wakes a sleeping computer, so leave it plugged in and awake overnight. `watch --setup` prints the catch-up job next to the regular one; installing it is optional. `/v1/watch/summary` reports the backlog and, once every file has been found, an estimate of the time left.

For scheduled runs and native OCR/rendering, `watch --setup --json` builds `~/Applications/Egemma2Helper.app` with `/usr/bin/swiftc` and prints the setup plan. It does **not** create a signing identity, grant Full Disk Access, or install/start a job. Follow the printed instructions to sign with a local identity, grant access, preflight the requested roots, and install the LaunchAgent only if you want scheduled runs.

**Rollout status:** The [on-AC M1 checkpoint](docs/DESIGN_V02.md#44-delivery-plan-resumable-whole-disk-discovery) passed using the installed helper, actual MLX, and two temporary roots. The first CLI hit took 5.15 s while one root was still incomplete. Watch resumed the same scan without re-embedding the committed shares, kept the renamed file’s chunk, and removed one confirmed deletion. This was a small fixture, not a whole-disk benchmark.

A read-only trial on five real folders verified directory and media resume without repeating committed embeddings. It also exposed a PDFKit response that disconnected the helper; the helper now repairs malformed PDF text before encoding it. A long-text memory fix preserved embeddings and passed a short profile, but the next 10-minute slice peaked at **1,560 MiB RSS** against the **1,350 MiB** budget with two roots still partial and source files unchanged. Follow-up profiling traced that climb to per-batch unloading reloading `GemmaTokenizer` 77 times; switching to direct `TokenizersBackend` reuse, retaining the active tower across consecutive same-phase batches, incremental audio/vision/long-text evaluation with tower cache clearing, and one-by-one image resizing reduced the serial M1 fixture to **961 MiB MLX / 752 MiB RSS** and passed multi-cycle reload and 30 s audio parity tests. In a fresh five-folder rerun on the memory-fix build, the first searchable record appeared after **6.06 s**. All seven measured slices stayed under the unchanged **1,350 MiB RSS** budget (peak **1,028 MiB**); Watch stopped on battery power during slice seven, with three roots complete, two partial, and 76 queued jobs. At that checkpoint the isolated index held 4,644 vectors, with no source changes or repeated vector upserts. The trial was accepted and closed early on that evidence; full corpus completion and the wider-root preflight were not verified. Default roots are unchanged, and wider coverage is **not enabled**.

Known secrets, caches, packages, data-less placeholders, and protected folders are skips, not low-priority work. Watch composes Markdown images only from the document’s own directory and renders HTML from an isolated copy without local sibling assets.

### 6. Read-Only MCP Server (stdio)

After building a v0.2 index, configure an MCP client to launch `egemma2 mcp` over stdio. Example for a client using `mcpServers` (use absolute paths, especially for GUI clients):

```json
{
  "mcpServers": {
    "egemma2": {
      "command": "/Users/you/.local/bin/egemma2",
      "args": ["mcp", "--db", "/Users/you/.local/share/egemma2/index_v2.db"]
    }
  }
}
```

The client can call `search(query, modalities, scope, top_k, group_by_file)` and then `get_context(path, chunk_index, window)` for neighboring indexed chunks and inherited folder context. MCP does not start an HTTP listener or expose indexing or context-editing tools.

### 7. On-Demand Local HTTP Server (OpenAI-Compatible + Multimodal)

```bash
# Load the model on demand; release weights after 5 minutes of inactivity.
egemma2 serve --port 8174 --idle-timeout 300
```

The server also offers search, find-similar, folder notes, thumbnails and Watch status/run routes over the v0.2 index for local clients such as a Raycast extension; see [`docs/SERVER_API.md`](docs/SERVER_API.md). It answers only on loopback with a local `Host` header and refuses browser requests that carry an `Origin`.

An idle timeout or `POST /v1/unload` releases the MLX model weights and clears the MLX cache. The tokenizer and any loaded processor stay in host memory for reuse until server shutdown, so idle memory after inference can be higher than at a cold start.

OpenAI-compatible `/v1/embeddings` call:

```bash
curl -s http://127.0.0.1:8174/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "input": ["Which planet is the Red Planet?", "Mars is known as the Red Planet."],
    "dimensions": 256,
    "task": "SearchQuery"
  }'
```

Multimodal `/v1/embeddings/multimodal` call (supports local file paths, URLs, or `data:` base64 URIs):

```bash
curl -s http://127.0.0.1:8174/v1/embeddings/multimodal \
  -H "Content-Type: application/json" \
  -d '{
    "items": [
      {"text": "Product shot", "images": ["/path/to/photo.jpg"]},
      {"audio": ["/path/to/voice.m4a"]},
      {"videos": ["/path/to/clip.mp4"], "with_video_audio": true}
    ],
    "dimensions": 256
  }'
```

The following example calls the standalone text probe, then releases the model weights on demand. Standalone audio probing is also available at `POST /v1/audio/probe`.

```bash
curl -s http://127.0.0.1:8174/v1/text/probe \
  -H "Content-Type: application/json" \
  -d '{"text": ["Este documento descreve a arquitetura local."]}'

curl -s -X POST http://127.0.0.1:8174/v1/unload
```

## Python SDK

```python
from egemma2 import EmbeddingEngine, MultimodalItem

engine = EmbeddingEngine()  # defaults to mlx-community/embeddinggemma-2-8bit

# Standalone early-exit text probe (~158 MB RAM, layers 0-2 only)
probes = engine.classify_text(["Este documento descreve o projeto."])

# Text & code (auto-upgrades to ~280 MB text backbone; captures engine.last_text_probes mid-pass)
q = engine.embed_texts(["How does binary search work?"], task="CodeRetrieval", dim=256)

# Cross-modal (auto-upgrades towers cleanly when media is passed)
img_vec = engine.embed_images(["photo.jpg"], dim=256)
aud_vec = engine.embed_audio(["memo.m4a"], dim=256)  # captures engine.last_audio_probes
vid_vec = engine.embed_videos(["clip.mp4"], fps=1, with_audio=True, dim=256)

# Interleaved single vector (captures engine.last_item_text_probes / engine.last_item_audio_probes)
combo = engine.embed_items([
    MultimodalItem(
        text="Outdoor scene <|image|> with commentary <|audio|>",
        images=["photo.jpg"],
        audio=["memo.m4a"],
    )
], dim=256)

engine.unload()
```

For a populated v0.2 index, match its model and dimension when embedding a search query:

```python
from egemma2 import EmbeddingEngine, StoreV2, search_v2

with StoreV2() as store:
    meta = store.get_meta()
    query = "quarterly revenue"
    engine = EmbeddingEngine(model_id=meta["model_id"])
    try:
        vector = engine.embed_texts([query], task="SearchQuery", dim=int(meta["dim"]))[0]
        hits = search_v2(store, query_text=query, query_embedding=vector)
    finally:
        engine.unload()
```

`search_v2` also accepts text alone for lexical search. The top-level SDK exposes `chunk_text` / `TextChunk` for standalone chunking and `WatchConfig` / `run_watch_slice` / `WatchStats` for programmatic indexing. `VectorStore` and `SearchHit` remain the legacy API; `StoreV2` and `HybridSearchHit` are separate.

## Model Variants

Switch models via `--model <alias-or-repo>` or `export EGEMMA2_MODEL=...`:

| Alias | Hugging Face Repo | Disk Size | Notes |
|---|---|---|---|
| `8bit` *(default)* | `mlx-community/embeddinggemma-2-8bit` | ~1.23 GB | Best RAM/quality ratio (>= 0.9998 cos vs FP32) |
| `bf16` | `mlx-community/embeddinggemma-2-bf16` | ~1.48 GB | Full BF16 precision, fastest on Apple Silicon |
| `6bit` | `mlx-community/embeddinggemma-2-6bit` | ~1.17 GB | Slightly smaller text weights |
| `mxfp8` | `mlx-community/embeddinggemma-2-mxfp8` | ~1.23 GB | Microscaling FP8 quantization |
| `google` | `google/embeddinggemma-2` | ~1.48 GB | Official Google DeepMind BF16 checkpoint |

## What's in v0.2

- **Deep indexing:** Structure-first splits for text, code, JSON/JSONL, and logs; deterministic FastCDC for oversized blocks; deduplicated vectors; and FTS5-only indexing for text that fails the prose gate. Standalone images stay pure visual vectors, while Markdown diagrams and visual documents can produce interleaved chunks. The macOS helper adds screenshot OCR, PDF extraction/rendering, and network-blocked WebKit snapshots.
- **Hybrid search:** Per-bucket semantic calibration, FTS5 term coverage, directory context, and media-only search. The normalized SQLite index scans `float16` vectors exactly through 500,000 unique vectors, then uses a packed 1-bit shortlist with separate calibration sampling above that threshold.
- **Watch:** Separate text, vision, and audio phases, plus opening-chunk indexing and resumable backfill. Watch skips dataless cloud placeholders, tracks file moves by inode, and quarantines stalled extractors. Phase separation limits resident weights, but inference needs additional memory: the serial M1 fixture measured a peak of about 961 MiB of MLX allocations across a watch slice, versus at most 857 MiB of active MLX allocations immediately after each load.

[DESIGN_V02.md](docs/DESIGN_V02.md) covers the algorithms, storage schema, and macOS design.

## Verification

Run the weight-free tests without loading the embedding model. Tests that need the real weights carry the `weights` marker; CI runs this same command on Linux, Apple Silicon macOS and Windows:

```bash
uv run pytest -q -m "not weights"
```

Run the **13 tests in the Apple Silicon hardware group** serially, in a fresh process with the watch fixture first so its peak RSS is not contaminated by other inference. The on-AC discovery checkpoint is skipped unless `EGEMMA2_VERIFY_WATCH_CHECKPOINT=1`, so a default run reports 12 passed and 1 skipped:

```bash
uv run pytest tests/test_v02_mlx_e2e.py tests/test_engine.py -q
```

## Acknowledgements & Prior Art

- **[Google DeepMind — EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2)** (Apache 2.0) and **[MLX / `mlx-vlm`](https://github.com/Blaizzy/mlx-vlm)** (`mlx-community/embeddinggemma-2-8bit`) for the open multimodal weights and native Apple Silicon Metal runtime.
- **[DigUp](https://github.com/ARahim3/DigUp)** (MIT, Abdur Rahim) — Pioneering EmbeddingGemma 2 local desktop search whose open-source design informed our v0.2 cross-modality z-score calibration, coverage-based hybrid fusion, `has_words`/`has_prose` gates, `SF_DATALESS` iCloud placeholder guard, `.ts` MPEG-TS disambiguation, 8×8 average-hash video shot detection, `-50 dBFS` audio silence gating, screenshot xattr/OCR handling, and power/thermal throttling policy.
- **[Omni (`omni-macos`)](https://github.com/hanxiao/omni-macos)** (Apache 2.0, Han Xiao, [`arXiv:2608.05543`](https://arxiv.org/abs/2608.05543)) — Influenced our FastCDC content-defined chunking, extraction quarantine journal, headroom-based MLX unified-memory/cache caps, interactive GPU yielding, and 1-bit binary prefilter architecture.
- **[QMD](https://github.com/tobi/qmd)** (MIT, Tobi Lütke) — Inspired hierarchical folder context tags and agent-first CLI/MCP retrieval ergonomics.
