# egemma2-engine: technical details

This file holds the details that used to live in the README: how the engine works on each platform, every command, the probes, Watch, the servers, the Python SDK and the tests. For install steps and everyday use, start with the [README](../README.md).

## Backends

- **Apple Silicon (macOS):** uses Apple MLX through `mlx` and `mlx-vlm`. It installs no `torch`, `torchvision` or `torchaudio`.
- **Windows and Linux:** use llama.cpp by default, with Google's GGUF files (Q8, about 0.9 GB) and its Vulkan build, which runs on NVIDIA, AMD and Intel graphics cards (or its CPU build when there's no usable card). The engine downloads a pinned llama.cpp release on first use and sends text as the tokenizer's own token ids, so results match PyTorch. On first run `egemma2 tune` checks llama.cpp against PyTorch reference vectors on a fixed test set (text, 8 drawn pictures, 8 made-up sounds; it passes when search results don't change) and times it. It also times PyTorch when installed, or estimates it from a table of measured cards, and keeps or offers PyTorch only when it would index this library at least 25% faster. The pick is saved in `runtime.json` in egemma2's data folder; `EGEMMA2_BACKEND=torch|llama` overrides it. llama.cpp can't run the language and role probes or embed video, which need PyTorch or MLX. Switching runtime re-embeds the library, since each runtime's vectors are tagged with it.
- **PyTorch on Windows and Linux** (the `torch` extra): PyTorch with transformers. Watch has Windows and Linux versions of its file, power and scheduling code. See [WINDOWS_PORT.md](WINDOWS_PORT.md) and [LINUX.md](LINUX.md) for install steps, what changed and what is still untested on real hardware.
- **GPUs on PyTorch:** NVIDIA cards run through CUDA and AMD Radeon cards through AMD's ROCm build of PyTorch. Both use PyTorch's `cuda` device, so the engine picks the GPU and bf16 the same way. AMD has been tested on Windows only, on an RX 5500 XT. Setup and speeds are in [WINDOWS_PORT.md](WINDOWS_PORT.md#amd-gpus-rocm).

The engine maps text, code, images, audio, video and mixes of them into one shared 768-dimensional vector space. It loads only the parts of the model a job needs, and it can cut vectors to fewer dimensions (Matryoshka truncation).

v0.2.0 adds a SQLite index that stores several chunks per file, search that mixes keywords and meaning, time-limited background indexing, and a read-only stdio MCP server. The v0.1 one-vector-per-file index and the on-demand OpenAI-compatible HTTP server are still there.

## Why this stack on an 8 GB Apple M1

- **8-bit model by default** (`mlx-community/embeddinggemma-2-8bit`): a 1.23 GB full checkpoint. Its vectors have a cosine similarity of at least 0.9998 against FP32 for text, image, audio, video and mixed inputs.
- **Loads only the parts it needs.** It drops unused weights before it loads another profile. These are rough 8-bit sizes of the loaded model, not peaks during inference:
  - `text_probe_only` (the early-exit Layer-2 text classifier, layers 0–2): about 158 MB of RAM
  - `text` (the full text and code model): about 280 MB
  - `vision` (text, images and video): about 620 MB
  - `audio` (text and audio): about 880 MB
  - `all` (everything): about 1.23 GB
- **No background process by default.** Use it as a fast CLI, or start the local HTTP server when you need it (`egemma2 serve`). The server unloads the model when idle (`--idle-timeout 300`).
- **Shorter vectors (Matryoshka Representation Learning, MRL).** Cut vectors to `512`, `256` or `128` dimensions. They are L2-normalised again automatically.

## Model variants

Pick a model with `--model <alias-or-repo>` or `export EGEMMA2_MODEL=...`:

| Alias | Hugging Face Repo | Disk Size | Notes |
|---|---|---|---|
| `8bit` *(default)* | `mlx-community/embeddinggemma-2-8bit` | ~1.23 GB | Best balance of RAM and quality (>= 0.9998 cos vs FP32) |
| `bf16` | `mlx-community/embeddinggemma-2-bf16` | ~1.48 GB | Full BF16 precision, fastest on Apple Silicon |
| `6bit` | `mlx-community/embeddinggemma-2-6bit` | ~1.17 GB | Slightly smaller text weights |
| `mxfp8` | `mlx-community/embeddinggemma-2-mxfp8` | ~1.23 GB | Microscaling FP8 quantization |
| `google` | `google/embeddinggemma-2` | ~1.48 GB | Official Google DeepMind BF16 checkpoint |

On Windows and Linux the PyTorch backend uses `google/embeddinggemma-2`. Its settings (`EGEMMA2_BACKEND`, `EGEMMA2_DEVICE`, `EGEMMA2_DTYPE`) are in [WINDOWS_PORT.md](WINDOWS_PORT.md#settings).

## Command-line examples

From the repo, run `uv run egemma2`, or install a global command with `uv tool install --editable .`. The examples assume `egemma2` is on your `PATH`.

### Check the backend and cache

```bash
egemma2 info
```

### Embed any kind of file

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

### Compare queries and files across kinds

```bash
egemma2 similarity \
  -q "cats sleeping on a couch" \
  -q "a voice reading a sentence" \
  --image cats.jpg \
  --audio speech.wav \
  --video clip.mp4
```

### Index and search (SQLite)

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

Default database paths:

- `~/.local/share/egemma2/index_v2.db` for `index --deep`, `watch`, `context` and `mcp`.
- `~/.local/share/egemma2/index.db` for plain `index`.

Without `--db`, `search` uses the v0.2 index if it exists. Otherwise it falls back to v0.1, unless you ask for v0.2 with `--v2`. `--deep` does not overwrite or convert a v0.1 index. To move, index the source folders again into a separate database. Pass `--db` to use a custom index the same way across commands.

A tiny index gives noisy scores across kinds. Pass `--min-z 0` (or a lower value than the default `2.0`) when you search a small index for images or audio. See [WINDOWS_PORT.md](WINDOWS_PORT.md#search-in-small-indexes).

## Language and content probes

The probes are small classifiers that read the model's own internal signals. They run on their own or during embedding.

### Audio (`egemma2 probe-audio`, `/v1/audio/probe`)

- Uses only `audio_tower`. If a clip is near silent (RMS `≤ 0.003`), it skips loading the model.
- Prefers `assets/audio_lid_probe_v3.npz`: 20 classes (17 spoken languages, plus `other_speech`, `music` and `non_speech`). It is published at [`Zenbu/embeddinggemma-2-audio-lid-probe`](https://huggingface.co/Zenbu/embeddinggemma-2-audio-lid-probe). See the [v3 release eval](evals/PROBE_V3_RELEASE_EVAL.md), the [v3 OOD eval](evals/PROBE_V3_OOD_EVAL.md) and the [v3 training report](audio_lid_report_v3.json). If v3 is missing, it falls back to v2, then v1.

How to read the result with a v2 or v3 head:

- `label` is the main spoken language (including `other_speech`), or `music`, or `non_speech`. A few borrowed words in another language do not change the main language.
- `language_confident` says whether you can rely on a named `primary_language`. It is true only when all of these hold: that language clears its calibrated threshold, music does not outweigh speech, and at least 2 s of speech were heard. (On conversational English and Mandarin, accuracy drops from about 98% at 3 s or more to 30–60% under 1.5 s.) It never changes `label`.
- `has_music`, `music_ratio` and `p_music` report music in general. The probe does **not** tell sung vocals from an instrumental backing. On MUSDB18 both fire `music`.
- Use `has_english_speech` for search that should include any English. Use `is_pure_english_speech` (also `is_english_speech`) to rank English-only clips first. A bilingual clip can pass the first and fail the second.
- `speech_ratio` and `music_ratio` are fractions of **overlapping windows**. `speech_seconds` is that ratio times the clip length. So both are approximate.
- `p_en_speech` is a score weighted by purity over the windows that have speech, when there are any. It is not a fraction of the clip.

In v1, language and gate decisions still use one window for the whole clip.

### Text (`egemma2 probe-text`, `/v1/text/probe`)

- Reads Layer 2 (`layers[2]`, 512-d). It can run alone through the early-exit `text_probe_only` profile (about 158 MB of RAM, 10.7x faster than running all 24 layers). It also runs during `embed_texts`, `embed_items`, `embed_file` and `index`.
- Ships `assets/text_lid_probe_v1.npz`: 20 classes (17 written languages, plus `other_lang`, `code` and `noise`). There is also an optional, experimental 7-class `content_role` head (`assets/text_role_probe_v1.npz`). Both are published at [`Zenbu/embeddinggemma-2-text-lid-probe`](https://huggingface.co/Zenbu/embeddinggemma-2-text-lid-probe).
- Checked on Colab PyTorch T4 (`bfloat16` and `float32`) against MLX 8-bit: `16/16` predictions matched exactly, and the lowest Layer-2 feature cosine was `0.999887`. See the [text release eval](evals/TEXT_PROBE_V1_RELEASE_EVAL.md), the [text OOD eval](evals/TEXT_PROBE_V1_OOD_EVAL.md) and the [training report](text_lid_report_v1.json).

### Mixed text and media

Layers 0–4 use bidirectional `sliding_window = 512` attention. Text next to `<|image|>` or `<|audio|>` shifts only a little near the boundary once the trailing space tokens next to the media are masked (`build_body_token_mask`). So captions and pages of `>= 5` tokens stay accurate during the main pass, with no second text-only pass. An item that is only `<|image|>` or `<|audio|>`, with no text, returns `None`. For those, `text_probe` runs on the extracted or OCR text instead.

## Watch in detail

Watch indexes folders in short, resumable runs. These commands show the basics:

```bash
# Preview discovery without modifying the configured index or watch state
egemma2 watch ~/Documents/notes --dry-run --json
# Run one resumable slice, then exit
egemma2 watch ~/Documents/notes --max-minutes 10
# Preview the native helper and LaunchAgent setup without changing the host
egemma2 watch ~/Documents/notes --setup --dry-run --json
```

### Per platform

- **macOS:** a LaunchAgent runs scheduled slices. A Swift helper app does OCR and rendering.
- **Windows:** Task Scheduler runs scheduled slices instead of a LaunchAgent. Watch skips OneDrive placeholders and Windows system folders. pypdfium2, Windows OCR and headless Edge do the helper's work. See [WINDOWS_PORT.md](WINDOWS_PORT.md#scheduled-watch-on-windows).
- **Linux:** a systemd user timer runs scheduled slices. Watch reads power, heat and idle state from `/sys` and the desktop. It skips `/usr`, `/opt`, `/run` and network mounts. It uses the same in-process helper, with tesseract or RapidOCR and headless Chromium. See [LINUX.md](LINUX.md#background-runs-with-systemd).

### Finding files and resuming

- With no paths, `egemma2 watch` scans `~/Documents`, not `/`.
- On local APFS, Watch saves its place **inside** a large folder. It sends newly found files to the index in small batches. You can search the opening chunks before Watch has found every file.
- To resume, point later slices at the same roots, `--db` and `--state-dir`.
- Keep the database and state outside the scanned folders when you can. Otherwise their own writes can make a saved folder position invalid.
- An interrupted scan, a folder Watch may not read, or an unplugged drive does not count as a deletion.

`--dry-run` previews which files are eligible, with the same time limit, in a throwaway database. It does not open the configured index or the extraction journal, load the model, or save a checkpoint for a real run.

Watch's JSON output separates roots that are complete, partial or skipped (`roots_complete`, `roots_partial`, `roots_skipped`) from queued work, skip reasons, time spent finding files, and how many chunks were embedded. A run that timed out with no embeddings has not always finished finding files.

### iWork files on macOS

On macOS, Watch and `index --deep` can read text from single-file iWork documents with an IWA archive layout, and from old Keynote archives with `index.apxl`. They use the built-in iWork Spotlight importer on a temporary copy, in test mode. This does not add the document to the Spotlight index.

- Private keys and `.key` files that aren't Keynote files stay out of the index.
- Folder packages, encrypted archives and files the importer can't read are not supported.
- The ZIP check caps both the file size and the unpacked contents at 128 MiB.

### What Watch skips

By default Watch skips system folders and installed apps:

| Platform | System | Apps |
|---|---|---|
| macOS | `/System`, `/Library`, `/usr`, `/bin`, `/sbin`, `/etc` | `/Applications` and `.app`, `.framework`, `.bundle`, `.kext`, `.pkg` bundles |
| Windows | `C:\Windows`, `ProgramData` | `Program Files`, Store and Steam folders |
| Linux | `/usr`, `/etc`, `/boot`, `/lib` | `/opt`, `/snap` |

The plain-text output says how many were skipped and which flag lifts them.

- `--include system` and `--include apps` index a whole category. `--include-system` and `--include-apps` are short forms of each. System never includes apps.
- `--allow PATH` indexes one folder or file that a built-in rule would skip, such as an app's folder in `~/Library` or `AppData`.
- `--deny PATH` keeps one out.
- The most specific `--allow` or `--deny` entry wins. A tie goes to deny. Rules that match inside an allowed folder still apply.
- Nothing lifts the hard floor: Watch's own database and state, device paths, links, pipes, cloud placeholders and other mounted volumes.
- Taking a flag away, adding a `--deny` entry or a `.noindex` file, or moving files somewhere Watch skips, removes them from search after the next full pass. Watch removes a file only once it has looked at every folder above it. A folder it couldn't open, a drive that isn't connected or a file that is only in the cloud never counts.

See [WINDOWS_PORT.md](WINDOWS_PORT.md#choosing-what-watch-indexes) for the full rule and examples.

Known secrets, caches, packages, cloud-only placeholders and protected folders are skipped outright, not left for later. Watch builds Markdown images only from the document's own folder. It renders HTML from an isolated copy, without nearby local files.

Unsupported filesystems show as partial in a timed run. A run with no time limit, if you ask for one, can use a slower walk.

### Order of work and when Watch stops

Watch indexes the opening chunks of each file first. It fills in the rest as time and system conditions allow. By default it stops on battery (`--on-battery` turns that off), in Low Power Mode, and under serious or critical heat.

### Process priority

By default (`--priority low`, or `"priority": "low"` in saved settings) a Watch run lowers its own priority when it starts. Every operating system decides which program gets the processor next. Low priority means: when anything else wants the processor or the disk, serve that first, and give Watch what's left. So Watch keeps working on a busy computer, only more slowly, and your apps don't slow down because of it. It doesn't make Watch do less in total. It changes who waits.

- On macOS this is the background band that Time Machine and Spotlight use (efficiency cores; disk reads wait behind everyone else's).
- On Linux it is niceness 19 and the idle scheduling class.
- On Windows it is below-normal priority.

It affects only Watch and the helpers it starts, and it needs no administrator rights. At low priority Watch no longer pauses just because the CPU is busy.

With `--priority normal`, or when lowering fails, Watch pauses while other programs use most of the CPU (90% on 8 or more cores). It checks again within the same time limit. If the computer stays busy, the run is put off and a later run picks it up.

### Catch-up mode

The schedule runs 10 minutes twice a day. That keeps an index fresh, but it would take days to build a first index of a whole home folder.

While an index still has a backlog (a watched folder hasn't finished its first pass, or found files are waiting), an hourly catch-up job (`egemma2 watch --catch-up`) does more. The saved `catch_up` setting chooses how:

- `overnight` (default): runs from 01:00 to 07:00 (`overnight_hours`) at normal priority. It doesn't pause for a busy CPU, and it keeps the computer awake while it works (caffeinate on macOS, systemd-inhibit on Linux, the system "keep awake" request on Windows).
- `idle`: runs up to 55 minutes at low priority, once nobody has touched the keyboard or mouse for 15 minutes.
- `off`: does nothing.

With no backlog, a catch-up run ends at once without loading the model. Battery, Low Power and heat holds always apply. Nothing wakes a sleeping computer, so leave it plugged in and awake overnight.

`watch --setup` prints the catch-up job next to the regular one. Installing it is optional. `/v1/watch/summary` reports the backlog. Once every file has been found, it also estimates the time left.

### Scheduled runs on macOS

For scheduled runs and native OCR and rendering, `watch --setup --json` builds `~/Applications/Egemma2Helper.app` with `/usr/bin/swiftc` and prints the setup plan. It does **not** create a signing identity, grant Full Disk Access, or install or start a job. Follow the printed steps to:

1. sign the helper with a local identity,
2. grant access,
3. check the roots you want, and
4. install the LaunchAgent, only if you want scheduled runs.

### Rollout status and measurements (macOS)

The [on-AC M1 checkpoint](DESIGN_V02.md#44-delivery-plan-resumable-whole-disk-discovery) passed with the installed helper, real MLX and two temporary roots. The first CLI hit took 5.15 s while one root was still incomplete. Watch resumed the same scan without embedding the finished parts again. It kept the renamed file's chunk and removed one confirmed deletion. This was a small test setup, not a whole-disk benchmark.

A read-only trial on five real folders confirmed that folder and media scans resume without repeating finished embeddings. It also found a PDFKit response that disconnected the helper. The helper now repairs bad PDF text before encoding it.

A fix for memory use with long text kept the embeddings the same and passed a short profile. But the next 10-minute slice peaked at **1,560 MiB RSS**, over the **1,350 MiB** budget, with two roots still partial and the source files unchanged. Profiling traced the climb to per-batch unloading, which reloaded `GemmaTokenizer` 77 times. These changes brought the serial M1 test down to **961 MiB MLX / 752 MiB RSS**:

- reusing `TokenizersBackend` directly,
- keeping the active tower loaded across back-to-back batches of the same phase,
- evaluating audio, vision and long text step by step, with tower cache clearing,
- resizing images one at a time.

They also passed tests for repeated reloads and for 30 s audio parity.

In a fresh five-folder rerun on that build, the first searchable record appeared after **6.06 s**. All seven measured slices stayed under the unchanged **1,350 MiB RSS** budget (peak **1,028 MiB**). Watch stopped on battery power during slice seven, with three roots complete, two partial and 76 jobs queued. At that point the separate test index held 4,644 vectors, with no source changes and no vectors written twice.

The trial was accepted and closed early on that evidence. Finishing the full set of files and the wider-root check were not verified. The default roots are unchanged, and wider coverage is **not enabled**.

## Read-only MCP server (stdio)

After you build a v0.2 index, set up an MCP client to launch `egemma2 mcp` over stdio. This example is for a client that uses `mcpServers`. Use absolute paths, especially for GUI clients:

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

The client can call `search(query, modalities, scope, top_k, group_by_file)`, then `get_context(path, chunk_index, window)` for nearby indexed chunks and inherited folder context. The MCP server does not start an HTTP listener. It has no tools for indexing or for editing folder context.

## Local HTTP server (OpenAI-compatible and multimodal)

```bash
# Load the model on demand; release weights after 5 minutes of inactivity.
egemma2 serve --port 8174 --idle-timeout 300
```

The server also has routes for search, find-similar, folder notes, thumbnails, and Watch status and runs, all over the v0.2 index. The launcher and other local clients use them. See [SERVER_API.md](SERVER_API.md). It answers only on loopback with a local `Host` header. It refuses browser requests that carry an `Origin`.

An idle timeout or `POST /v1/unload` releases the MLX model weights and clears the MLX cache. The tokenizer and any loaded processor stay in memory for reuse until the server shuts down. So idle memory after inference can be higher than at a cold start.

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

Multimodal `/v1/embeddings/multimodal` call. It takes local file paths, URLs or `data:` base64 URIs:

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

This example calls the text probe on its own, then releases the model weights. The audio probe is at `POST /v1/audio/probe`.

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

To search a v0.2 index that already has files in it, embed the query with the index's own model and dimension:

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

- `search_v2` also takes text alone, for keyword-only search.
- The top-level SDK has `chunk_text` and `TextChunk` for chunking on their own, and `WatchConfig`, `run_watch_slice` and `WatchStats` for indexing from code.
- `VectorStore` and `SearchHit` are the legacy API. `StoreV2` and `HybridSearchHit` are separate.

## What's in v0.2

- **Deep indexing:** text, code, JSON/JSONL and logs are split by their structure first. Oversized blocks are split with deterministic FastCDC. Vectors are deduplicated. Text that fails the prose check is indexed for keyword search (FTS5) only. Standalone images stay pure visual vectors, while Markdown diagrams and visual documents can make mixed chunks. On macOS the helper adds screenshot OCR, PDF extraction and rendering, and WebKit snapshots with the network blocked.
- **Hybrid search:** meaning scores are calibrated per bucket, then combined with FTS5 term coverage, folder context and media-only search. The SQLite index scans `float16` vectors exactly up to 500,000 unique vectors. Above that it uses a packed 1-bit shortlist, with separate calibration sampling.
- **Watch:** separate text, vision and audio phases, opening chunks first, and backfill that can resume. Watch skips cloud-only placeholders, follows moved files by inode, and sets aside extractors that stall. Separate phases limit the weights kept in memory, but inference needs more on top. On the serial M1 test, MLX allocations peaked at about 961 MiB across a Watch slice, against at most 857 MiB of active MLX allocations right after each load.

[DESIGN_V02.md](DESIGN_V02.md) covers the algorithms, the storage schema and the macOS design.

## Tests

The weight-free tests don't load the model. Tests that need the real weights carry the `weights` marker. CI runs this same command on Linux, Apple Silicon macOS and Windows:

```bash
uv run pytest -q -m "not weights"
```

The Apple Silicon hardware group has **13 tests**. Run them one after another in a fresh process, with the watch test first, so other inference doesn't inflate its peak RSS. The on-AC discovery checkpoint is skipped unless `EGEMMA2_VERIFY_WATCH_CHECKPOINT=1`, so a default run reports 12 passed and 1 skipped:

```bash
uv run pytest tests/test_v02_mlx_e2e.py tests/test_engine.py -q
```

## Prior art

- **[Google DeepMind: EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2)** (Apache 2.0) and **[MLX / `mlx-vlm`](https://github.com/Blaizzy/mlx-vlm)** (`mlx-community/embeddinggemma-2-8bit`): the open multimodal weights and the native Apple Silicon Metal runtime.
- **[DigUp](https://github.com/ARahim3/DigUp)** (MIT, Abdur Rahim): early local desktop search with EmbeddingGemma 2. Its open-source design shaped our v0.2 cross-modality z-score calibration, coverage-based hybrid fusion, `has_words`/`has_prose` gates, `SF_DATALESS` iCloud placeholder guard, `.ts` MPEG-TS disambiguation, 8×8 average-hash video shot detection, `-50 dBFS` audio silence gating, screenshot xattr/OCR handling, and power and heat throttling.
- **[Omni (`omni-macos`)](https://github.com/hanxiao/omni-macos)** (Apache 2.0, Han Xiao, [`arXiv:2608.05543`](https://arxiv.org/abs/2608.05543)): shaped our FastCDC content-defined chunking, extraction quarantine journal, headroom-based MLX unified-memory and cache caps, interactive GPU yielding, and 1-bit binary prefilter.
- **[QMD](https://github.com/tobi/qmd)** (MIT, Tobi Lütke): inspired folder context tags that pass down the tree, and the agent-first CLI and MCP retrieval design.
