# egemma2-engine

An ultralight, local-first **multimodal embeddings engine** for Apple Silicon (macOS) powered by **Google EmbeddingGemma 2** and **Apple MLX**.

Maps **text, code, images, audio, video, and interleaved combinations** into one shared 768-dimensional vector space—with **zero PyTorch**, **selective modality loading**, **Matryoshka dimension truncation**, a **single-file SQLite vector store**, and an **on-demand OpenAI-compatible HTTP server** with automatic idle memory unloading.

## Why This Stack for Apple M1 (8 GB RAM)

- **Native Apple Metal (MLX):** Uses `mlx` + `mlx-vlm` (zero `torch`, `torchvision`, or `torchaudio`).
- **8-bit Quantized Default (`mlx-community/embeddinggemma-2-8bit`):** 1.23 GB full checkpoint with **>= 0.9998 cosine similarity vs FP32** across text, image, audio, video, and interleaved inputs.
- **Selective Tower Loading:** Automatically drops unused weights before allocating unified RAM:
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

`egemma2` is installed globally as a `uv` tool (and runnable via `uv run egemma2` inside this repo).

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
# Recursively index mixed folders (text, code, images, audio, video)
# Uses SHA-256 content hashes so re-runs skip unchanged files
egemma2 index ~/Documents/notes ~/Pictures/refs --db ~/.local/share/egemma2/index.db --dim 256

# Search across ALL modalities with text, image, audio, or video (with optional probe filters)
egemma2 search "sunset over mountains" --db ~/.local/share/egemma2/index.db
egemma2 search "quarterly revenue" --lang en --confident-only --exclude-noise
egemma2 search --image reference.jpg --modality image,video
egemma2 search "binary search implementation" --task CodeRetrieval --modality code --role source_code
```

### 5. On-Demand Local HTTP Server (OpenAI-Compatible + Multimodal)

```bash
# Lazy-loads on first request (~70 MB idle) and auto-unloads after 5 min of inactivity
egemma2 serve --port 8174 --idle-timeout 300
```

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

Release unified RAM immediately whenever you want (standalone probe endpoints are also exposed on `POST /v1/text/probe` and `POST /v1/audio/probe`):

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

## Model Variants

Switch models via `--model <alias-or-repo>` or `export EGEMMA2_MODEL=...`:

| Alias | Hugging Face Repo | Disk Size | Notes |
|---|---|---|---|
| `8bit` *(default)* | `mlx-community/embeddinggemma-2-8bit` | ~1.23 GB | Best RAM/quality ratio (>= 0.9998 cos vs FP32) |
| `bf16` | `mlx-community/embeddinggemma-2-bf16` | ~1.48 GB | Full BF16 precision, fastest on Apple Silicon |
| `6bit` | `mlx-community/embeddinggemma-2-6bit` | ~1.17 GB | Slightly smaller text weights |
| `mxfp8` | `mlx-community/embeddinggemma-2-mxfp8` | ~1.23 GB | Microscaling FP8 quantization |
| `google` | `google/embeddinggemma-2` | ~1.48 GB | Official Google DeepMind BF16 checkpoint |

## Roadmap

See [docs/DESIGN_V02.md](docs/DESIGN_V02.md) for the full v0.2 design specification, verified formulas, and macOS guardrails.

### 1. Deep Chunking & Role-Aware Ingestion
- **Two-Tier Structure → FastCDC Chunking (`egemma2 index --deep`):** Format-aware structural splits first (Markdown headings, top-level `def`/`class` blocks, JSONL records, deduplicated log stack traces), with deterministic SplitMix64 FastCDC Gear-hash subdivision (`900–4000` chars) only on oversized blocks and section breadcrumbs baked into `chunk_key`—paired with 30 s silence-gated (`-50 dBFS`) audio windows and three-phase execution (`text` → `vision` → `audio`, peak model RAM ≤ 857 MB).
- **Audio probe training & evals:** [v3 release evaluation](docs/evals/PROBE_V3_RELEASE_EVAL.md) · [v3 OOD evaluation](docs/evals/PROBE_V3_OOD_EVAL.md) · [v3 training report](docs/audio_lid_report_v3.json) · [v3 Colab trainer](scripts/colab_train_audio_probe_v3.py) · [Hugging Face (`Zenbu/embeddinggemma-2-audio-lid-probe`)](https://huggingface.co/Zenbu/embeddinggemma-2-audio-lid-probe) (plus legacy [v2 design recipe](docs/AUDIO_PROBE_V2_PLAN.md)). The v2/v3 runtime pools overlapping 125-frame windows on clips longer than 150 valid tower frames; shorter clips use one window.
- **Text probe training & evals:** [v1 release evaluation](docs/evals/TEXT_PROBE_V1_RELEASE_EVAL.md) · [v1 OOD evaluation](docs/evals/TEXT_PROBE_V1_OOD_EVAL.md) · [LID report](docs/text_lid_report_v1.json) · [role report](docs/text_role_report_v1.json) · [trainer](scripts/colab_train_text_probe_v1.py) · [Hugging Face (`Zenbu/embeddinggemma-2-text-lid-probe`)](https://huggingface.co/Zenbu/embeddinggemma-2-text-lid-probe). Pools `64`-token sliding windows (`hop = 32`, single window up to `80` tokens) over `NFC`-normalized body tokens on Layer 2 (`512`-d) with short-text confidence scaling (`BAYESIAN_PRIOR_TOKENS = 6.0`, `MIN_PROSE_TOKENS = 5`).
- **Two-Pass "First-Share" Indexing:** Index the opening share (first ~25 pages / opening chunk) of every file in Pass 1 so the whole disk becomes searchable within minutes, then backfill deep chunks in later quiet passes (`sets_scale = 0`).
- **Role-Aware HTML, Logs, JSON & Numeric Exports:** Filter non-semantic artifacts by role/path (`tokenizer.json`, lockfiles, generated schemas, keys/secrets, ML datasets) rather than blanket file size; keep authored HTML templates raw in a separate `code` scope while translating saved webpages/exports into structure-preserving text; collapse repeated boilerplate lines in crash/debug logs; route mostly-numeric data tables and short stubs (`has_words` / `has_prose` gates) to lexical `FTS5` only.
- **Rich Document Parsers & Shot-Boundary Video:** Native extraction for `.pdf`, `.epub`, `.docx`, `.xlsx`, and `.pptx`; 8×8 average-hash shot-boundary detection (`≤ 4` bits Hamming) for video so static screen recordings aren't redundantly embedded at fixed 1 fps.

### 2. Visual Rendering & Interleaved Multimodal Composites
- **Air-Gapped WebKit Screenshot Embeddings (HTML & Visual PDFs):** Windowless macOS `WKWebView` (`WKWebsiteDataStore.nonPersistent()` + `WKContentRuleList` blocking all `http`/`https`/`ws` traffic, max 2 viewports, zero Chrome/Playwright) for visual HTML dashboards/reports, plus rendered pages for low-text/scanned PDFs.
- **macOS Vision OCR on Screenshots:** Detect screenshots via `com.apple.metadata:kMDItemIsScreenCapture` xattr and run Apple's Vision OCR into SQLite `FTS5` so exact error codes, invoice numbers, and UI text inside images match lexically.
- **Disciplined Interleaved Composites + Semantic Directory Vectors:** Keep standalone photos as single pure `<|image|>` vectors—paired with `rel_path`/OCR in `FTS5` and one text-pass `dir_vec` per unique folder for conceptual/multilingual path matching—reserving `<|image|>` composites for true co-authored artifacts: Markdown + inline diagrams, visual HTML/PDF text + viewport screenshot, captioned social media posts, and multi-image folder gists (`composite_vision`, `folder_gist`).

### 3. Whole-Disk Scheduled Background Indexer (macOS)
- **TCC-Safe `Egemma2Helper.app` + `launchd` (`egemma2 watch`):** Tiny `/usr/bin/swiftc` helper bundle signed with a local Keychain code-signing cert so Full Disk Access sticks across updates without mid-session TCC prompts—running on schedule (`ProcessType: Background`, `LowPriorityBackgroundIO`, `Nice: 19`) and doubling as a zero-PyObjC bridge for Vision OCR, `WKWebView`, IOKit power/HID idle, and thermal state.
- **Smart Self-Throttling & Unified Memory Ceiling:** Holds on Low Power Mode, `.serious`/`.critical` thermal states, or battery (opt-in override); checks non-self CPU load and HID idle pacing; yields background batches (`0.25 s` bound) during interactive queries; enforces headroom-based `mx.set_memory_limit` + `mx.set_cache_limit` bounds; respects per-run time budgets (`--max-minutes 10`).
- **macOS Filesystem Guardrails:** Kernel-fast `lstat()` `SF_DATALESS` (`0x40000000`) check so iCloud/OneDrive placeholders never trigger cloud downloads; MPEG-TS `0x47` magic-byte check to distinguish `.ts` video from TypeScript; `(st_dev, st_ino)` move tracking; `CACHEDIR.TAG` detection; extraction quarantine journal (`extracting.json` / `quarantine.json`) so one corrupt file can never wedge future runs.

### 4. Search Quality, Scaling & Agent Integration
- **Hybrid Coverage Fusion & Per-Bucket Calibration:** Per-bucket mean-centered z-score (`text`, `image`, `audio`, `video`, `composite_vision`, `folder_gist`) with shared global std dev (`z_gate = 2.0`), fused with SQLite `FTS5` coverage (`w_m * max(z, 0) + w_w * coverage^1.5 + kind_hint`), explicit media-only & multimodal query dispatch, lookup-query detection for IDs/codes, and strong-hit folding (`< 0.5 * top_score`).
- **Normalized `vectors(chunk_key)` Storage & Fast `float16` Scan:** Separate `vectors(chunk_key)` from `chunks(file_id, chunk_key)` for true cross-file disk/RAM deduplication; exact blocked `float16` scan up to 500K vectors (measured **6.93 ms / 48.8 MiB** at `100K × 256d` on M1), with reservoir-calibrated 1-bit prefiltering only above 500K.
- **Separate Scopes, Folder Context & First-Class MCP Server:** Keep `code` in its own scope (`--scope code`), attach tree-level folder descriptions (`egemma2 context add`), expose `search(...)` and `get_context(...)` over MCP alongside the HTTP API, and verify golden-vector parity on runtime upgrades.

## Acknowledgements & Prior Art

- **[Google DeepMind — EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2)** (Apache 2.0) and **[MLX / `mlx-vlm`](https://github.com/Blaizzy/mlx-vlm)** (`mlx-community/embeddinggemma-2-8bit`) for the open multimodal weights and native Apple Silicon Metal runtime.
- **[DigUp](https://github.com/ARahim3/DigUp)** (MIT, Abdur Rahim) — Pioneering EmbeddingGemma 2 local desktop search whose clean open-source design directly informs our planned v0.2 cross-modality z-score calibration, coverage-based hybrid fusion, `has_words`/`has_prose` gates, `SF_DATALESS` iCloud placeholder guard, `.ts` MPEG-TS disambiguation, 8×8 average-hash video shot detection, `-50 dBFS` audio silence gating, screenshot xattr/OCR handling, and power/thermal throttling policy.
- **[Omni (`omni-macos`)](https://github.com/hanxiao/omni-macos)** (Apache 2.0, Han Xiao, [`arXiv:2608.05543`](https://arxiv.org/abs/2608.05543)) — Influenced our planned FastCDC content-defined chunking, extraction quarantine journal, headroom-based MLX unified-memory/cache caps, interactive GPU yielding, and 1-bit binary prefilter architecture.
- **[QMD](https://github.com/tobi/qmd)** (MIT, Tobi Lütke) — Inspired hierarchical folder context tags and agent-first CLI/MCP retrieval ergonomics.
