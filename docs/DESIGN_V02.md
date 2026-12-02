# `egemma2-engine` v0.2 Design Specification

This document specifies the verified formulas, chunking architecture, storage schema, and macOS systems guardrails for evolving `egemma2-engine` from a single-pass CLI/SDK into a cool-running, whole-disk, interleaved multimodal search and RAG engine tailored for **8 GB Apple Silicon Macs**.

Empirical ranking formulas, macOS filesystem guardrails, and unified-memory patterns draw on open-source prior art—especially **[DigUp](https://github.com/ARahim3/DigUp)** (MIT, built on EmbeddingGemma 2), **[Omni (`omni-macos`)](https://github.com/hanxiao/omni-macos)** (Apache-2.0, `arXiv:2608.05543`), and **[QMD](https://github.com/tobi/qmd)** (MIT)—combined with live measurements on this M1 MacBook Air.

---

## 1. Hybrid Ranking, Query Modes & Cross-Modality Calibration

### 1.1 Per-Bucket Z-Score Calibration (Unimodal + Composite Safe)
Live testing on `mlx-community/embeddinggemma-2-8bit` (`256d`) confirmed that EmbeddingGemma 2's 24 bidirectional attention layers place interleaved `text + <|image|>` embeddings in their **own higher-baseline cone** (background mean cosine $\approx 0.63\text{–}0.66$ vs. $\approx 0.57$ for pure text and $\approx 0.60$ for pure images—*not* a linear interpolation between text and image).

To rank unimodal and composite segments fairly on one scale without letting interleaved prompts artificially outscore pure media:

1. Compute cosine similarity $c_i = \mathbf{q} \cdot \mathbf{v}_i$ across all stored vectors (`float16` blocked scan; measured **6.93 ms** and **48.8 MiB RAM** for `100,000 × 256` vectors on Apple M1).
2. Group segments by **`centering_bucket`** $\in \{\text{text}, \text{image}, \text{audio}, \text{video}, \text{composite\_vision}, \text{folder\_gist}\}$.
3. Compute per-bucket means $\mu_b$ over rows marked `sets_scale = 1`, **excluding** exact self-matches ($c_i > 0.9995$) and late-pass backfill chunks of long books/PDFs (so neither a 1,000-page PDF nor querying with an already-indexed photo skews bucket statistics):
   - Use $\mu_b$ when bucket $b$ has $n_b \ge 20$ scale-setting rows; otherwise fall back to the global mean $\mu_{\text{all}}$.
4. Center each score $\tilde{c}_i = c_i - \mu_{b(i)}$ and normalize by a **single shared global standard deviation** across all centered scale-setting rows (per-bucket std dev inflates narrow buckets and degrades top-1 accuracy):
   $$z_i = \frac{\tilde{c}_i - \bar{\tilde{c}}}{\max(\sigma_{\text{global}},\, 0.02)}$$
5. When grouping by file (`group_by_file = True`), keep each `file_id`'s max-$z$ segment.

### 1.2 Coverage-Based Hybrid Fusion & Query-Mode Dispatch
Pair dense meaning (`z`) with SQLite `FTS5` (Porter stemming over `title`, `rel_path`, `ocr_text`, and `body`, weighted `bm25(fts, 3.0, 1.0, 1.5, 1.0)`):

- **Text queries (`egemma2 search "query"`):**
  - **Semantic directory boost (`dir_vec`):** Each unique directory path (plus any inherited `contexts` description) is embedded **once** in the `text` pass (~1–2 s total across an entire disk) and scored against the `text` bucket ($\mu_{\text{text}}, \sigma_{\text{global}}$) to yield $z_{\text{dir}}$. A file's effective semantic score combines its best segment $z$ with a capped directory boost ($w_{\text{dir}} = 0.35$):
    $$z_{\text{eff}} = z + \min\!\big(0.75,\; 0.35 \cdot \max(z_{\text{dir}} - 1.0,\, 0)\big)$$
    This lets conceptual/multilingual queries like `"beach in Brazil"` push a `1.65σ` beach photo inside `Pictures/Rio 2025` ($z_{\text{dir}} = 2.4$) past `z_gate = 2.0`, while keeping unrelated sibling files in the same folder ($z \approx 0$) well below `2.0` so folders never flood results.
  - **Qualification gate (enables honest "nothing found"):** File qualifies if $z_{\text{eff}} \ge 2.0$ (`z_gate`) **or** lexical term coverage $\text{cov} \ge 0.5$ (fraction of non-stopword query terms matching the file in `FTS5`, including `rel_path`).
  - **Fused score:**
    $$\text{score} = w_{\text{meaning}} \cdot \max(z_{\text{eff}}, 0) + w_{\text{words}} \cdot \text{cov}^{1.5} + \mathbb{I}[\text{kind\_hint}]$$
  - Weights: $w_{\text{meaning}} = 1.0$, $w_{\text{words}} = 2.0$ (`personal` scope) or $w_{\text{words}} = 1.0$ (`code` scope).
  - **Lookup detector (`is_lookup`):** If every query term contains a digit and either contains a letter (`TRX50`, `K7Q2LM`) or has length $\ge 4$ (`4815162342`), flip to $w_{\text{meaning}} = 0.5$, $w_{\text{words}} = 2 \cdot w_{\text{words}}$.
  - **Kind hints:** Strip modality words (`screenshot`, `video`, `pdf`, `photo`, `audio`) from FTS5 query terms and add $+1.0$ when `file.kind` matches.
  - **Strong-hit folding:** Mark trailing hits with $\text{score} < 0.5 \cdot \text{score}_{\text{top}}$ as `weak = True`.
- **Media-only queries (`--image` / `--audio` / `--video` with no text):**
  - Set $\text{cov} = 0$, $w_{\text{words}} = 0$; qualify on $z \ge 2.0$ (or return top-$k$ when `--min-z 0` is requested) ranked purely by calibrated $z$.
- **Multimodal queries (text + media):**
  - Compute $\mathbf{q}$ from the interleaved query item for $z$, and run the text terms through `FTS5` for $\text{cov}^{1.5}$.

### 1.3 Prose & Numeric-Density Gates (Before Embedding)
Skip vectorizing text chunks that carry no semantic prose or collapse toward EmbeddingGemma 2's generic center (still indexed in `FTS5` for exact lookup):
- **`has_words(text)`:** $\ge 20\%$ of non-whitespace characters are Unicode letters (`letters * 4 >= others`). Numeric tables/exports fail this gate and stay `FTS5`-only.
- **`has_prose(text)`:** Passes `has_words` **and** contains $\ge 4$ whitespace-delimited words with a letter (prevents tiny stubs like `DEBUG=true` from winning generic semantic queries).

---

## 2. Two-Tier Chunking, Deduplication & Media Extractors

### 2.1 Structure-First → FastCDC Second (With Breadcrumb Keys)
Pure byte-level rolling hashes cut across JSONL records, stack traces, and function signatures, while fixed-grid chunking invalidates every downstream chunk when one line is inserted at the top of a file. Combining structural splitting with FastCDC gives both semantic boundaries and edit locality:

1. **Tier 1 — Format-Aware Structural Split:**
   - **Markdown / Docs:** Split on `#`–`####` headings; merge small adjacent paragraphs under the same heading up to `target_chars = 1800`.
   - **Code:** Split on top-level `def` / `class` / `function` / `export` / `impl` / `struct` boundaries (merging small adjacent helpers up to `1800` chars).
   - **JSON / JSONL:** Split on whole top-level records / lines (grouping small records up to `1800` chars; never slice mid-key).
   - **Logs (`.log`):** Collapse consecutive identical/timestamp-only-differing lines (`[×N]`) and keep multi-line stack traces attached to their header line before grouping up to `1800` chars.
2. **Tier 2 — Deterministic FastCDC Subdivision (Oversized Blocks `> 4000` chars):**
   - Any single structural block exceeding `max_chars = 4000` is subdivided using Omni's deterministic SplitMix64 **FastCDC Gear Hash** (`min_chars = 900`, `target_chars = 1800`, `max_chars = 4000`, `normalization = 2`, `line_snap_window = 300`). Editing top paragraphs leaves downstream cut points unchanged.
3. **Breadcrumb Context Prefix (Compensates for Zero Body Overlap):**
   - Format every text/code chunk with its structural path before embedding:
     `title: {rel_path} > {heading_or_symbol} | text: {chunk_body}`
   - Compute `chunk_key = sha256("v2|cdc900-1800-4000|" + model_id + f"|d{dim}|" + formatted_text.encode("utf-8"))[:32]`.
   - Any chunk whose `chunk_key` already exists in the `vectors` table reuses the stored vector with **zero GPU work** (across both file edits and copied/backed-up files).

### 2.2 Role-Aware Filtering for HTML, Logs & JSON
Filter by **artifact role/path**, never by a blanket file-size cutoff:
- **Skip list:** `tokenizer.json`, `tokenizer_config.json`, lockfiles (`package-lock.json`, `bun.lock`, `yarn.lock`, `pnpm-lock.yaml`, `uv.lock`, `Cargo.lock`), generated schemas (`*/gen/schemas/*`), minified bundles (`*.min.js`, `*.min.mjs`, `*.min.css`), secrets/keys (`.pem`, `.key`, `.p12`, `.pfx`, `.kdbx`, `.env*`, `id_rsa`, `id_ed25519`, `.npmrc`, `.netrc`), FairPlay `.m4p`, and `LICENSE`/`NOTICE` boilerplate in `code` scope.
- **Authored HTML (`< 100 KB` inside code projects):** Keep raw markup in `code` scope so DOM tags, CSS classes, and scripts remain searchable.
- **Saved Webpages / HTML Exports / Reports:** Strip `<script>`, `<style>`, `<svg>`, and `data:` URIs while translating semantic tags into lightweight structure (`# Heading`, `[text](href)`, `![alt]`, table rows).

### 2.3 Audio, Video & Layer-2 Text Probes
- **Audio (30 s overlapping windows, silence-gated + Conformer LID probe):** Stream-decode 16 kHz mono PCM in 30 s windows (`hop = 25 s`, tail minimum `2 s`). Skip silent windows where RMS $\le 0.003$ ($\approx -50\text{ dBFS}$). On active windows, tap `audio_tower`'s `25 Hz` output (`concat(mean, std)` = `3,072` floats) over `5.0 s` (`125`-frame, `2.5 s` hop) windows through the shipped `audio_lid_probe_v3.npz` (`20` classes: `17` named languages + `other_speech` + `music` + `non_speech`, published at `Zenbu/embeddinggemma-2-audio-lid-probe`) during the exact same forward pass—recording `audio_probe` metadata (`primary_language`, `detected_languages`, `is_pure_english_speech`, `has_music`, `language_confident`) in `metadata_json` so downstream English-only audio rerankers (e.g., `d1-omni-600M-MLX-8bit`) can gate non-English speech, music, and sound effects safely.
- **Text (`layers[2]` early-exit & mid-pass LID + optional role probe):** Tap `language_model.layers[2]` (`512`-d `body_mean_l2` over `64`-token windows with `hop = 32`, single window up to `80` tokens) through `text_lid_probe_v1.npz` (`20` classes: `17` written languages + `other_lang` + `code` + `noise`, published at `Zenbu/embeddinggemma-2-text-lid-probe`) and optional `text_role_probe_v1.npz` (`7` coarse structural roles), using Unicode `NFC` normalization and short-text confidence scaling ($T_{\text{len}}(n) = \sqrt{1 + 6/n}$, `MIN_PROSE_TOKENS = 5`). Runs either standalone in `text_probe_only` mode (`~158 MB` RAM, skipping layers 3–23) or mid-pass during `embed_texts` / `embed_items` / `index` for downstream text-reranker gating (`has_english_prose`, `is_pure_english_prose`, `detected_languages`, `language_confident`, and `--lang` / `--role` / `--exclude-noise` / `--confident-only` filters). Default pooling keeps all input tokens intact (`mask_social_wrappers=False`); `RT`/@mention/URL/#hashtag masking (`--mask-social`) is strictly opt-in.
  - *Interleaved `composite_vision` note:* Layers 0–4 use bidirectional `sliding_window = 512` attention, so text tokens near `<|image|>` or `<|audio|>` attend across modalities before Layer 2. Live checks on `embeddinggemma-2-8bit` confirmed that once media tokens **and** standalone media-adjacent separator whitespace tokens (`id=236743`) are excluded in `build_body_token_mask`, mid-pass Layer-2 text probabilities shift by `< 0.01` on `20–82` token prose/code (`0` label or confidence flips)—so `composite_vision` PDF pages and captioned media need **no separate text-only forward pass**.
- **Video (Shot-boundary keyframes + soundtrack):** Sample candidate frames every `interval` seconds (capped at `max_frames`), compute an **8×8 grayscale average hash (`uint64`)**, and skip frames within Hamming distance $\le 4$ bits of the previous kept frame—extending the prior frame's `loc_end`. Process the video's soundtrack through the 30 s audio window pipeline (`audio` pass) and align sidecar `.srt`/`.vtt` cues in `text`/`FTS5` by `[loc_start, loc_end]`.

### 2.4 Air-Gapped WebKit HTML & PDF Screenshots + Vision OCR (Zero Chrome)
Never spawn headless Chrome/Playwright (400–900 MB RAM + network leak risk). Use our lightweight native Swift helper (`Egemma2Helper.app`, built with `/usr/bin/swiftc`):
- **Air-gapped off-screen `WKWebView`:** Windowless `WKWebView(frame: 1280×900)` using `WKWebsiteDataStore.nonPersistent()` and a compiled `WKContentRuleList` blocking all `http://.*`, `https://.*`, `ws://.*`, and `wss://.*` loads inside WebKit's network process. Local assets are scoped strictly via `loadFileURL(_:allowingReadAccessTo:)` with a hard `3 s` render timeout and **at most 2 viewport captures**—triggered *only* on visual HTML pages/dashboards (skipping multi-MB chat exports).
- **PDFs (not natively parsed by EmbeddingGemma 2):** Extract text page-by-page (`pymupdf` / `PDFKit`), routing each page to text chunks (`embed_texts`, free Layer-2 `text_probe`), `composite_vision` (`"{page_text} <|image|>"` for chart-/layout-heavy pages, using the boundary-masked Layer-2 tag directly), or pure rendered `<|image|>` + Apple Vision OCR into `FTS5` when extracted text is `< 80` chars (scanned pages/diagrams have `text_probe = None` on the `<|image|>` pass; run `classify_text` or text-pass embedding on the OCR output if language metadata is needed).
- **Screenshots:** Detected via macOS `com.apple.metadata:kMDItemIsScreenCapture` xattr (with `Screenshot`/`CleanShot`/`SCR-` prefix and `Screenshots/` folder fallbacks); Apple Vision OCR (`VNRecognizeTextRequest`) populates `FTS5` `ocr_text` for exact error codes, invoice numbers, and UI text.

---

## 3. Disciplined Interleaved Multimodal Composites

Live probes on EmbeddingGemma 2 showed that wrapping standalone photos in `"Folder: ... | File: ... <|image|>"` slightly *reduces* pure visual margin (`+0.149 → +0.137`) while doubling `vision` GPU time—whereas indexing `rel_path`/date/OCR in `FTS5` (for literal matches) **plus** one text-pass `dir_vec` per unique directory (for paraphrased/multilingual folder meaning, §1.2) captures full filepath signal at **near-zero GPU cost** (~2 s for the whole disk).

Therefore, **standalone photos and screenshots are embedded once as pure `<|image|>` vectors**, and **interleaved composites** are reserved for true co-authored multimodal units (all executable inside the **595 MB `vision` pass**, eliminating any need for the 1,177 MB `all` mode during background sweeps):

| Composite Kind (`centering_bucket`) | When Created | Input Template |
| :--- | :--- | :--- |
| **`composite_vision`** | Markdown/docs with inline local `![alt](img)` diagrams | `"{surrounding_section_text} <\|image\|>"` |
| **`composite_vision`** | Visual HTML dashboards/reports & chart-heavy PDF slides | `"{extracted_page_or_dom_text} <\|image\|>"` (rendered viewport/page) |
| **`composite_vision`** | Media with semantic sidecar captions (e.g., social intake posts) | `"{caption_text} <\|image\|>"` (or keyframe) |
| **`folder_gist`** | Media/design folders (`README` or $\ge 4$ visual assets) | `"{folder_context} {readme_head} <\|image\|> ..."` (up to 12 thumbnails at `70` soft tokens) |

*(Video + audio + `.srt` subtitles are stored as timestamp-aligned unimodal segments across the `vision`, `audio`, and `text` passes and fused by file/timestamp at query time—keeping peak background model RAM $\le 857\text{ MB}$. Direct `mode="all"` `<|video|> <|audio|>` interleaving remains available on demand in the CLI, Python SDK, and HTTP API.)*

---

## 4. Whole-Disk Scheduled Background Indexer & macOS TCC Architecture

### 4.1 Solving macOS TCC + Native APIs (`Egemma2Helper.app` + Self-Signed Cert)
On macOS, `launchd` spawning a bare `uv` `python3` binary lacks terminal TCC inheritance (triggering mid-session permission prompts or `EPERM` on `~/Documents`, `~/Desktop`, and `~/Downloads`), while ad-hoc `codesign -s -` changes `cdhash` on rebuilds and orphans Full Disk Access grants.

`egemma2 watch --setup` solves TCC and native macOS APIs together with zero `pyobjc` bloat:
1. Generates a one-time local code-signing certificate (`Egemma2 Local Signer`) in the login Keychain so the Designated Requirement stays permanent across updates.
2. Compiles a ~150-line Swift 6.4 bundle (`~/Applications/Egemma2Helper.app`, `LSUIElement = true`) using `/usr/bin/swiftc` and signs it with `Egemma2 Local Signer`.
3. Guides a one-time Full Disk Access toggle for `Egemma2Helper.app` (verified via preflight `opendir()` checks; never prompts mid-session).
4. Serves dual duty:
   - **`launchd` entry point** (`~/Library/LaunchAgents/local.egemma2.watch.plist` with `ProcessType = Background`, `LowPriorityBackgroundIO = true`, `Nice = 19`, scheduled calendar windows, `--max-minutes 10` work slice, immediate unload & exit).
   - **Native macOS stdio helper** invoked by Python for Vision OCR, air-gapped `WKWebView` snapshots, `ProcessInfo.thermalState`, `isLowPowerModeEnabled`, `IOPSCopyPowerSourcesInfo` (AC power), and `CGEventSourceSecondsSinceLastEventType` (HID idle seconds).

### 4.2 Self-Throttling & Unified Memory Ceilings (Fanless 8 GB M1)
1. **Power & Thermal Hold:** Pause backfill on Low Power Mode, `thermalState in (.serious, .critical)` (never `.fair`, which is normal working state), or battery power (unless `--on-battery` is passed).
2. **CPU & HID Quiet Pacing:** Wait for non-self CPU load $< 0.5 + 0.05 \times N_{\text{cores}}$ over 3 s before starting heavy passes; insert micro-sleeps between items when HID idle time $< 5\text{ s}$ so active typing/scrolling stays silky.
3. **Interactive GPU Priority Gate:** In `egemma2 serve` mode, track in-flight query embeds/scans with a bounded condition wait (`timeout = 0.25 s`) so background indexing yields between micro-batches.
4. **Headroom-Based MLX Memory & Cache Caps:** Set `mx.set_memory_limit(resident_weights + working_floor + headroom)` (never below resident weights) and `mx.set_cache_limit(max(headroom // 2, 256 MiB))` so variable-shape embeddings never let Metal's buffer cache creep into swap.
5. **Three-Phase Execution + Two-Pass "First Share":**
   - Pass 1 indexes the opening share (first ~25 pages / first chunk) of every pending file across `text` (**275 MB**) → `vision` (**595 MB**, incl. `composite_vision` & `folder_gist`) → `audio` (**857 MB**).
   - Pass 2 backfills remaining tail chunks of long files (`sets_scale = 0`).

### 4.3 macOS Filesystem Guardrails & Poison-File Quarantine
- **Cloud Placeholders (`SF_DATALESS`):** `os.lstat(path).st_flags & 0x40000000 != 0` (~0.02 ms kernel stat vs. ~1.2 ms File Provider IPC). Never triggers cloud downloads.
- **`.ts` / `.mts` Magic-Byte Check:** Sync byte `0x47` at `(0, 188, 376)` or `(4, 196, 388)` (after `SF_DATALESS` check) separates MPEG-TS video from TypeScript.
- **Inode Move Tracking:** Reconcile `(st_dev, st_ino)` on sync to update `files.path` on moves/renames with zero re-embedding.
- **Dataset & Cache Auto-Skip:** Skip `CACHEDIR.TAG` (43-byte spec header), `.noindex`, macOS packages/bundles (`isPackage`), `~/Library`, and non-root folders with $\ge 300$ same-modality media files where $\ge 70\%$ have machine-generated stems.
- **Extraction Quarantine Journal:** Any file extraction running $> 10\text{ s}$ is recorded in `extracting.json` with `(path, mtime, size, session_id)`. Crash/OOM leftovers or per-file timeout stalls (`> 45 s`) move to `quarantine.json` and are skipped until `mtime` or `size` changes.

---

## 5. Normalized SQLite Schema, Scan Scaling & MCP Layer

### 5.1 True Deduplicating Schema (`vectors` Separated from `chunks`)
Separating vector blobs from chunk occurrences deduplicates both **GPU compute** and **disk/RAM storage** across edited files, copies, and backups:

```sql
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE contexts (path_prefix TEXT PRIMARY KEY, description TEXT NOT NULL);

CREATE TABLE vectors (
    chunk_key TEXT PRIMARY KEY,
    dim INTEGER NOT NULL,
    dtype TEXT NOT NULL DEFAULT 'float16',
    embedding BLOB NOT NULL                 -- L2-normalized row (512 B at 256d float16)
);

CREATE TABLE directories (
    id INTEGER PRIMARY KEY,
    scope TEXT NOT NULL DEFAULT 'personal',
    path TEXT NOT NULL UNIQUE,
    rel_label TEXT NOT NULL,                -- path segments + inherited `contexts` note
    chunk_key TEXT REFERENCES vectors(chunk_key) -- NULL for generic root folders
);

CREATE TABLE files (
    id INTEGER PRIMARY KEY,
    dir_id INTEGER NOT NULL REFERENCES directories(id),
    scope TEXT NOT NULL DEFAULT 'personal', -- 'personal' | 'code'
    path TEXT NOT NULL UNIQUE,
    dev INTEGER NOT NULL,
    ino INTEGER NOT NULL,
    mtime REAL NOT NULL,
    size INTEGER NOT NULL,
    sha256 TEXT,
    kind TEXT NOT NULL,                     -- doc | code | pdf | image | screenshot | audio | video | html | folder
    backfill_complete INTEGER NOT NULL DEFAULT 1,
    info_json TEXT NOT NULL DEFAULT '{}',
    updated_at REAL NOT NULL
);

CREATE TABLE chunks (
    id INTEGER PRIMARY KEY,
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    chunk_key TEXT REFERENCES vectors(chunk_key), -- NULL for FTS5-only numeric/stub rows
    centering_bucket TEXT NOT NULL,         -- text | image | audio | video | composite_vision | folder_gist
    loc_start REAL,                         -- line, page, or start_sec
    loc_end REAL,
    sets_scale INTEGER NOT NULL DEFAULT 1,
    preview TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE VIRTUAL TABLE fts USING fts5(
    title, rel_path, ocr_text, body, original UNINDEXED,
    tokenize='porter unicode61'
);
```

- **Orphan vector GC:** After deleting/updating files or directories, prune unreferenced blobs via:
  `DELETE FROM vectors WHERE chunk_key NOT IN (SELECT chunk_key FROM chunks WHERE chunk_key IS NOT NULL UNION SELECT chunk_key FROM directories WHERE chunk_key IS NOT NULL)`.

### 5.2 Exact `float16` Scan by Default; Calibrated Reservoir Above 500K Chunks
- Keep resident `vectors` in contiguous `float16` (`256d float16` = **48.8 MiB per 100K unique vectors**, **6.93 ms** full scan on Apple M1). Do **not** enable 1-bit prefiltering below `500,000` unique vectors.
- Above `500,000` vectors, if an optional packed 1-bit prefilter (`32 B/vec`) is used to shortlist top-500 candidates, always compute $\mu_b$ and $\sigma_{\text{global}}$ on a fixed deterministic reservoir of `2,048` `sets_scale = 1` vectors—never on the shortlist itself—so `z_gate = 2.0` stays calibrated.

### 5.3 First-Class MCP Server & Golden-Vector Parity
- Expose `egemma2 mcp` (stdio) alongside `egemma2 serve` (HTTP) with read-only tools:
  - `search(query, modalities=None, scope="personal", top_k=10, group_by_file=True)` (attaches matching `contexts` descriptions + `loc_start`/`loc_end`)
  - `get_context(path, chunk_index, window=2)` (returns neighboring chunks from SQLite without re-reading large files)
- Store a golden-vector parity checksum in `meta` (`model_id`, `mlx_vlm` version, reference cosine check $\ge 0.9995$) so runtime upgrades never silently invalidate an existing index.
