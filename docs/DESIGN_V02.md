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
   - **JSON / JSONL:** Prefer whole top-level records or lines, grouping small records up to `1800` chars. A record whose body (including any array wrappers) exceeds `4000` chars becomes contiguous FastCDC text fragments without synthetic brackets.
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
- **Skip list:** `tokenizer.json`, `tokenizer_config.json`, lockfiles (`package-lock.json`, `bun.lock`, `yarn.lock`, `pnpm-lock.yaml`, `uv.lock`, `Cargo.lock`), generated schemas (`*/gen/schemas/*`), minified bundles (`*.min.js`, `*.min.mjs`, `*.min.css`), secrets/keys (`.pem`, `.key`, `.p12`, `.pfx`, `.kdbx`, `.env*`, `id_rsa`, `id_ed25519`, `.npmrc`, `.netrc`), FairPlay `.m4p`, and `LICENSE`/`NOTICE` boilerplate in `code` scope. Watch makes a narrow exception for a `.key` file only after the filesystem guards and a positive Keynote archive check. The other path and marker exclusions still apply.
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
- **PDFs (not natively parsed by EmbeddingGemma 2):** Extract text page-by-page (`pymupdf` / `PDFKit`), routing each page to text chunks (`embed_texts`, free Layer-2 `text_probe`), `composite_vision` (`"{page_text} <|image|>"` for chart-/layout-heavy pages, using the boundary-masked Layer-2 tag directly), or pure rendered `<|image|>` + Apple Vision OCR into `FTS5` when extracted text is `< 80` chars (scanned pages/diagrams have `text_probe = None` on the `<|image|>` pass; run `classify_text` or text-pass embedding on the OCR output if language metadata is needed). PDF text bodies over `4000` chars are split without discarding text. For layout-heavy pages only the first fragment is paired with the page image; the rest are text chunks with the same page locator. Watch checkpoints the text fragment within the page and refreshes oversized legacy JSON/JSONL and PDF chunks as their files are rediscovered, reusing unchanged vector keys and their probe metadata across slices.
- **iWork:** Verify single-file Pages, Numbers, and Keynote archive structure before copying the bounded input to private scratch space. Watch takes only the text attribute from the macOS `mdimport -t` result for that copy. It does not update Spotlight, run the iWork apps, render slides, or traverse directory packages. A matching iWork content type is required before text enters the normal text phase. Unknown `.key` files fail closed.
- **Screenshots:** Detected via macOS `com.apple.metadata:kMDItemIsScreenCapture` xattr (with `Screenshot`/`CleanShot`/`SCR-` prefix and `Screenshots/` folder fallbacks); Apple Vision OCR (`VNRecognizeTextRequest`) populates `FTS5` `ocr_text` for exact error codes, invoice numbers, and UI text.

---

## 3. Disciplined Interleaved Multimodal Composites

Live probes on EmbeddingGemma 2 showed that wrapping standalone photos in `"Folder: ... | File: ... <|image|>"` slightly *reduces* pure visual margin (`+0.149 → +0.137`) while doubling `vision` GPU time—whereas indexing `rel_path`/date/OCR in `FTS5` (for literal matches) **plus** one text-pass `dir_vec` per unique directory (for paraphrased/multilingual folder meaning, §1.2) captures full filepath signal at **near-zero GPU cost** (~2 s for the whole disk).

Therefore, **standalone photos and screenshots are embedded once as pure `<|image|>` vectors**, and **interleaved composites** are reserved for true co-authored multimodal units (all executable inside the **595 MB `vision` pass**, eliminating any need for the 1,177 MB `all` mode during background sweeps):

| Composite Kind (`centering_bucket`) | When Created | Input Template |
| :--- | :--- | :--- |
| **`composite_vision`** | Markdown/docs with inline local `![alt](img)` diagrams | `"{surrounding_section_text} <\|image\|>"` |
| **`composite_vision`** | Visual HTML dashboards/reports & chart-heavy PDF slides | `"{extracted_page_or_dom_text} <\|image\|>"` (rendered viewport/page) |
| **`composite_vision`** | Images and screenshots with an eligible semantic sidecar (`.caption`, `.txt`, `.description`, checked by stem first, then by full filename); the pure image vector is kept | `"{caption_text} <\|image\|>"` |
| **`folder_gist`** | Folders with at least four eligible visuals, or at least one eligible visual and usable text in an eligible `README` (optionally `.md`, `.markdown`, `.txt`, or `.rst`, case-insensitive) | `"{folder_context} {readme_head} <\|image\|> ..."` (up to 12 thumbnails at `70` soft tokens) |

*(Video + audio + `.srt` subtitles are stored as timestamp-aligned unimodal segments across the `vision`, `audio`, and `text` passes and fused by file/timestamp at query time—keeping resident background model weights $\le 857\text{ MB}$ (inference adds transient working memory: the serial M1 watch fixture peaks at about 961 MiB of MLX allocations; see §4.4). Direct `mode="all"` `<|video|> <|audio|>` interleaving remains available on demand in the CLI, Python SDK, and HTTP API.)*

---

## 4. Whole-Disk Scheduled Background Indexer & macOS TCC Architecture

### 4.1 Solving macOS TCC + Native APIs (`Egemma2Helper.app` + Self-Signed Cert)
On macOS, `launchd` spawning a bare `uv` `python3` binary lacks terminal TCC inheritance (triggering mid-session permission prompts or `EPERM` on `~/Documents`, `~/Desktop`, and `~/Downloads`), while ad-hoc `codesign -s -` changes `cdhash` on rebuilds and orphans Full Disk Access grants.

`egemma2 watch --setup` solves TCC and native macOS APIs together with zero `pyobjc` bloat:
1. Prints instructions for creating a one-time local code-signing identity (`Egemma2 Local Signer`) in the login Keychain so the Designated Requirement stays permanent across updates. Creating the identity is a manual step; setup never edits the Keychain.
2. Compiles a single-file Swift 6.4 bundle (`~/Applications/Egemma2Helper.app`, `LSUIElement = true`, ~500 lines) using `/usr/bin/swiftc`; signing it with `Egemma2 Local Signer` is a printed manual step.
3. Guides a one-time Full Disk Access toggle for `Egemma2Helper.app` (verified via preflight `opendir()` checks; never prompts mid-session).
4. Serves dual duty:
   - **`launchd` entry point** (`~/Library/LaunchAgents/local.egemma2.watch.plist` with `ProcessType = Background`, `LowPriorityBackgroundIO = true`, `Nice = 19`, scheduled calendar windows, `--max-minutes 10` work slice, immediate unload & exit).
   - **Native macOS stdio helper** invoked by Python for Vision OCR, air-gapped `WKWebView` snapshots, `ProcessInfo.thermalState`, `isLowPowerModeEnabled`, `IOPSCopyPowerSourcesInfo` (AC power), and `CGEventSourceSecondsSinceLastEventType` (HID idle seconds).

### 4.2 Self-Throttling & Unified Memory Ceilings (Fanless 8 GB M1)
1. **Power & Thermal Hold:** End the current slice on Low Power Mode, `thermalState in (.serious, .critical)` (not `.fair`), or battery power (unless `--on-battery` is passed). These safeguards also apply during CPU waits.
2. **CPU & HID Quiet Pacing:** At safe checkpoints, wait when other work is using at least $\min(0.90, 0.50 + 0.05 \times N_{\text{cores}})$ of CPU capacity. Independently, insert micro-sleeps between items when HID idle time $< 5\text{ s}$.
3. **Interactive GPU Priority Gate:** While requests are in flight, `egemma2 serve` holds a best-effort shared `flock` on a per-user temporary lock file (override with `EGEMMA2_INTERACTIVE_LOCK`). Between micro-batches, Watch probes the file with a nonblocking exclusive lock (released immediately), using the same `0.25 s` total wait budget as the in-process condition wait.
4. **Headroom-Based MLX Memory & Cache Caps:** Set `mx.set_memory_limit(resident_weights + working_floor + headroom)` (never below resident weights) and `mx.set_cache_limit(max(headroom // 2, 256 MiB))` to bound Metal's buffer cache. Watch enables incremental evaluation of long-sequence (`>= 512`-token) text encoder blocks (`checkpoint_text_layers=True`), while all callers get incremental vision and audio (`SSCP` + `ConformerBlock`) evaluation, tower-to-backbone Metal cache clearing, one-by-one image pre-resizing, direct `TokenizersBackend` loading without rebuilding Python BPE tables, and cached tokenizer/processor persistence across phase switches and CPU waits until slice exit. Watch retains the active tower across consecutive same-phase batches, unloading on phase transitions, CPU waits, slow discovery steps (`> 1 s`), review/GC, and exit. Work is grouped by tower over a window of up to 48 files per root (discovery fills the window for up to 5 s first), so each tower loads once per window rather than once per few files; in a timed slice with several roots, each window gets a share of the time left so other roots still get a turn. Per-file cursors are saved as each file's phase finishes, so an interrupted window resumes without repeating finished embeddings. None of these shorten inputs or change attention, vectors, or probe outputs.
5. **Three-Phase Execution + Two-Pass "First Share":**
   - Pass 1 indexes the opening share (first ~25 pages / first chunk) of every pending file across `text` (**275 MB**) → `vision` (**595 MB**, incl. `composite_vision` & `folder_gist`) → `audio` (**857 MB**).
   - Pass 2 backfills remaining tail chunks of long files (`sets_scale = 0`).

#### CPU contention: bounded wait

- Check before opening the index and at the existing phase and chunk checkpoints. For a CPU-only block, persist any completed chunks and the current cursor, close the active decoder or extractor, and unload the model before sleeping. When the load clears, continue from the saved cursor in the same slice. A stream may need to be re-read to reach its cursor, but completed chunks are not re-embedded.
- Recheck every 3 s or at the remaining slice deadline, whichever comes first. Waiting spends the same wall-clock budget as indexing (`--max-minutes`, default 10). If there is no time left, report that CPU stayed busy (`timed_out_slice` and `cpu_wait_timed_out` in JSON). `cpu_wait_seconds` records the time spent in CPU pauses. A new run can pick up saved progress. Uncapped runs (`max_minutes=0`, including `index --deep`) mean "run until done": they wait out a busy CPU however long it lasts, rechecking every 3 s. Power, battery and heat holds still end any run at once.
- On macOS, Watch measures busy vs. idle host CPU tick deltas and subtracts the indexer's own process CPU time. It primes a half-second sample at startup or after a stale reading, reuses it at rapid checkpoints, and measures over the elapsed interval on a 3 s retry. The last usable reading is `cpu_busy_fraction` in JSON. Power/heat safety stops take precedence and do not wait for a CPU sample.
- The helper's historical `non_self_cpu_load` field is a one-minute load average, not a fraction of CPU capacity. Watch ignores it, so installing a new helper is not required and CPU sampling also works when the helper is absent. If macOS counters are unavailable, Watch does not substitute a load average.

### 4.3 macOS Filesystem Guardrails & Poison-File Quarantine
- **Cloud Placeholders (`SF_DATALESS`):** `os.lstat(path).st_flags & 0x40000000 != 0` (~0.02 ms kernel stat vs. ~1.2 ms File Provider IPC). Never triggers cloud downloads.
- **`.ts` / `.mts` Magic-Byte Check:** Sync byte `0x47` at `(0, 188, 376)` or `(4, 196, 388)` (after `SF_DATALESS` check) separates MPEG-TS video from TypeScript.
- **Inode Move Tracking:** Reconcile `(st_dev, st_ino)` on sync to update `files.path` on moves/renames with zero re-embedding.
- **Dataset & Cache Auto-Skip:** Skip `CACHEDIR.TAG` (43-byte spec header), `.noindex`, macOS packages/bundles (`isPackage`), `~/Library`, and non-root folders with $\ge 300$ same-modality media files where $\ge 70\%$ have machine-generated stems.
- **Extraction Quarantine Journal:** Any file extraction running $> 10\text{ s}$ is recorded in `extracting.json` with `(path, mtime, size, session_id)`. Crash/OOM leftovers or per-file timeout stalls (`> 45 s`) move to `quarantine.json` and are skipped until `mtime` or `size` changes.

### 4.4 Delivery plan: resumable whole-disk discovery

The goal is to find a user's files wherever they keep them, without making OS files compete with their documents in search. **Implemented for the current roots:** timed Watch no longer waits for a full walk. It saves a bounded directory page and queue checkpoint in SQLite, rotates per-root batches, and keeps the existing embedding cursor separate. Weight-free tests cover early CLI/MCP search, restart, policy, and safe reconciliation. The on-AC M1 checkpoint passed on temporary roots. Wider roots remain outside the verified scope and are not enabled. No new root-selection flags were added.

1. **Define what may enter the index (§§2.2, 4.3).** Keep explicit roots and the `~/Documents` default. For an opt-in broad scan, start with the current user's local files; don't cross into other homes, mounted volumes, backup snapshots, or duplicate APFS system/data views by accident. Apply the existing role-based rules, not a file-size cutoff: exclude known keys/secrets, cache markers, `.noindex`, `~/Library`, and packages. Check `SF_DATALESS` before any content or magic-byte read; keep the generated-media heuristic for non-root directories. Apply the same policy to sidecars, folder gists and directory labels, and exclude the index and Watch's own state. **Gate:** a temporary mixed tree produces the same eligibility decisions in preview and indexing; forbidden content is never opened or stored, even as a preview or FTS row.
2. **Checkpoint discovery before widening roots (§§4.2–4.3, 5.1).** Persist directories still to visit, discovered work, and a scan generation per root in SQLite. Commit the queue and its checkpoint together. Bound work *within* a large directory (including dataset checks), not just between roots; don't sort or retain an entire tree in RAM. A changed directory can be revisited idempotently. Reconcile moves by `(st_dev, st_ino)` before confirming deletes. An interrupted walk, `EPERM`, or a missing volume is not proof of deletion or exclusion: prune only after authoritative coverage, then collect only unreferenced vectors. **Gate:** interrupt and reopen the index halfway through a wide directory; unchanged files survive, a rename reuses its chunks, a confirmed delete is removed, and shared vectors survive.
3. **Feed the existing scheduler in batches (§§1.1, 3, 4.2).** Rotate discovery batches across roots and let eligible files reach search before the walk finishes. Give new or changed user files their opening share before long-file tails; cap directory-label work so it cannot consume every slice. Keep `text` → `vision` → `audio`, unload between phases, and keep tail chunks at `sets_scale = 0`. Charge discovery and CPU waits to the same slice deadline. Preserve the power/thermal stops, HID pacing, interactive GPU yield and memory caps. Discovery alone should not load MLX; retain §5.3 golden-vector parity before embedding into an existing index. **Gate:** with a fake clock and two roots, a short document is searchable while discovery is incomplete. A text backlog cannot starve image/audio opening shares in the other root; later slices finish the tails without repeating completed embeddings.
4. **Keep OS files out of the index; treat manuals like any other document (§§2.2, 4.3).** Operating-system trees (`/System`, `/Library`, `/Applications`, `/usr`, `/bin`, `/sbin`, `/etc`, and private system paths), the user's `~/Library`, and bundles/packages are excluded by eligibility policy (`system_tree`, `system_package`, `home_library`, `package`), not stored with a hidden-visibility mark. User-owned documentation such as product manuals is indexed and ranked normally. **Implemented:** `watch --include {system,apps}` (`WatchConfig.include`) lifts `system_tree` (system) or `app_tree` and `system_package` (apps: `/Applications`, `.app`, `.framework`, `.bundle`, `.kext`, `.pkg`); `--include-system` (`WatchConfig.include_system`) is shorthand for `system` alone and `--include-apps` for `apps` alone; the two are independent. `--allow PATH` / `--deny PATH` (`WatchConfig.allow`, `WatchConfig.deny`) override every built-in rule: the most specific entry wins, a tie goes to deny, and rules that match inside an allowed folder still apply. Only a hard floor of correctness hazards is never lifted: Watch's own DB and state (`excluded`), `device` paths (`/dev`, `/proc`, `/sys`, `/.vol`), links, special files, dataless placeholders and other mounts. Without the flags, human-readable output prints a per-category notice naming `--include system` or `--include apps`; JSON reports skips in `discovery_skips`, and `--dry-run` JSON echoes `include_system`, `include`, `allow`, `deny` and `allow_notes`. Turning a flag off stops new work there and, like any newly excluded path, removes files already indexed there: once discovery has complete coverage of the folders above a file, review re-checks it against the current rules (flags, `--allow`/`--deny`, path rules, `.noindex`/`CACHEDIR.TAG` markers, the media-dataset check) and deletes it if a rule now refuses it, then collects only the vectors nothing else references. Errors, `EPERM`, other volumes, dataless placeholders and an unfinished walk are never treated as exclusions (`fs_guards.EXCLUSION_REASONS` vs `UNAVAILABLE_REASONS`), and a configured root nested inside another applies its own rules to its files. Full rule and examples: `docs/WINDOWS_PORT.md`, "Choosing what Watch indexes".
5. **Verify before enabling wider coverage (§4.1).** Report discovery progress separately from embedded chunks: roots complete/partial, skips by reason, queue depth and elapsed time. Keep dry runs isolated from the real DB and state. On the 8 GB M1, run serial slices read-only over a few chosen real folders, left unedited during the trial, with a temporary index and state directory; exercise moves and renames on a small scratch folder rather than on the real files. Record time to first searchable file, restart progress, peak RSS, index growth and search results, and confirm that no file under the chosen roots changed. Only then preview broader roots and preflight permissions with the native helper. Signing, Full Disk Access and LaunchAgent installation remain manual. Update the README as each gate passes; do not change the no-argument default as part of the trial.

**Implementation limits.** Stale folder gists are checked only after authoritative directory coverage; if the bounded cleanup check cannot finish, Watch retains the existing gist rather than inferring deletion. The timed macOS walker uses verified local APFS pages. It validates an anchor on reopen and abandons stale positions; an unavailable backend or subtree cannot authorize a deletion. Explicitly uncapped scans can fall back to streaming directory enumeration. The dataset prepass uses known media suffixes without reading file data; ambiguous transport streams are classified by a guarded signature read only when dequeued. Document image dependencies stay in the document’s own directory, and native HTML rendering cannot read sibling files. Streaming audio checkpoints the next window across silence and seeks there with short decoder preroll on reopen; container seek precision varies, other media extraction may still replay input, and deadlines are checked at safe boundaries rather than inside every syscall or decode.

**Verification order.** Start with `tests/test_watch_dir.py`, `tests/test_watch_state.py`, `tests/test_watch_reconcile.py`, `tests/test_watch_v2.py`, and the weight-free group. Then connect AC, verify the installed helper and local cache, and run the hardware checks serially from `egemma2-engine/`, in separate processes. The opt-in checkpoint injects a deadline after the first document forwards and checks that their opening shares were saved. It uses real telemetry, MLX, and temporary roots, database, and state. Record the printed timings, memory and DB growth before any wider trial.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --no-sync pytest -q tests/test_v02_mlx_e2e.py tests/test_engine.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 EGEMMA2_VERIFY_WATCH_CHECKPOINT=1 \
  uv run --no-sync pytest -q -s tests/test_v02_mlx_e2e.py::test_watch_discovery_checkpoint_on_ac
```

**Checkpoint evidence (historical, before the Watch memory fixes).** On the 8 GB M1, 332 weight-free tests and the 9-test hardware group passed. The separate native checkpoint indexed the two opening shares in 4.02 s and returned the first CLI hit in 5.15 s with a wide root still partial. It reopened generation 1, finished without repeating a document embedding, and verified the move and confirmed deletion via read-only SQLite and MCP. End-to-end time was 22.78 s; the SQLite file stayed at 151,552 B. The checkpoint peaked at 336.14 MiB MLX and 907.78 MiB process RSS; the standard three-phase fixture peaked at 1,071.29 MiB MLX and 1,051.69 MiB RSS. This validates the fixture and checkpoint, not broader-disk throughput or a rollout decision.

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
