# AGENTS.md — `egemma2-engine`

Project manifest for AI coding agents working in `egemma2-engine` (v0.2.0).

---

## 1. Package & Directory Map

| Path | Responsibility & Key Symbols |
|---|---|
| `src/egemma2/__init__.py` | Public SDK: embedding/probe APIs, legacy `VectorStore`, v0.2 `StoreV2`, `chunk_text`, `search_v2`, `WatchConfig` / `run_watch_slice`, and `Egemma2MCPServer`. |
| `src/egemma2/engine.py` | Facade: picks the backend (`EGEMMA2_BACKEND`, else MLX on Apple Silicon, else PyTorch) and replaces itself with that module, so `egemma2.engine` imports are unchanged. |
| `src/egemma2/engine_common.py`, `engine_base.py` | Backend-free constants, prompts, MRL, media loading, `MultimodalItem`; `EngineBase` with the shared embed/probe orchestration. |
| `src/egemma2/engine_mlx.py` | Apple Silicon MLX engine: `EmbeddingEngine`, `ModalityMode`, `_patch_embedding_gemma2_processor`, `_TappedEncoderLayer`, `resolve_local_model_path`. |
| `src/egemma2/engine_torch.py` | Windows/Linux PyTorch engine on transformers `EmbeddingGemma2Model` (`google/embeddinggemma-2`), with forward-hook probe taps; `EGEMMA2_DEVICE`, `EGEMMA2_DTYPE` (bf16/fp32, never fp16). |
| `src/egemma2/engine_llama.py` | Windows/Linux default engine on llama.cpp `llama-server` with GGUF files; text as HF token ids, media as base64. No probes, no video. |
| `src/egemma2/llama_runtime.py` | Downloads the pinned llama.cpp build (sha256-checked) and GGUF files, lists Vulkan devices, runs `llama-server`. |
| `src/egemma2/runtime_pick.py` | `egemma2 tune`: accuracy check against `assets/runtime_check_ref.npz` (PyTorch fp32), timings, saved choice in `runtime.json`, PyTorch offer. Regenerate the reference only together with the test set. |
| `src/egemma2/_fsio.py`, `windows_platform.py`, `windows_helper.py` | Portable directory handles and locks; Windows power/idle telemetry, Documents known folder and Task Scheduler XML; Windows helper (Windows OCR, then RapidOCR, then tesseract; headless Edge) and `default_helper_client()`. See `docs/WINDOWS_PORT.md`. |
| `src/egemma2/portable_helper.py`, `linux_helper.py`, `linux_platform.py` | In-process helper shared by Windows and Linux (pypdfium2, OCR chain, headless Chromium-family browser); Linux helper (RapidOCR, then tesseract); `/sys` power and thermal, GNOME/X11 idle, XDG Documents, systemd user service and timer. See `docs/LINUX.md`. |
| `src/egemma2/audio_probe.py` | Spoken-language linear probe on `audio_tower`: `AudioLinearProbe`, `AudioProbeResult`, `trim_silence_and_chunk`, `pool_audio_tower_stats`, v3/v2/v1 asset resolution. |
| `src/egemma2/text_probe.py` | Layer-2 written-language & role linear probes: `TextLinearProbe`, `TextProbeResult`, `build_body_token_mask`, `pool_text_windows`, `bayesian_shrink_probabilities`, `apply_social_wrapper_mask`. |
| `src/egemma2/store.py` | Legacy SQLite index and search: `VectorStore`, `SearchHit`, `classify_file`, `discover_files`, probe metadata filters. |
| `src/egemma2/store_v2.py` | Normalized SQLite index: `StoreV2`, deduplicated float16 vectors, chunk occurrences, FTS5, folder contexts, golden-vector parity. |
| `src/egemma2/ranking_v2.py` | `search_v2`, `HybridSearchHit`: bucket calibration, lexical coverage, and query-mode dispatch. |
| `src/egemma2/chunking_v2.py`, `media_v2.py` | Structural/FastCDC chunking, media and rich-document extraction, multimodal chunk builders. |
| `src/egemma2/watch_v2.py`, `fs_guards.py` | Resumable, throttled text → vision → audio watch slices; safe file discovery, inode moves, and extraction quarantine. |
| `src/egemma2/macos_helper.py`, `swift/Egemma2Helper.swift` | Optional native helper for OCR, PDF/WebKit rendering, telemetry, and LaunchAgent setup. Swift source ships in the wheel. |
| `src/egemma2/cli.py` | `egemma2` CLI (`pull`, `info`, `embed`, `similarity`, `index [--deep]`, `search`, `context`, `probe-audio`, `probe-text`, `serve`, `mcp`, `watch`). |
| `src/egemma2/server.py` | FastAPI on-demand server with idle auto-unload (`/v1/embeddings`, `/v1/embeddings/multimodal`, `/v1/audio/probe`, `/v1/text/probe`, `/v1/unload`). |
| `src/egemma2/server_library.py`, `server_watch.py`, `watch_settings.py` | Local-client routes for Raycast: search, find similar, chunk context, folder notes, thumbnails; saved Watch settings (`watch --config`), run reports next to the index, Watch status/summary, Run Now and Dry Run in a subprocess. See `docs/SERVER_API.md`. |
| `src/egemma2/mcp_server.py` | Read-only stdio retrieval over the v0.2 index: `search` and `get_context`; separate from HTTP. |
| `src/egemma2/assets/` | Frozen `.npz` probe weights (`audio_lid_probe.npz`, `audio_lid_probe_v2.npz`, `audio_lid_probe_v3.npz`, `text_lid_probe_v1.npz`, `text_role_probe_v1.npz`). |
| `scripts/` | Colab training scripts (`colab_train_*.py`), OOD/multilingual evals (`eval_*.py`), HF bundle builder (`build_hf_text_probe_bundle.py`), `mlx_parity_ref.npz`, `probe_audio_batch.py`. |
| `docs/` | `DESIGN_V02.md` (v0.2 spec), `TECHNICAL.md` (commands, probes, Watch, SDK), `SERVER_API.md` (HTTP routes for local clients), `AUDIO_PROBE_V2_PLAN.md`, JSON training reports, and `docs/evals/`. |
| `tests/` | Weight-free suite plus the Apple Silicon hardware group (`test_v02_mlx_e2e.py`, `test_engine.py`). |
| `archive/trust_pilot/` | Frozen historical experiment; excluded by `pyproject.toml` (`testpaths = ["tests"]`). Do not modify unless asked. |

---

## 2. Critical Engineering Invariants (DO NOT REGRESS)

1. **Zero PyTorch on Apple Silicon:** on `darwin`/`arm64` the dependency markers in `pyproject.toml` must resolve to pure MLX (`mlx`, `mlx-vlm`, `transformers`, `numpy`). PyTorch is only for other platforms (the Windows/Linux backend). Colab trainers in `scripts/` are offline from local runtime.
2. **Selective tower loading & memory bounds:** Preserve `ModalityMode` escalation and ensure `EmbeddingEngine.unload()` releases weights and clears the MLX cache. Background slices must use `text` → `vision` → `audio`, not `all`. The standard M1 watch fixture caps loaded active MLX memory and vision inference peak at 857 MiB; the full slice has separate ceilings of 1,150 MiB MLX peak and 1,350 MiB process RSS to account for working memory and runtime overhead.
3. **Processor compatibility shim:** Keep `_patch_embedding_gemma2_processor()` in `src/egemma2/engine_mlx.py` (`mlx-vlm 0.8.1` + `transformers >= 5.24`) unless verified against updated dependency pins.
4. **Offline-first model resolution:** `resolve_local_model_path()` must check the local Hugging Face hub cache before touching the network.
5. **Audio probe semantics (`src/egemma2/audio_probe.py`):**
   - RMS silence gate (`SILENCE_RMS_THRESHOLD = 0.003`) skips model load.
   - `25 Hz` frames, `concat(mean, std_unbiased_false_eps1e-6)` (`3,072`-d), single window up to `150` valid frames else `125`-frame (`5 s`) windows with `62`-frame (`2.5 s`) hop.
   - `MIN_SPEECH_SECONDS = 2.0` gates `language_confident`.
   - `music` is generic across vocal and instrumental tracks (never claim vocal-vs-instrumental separation).
   - Keep `is_pure_english_speech` (strict) distinct from `has_english_speech` (inclusive).
6. **Text probe semantics (`src/egemma2/text_probe.py`):**
   - Taps `language_model.layers[2]` (`TEXT_TAP_LAYER = 2`, `512`-d) via `_TappedEncoderLayer` mid-pass or `text_probe_only` early exit.
   - `NFC` normalization; `body_mean_l2` over `64`-token windows (`hop = 32`, single window up to `80` tokens).
   - `build_body_token_mask()` must exclude BOS/EOS/PAD, task/title prefix (`prefix_token_count()` using `prefix.rstrip()`), media tokens, and standalone media-adjacent separator whitespace tokens (`id=236743`) so interleaved `composite_vision` items stay accurate mid-pass.
   - `BAYESIAN_PRIOR_TOKENS = 6.0`, `MIN_PROSE_TOKENS = 5`; `mask_social_wrappers=False` by default.
7. **Frozen binary artifacts:** Never mutate `src/egemma2/assets/*.npz` or `scripts/mlx_parity_ref.npz` without explicit parity and eval verification.

---

## 3. Environment & Verification

- **Environment:** Python 3.13 managed by `uv` (`uv run ...`). Run MLX hardware tests serially (8 GB unified RAM).
- **Fast probe/filter subset** (46 weight-free tests):
  ```bash
  uv run pytest tests/test_audio_probe_v2.py tests/test_text_probe.py tests/test_store_filters.py -q
  ```
- **Full weight-free suite** (no embedding model load; what CI runs on Linux, macOS and Windows, see `.github/workflows/ci.yml`). Mark any new test that needs the real weights with `@pytest.mark.weights`:
  ```bash
  uv run pytest -q -m "not weights"
  ```
- **PyTorch backend, Windows and Linux layers** (weight-free; tiny random checkpoint; platform-only tests skip elsewhere):
  ```bash
  EGEMMA2_BACKEND=torch uv run pytest tests/test_engine_torch.py tests/test_windows_port.py tests/test_linux_port.py -q
  ```
- **Apple Silicon hardware group** (13 tests, marked `weights`). The on-AC discovery checkpoint is skipped unless `EGEMMA2_VERIFY_WATCH_CHECKPOINT=1`, so a default run reports 12 passed, 1 skipped. Run in a fresh process, with the Watch fixture first for its process RSS measurement:
  ```bash
  uv run pytest tests/test_v02_mlx_e2e.py tests/test_engine.py -q
  ```
- **CLI smoke checks** (do not start a daemon):
  ```bash
  uv run egemma2 --help
  uv run egemma2 mcp --help
  uv run egemma2 watch --help
  ```

---

## 4. v0.2 Operational Notes

- `egemma2 index --deep <directory>` and `egemma2 watch <directory>` write to `~/.local/share/egemma2/index_v2.db` by default. Plain `index` still uses the separate v0.1 `index.db`; `search` prefers an existing v0.2 index. Use `search --v2`, `context add/list/rm`, and `mcp` for the v0.2 retrieval path. Do not migrate a v0.1 database in place.
- `egemma2 watch --setup --dry-run --json` prints a setup plan without applying it. On macOS non-dry setup compiles the helper; signing, Full Disk Access, and LaunchAgent installation are manual. On Windows and Linux it writes the task XML or the systemd user units but never registers or enables them. Do not bootstrap a job or leave `serve`, `mcp`, or `watch` running after ad-hoc checks.
- Preserve the weight-free import path: top-level SDK imports must not load an embedding model, start a helper, or open an index. Keep package version, MCP server version, and helper bundle version aligned. When building a wheel, verify `egemma2/swift/Egemma2Helper.swift` and `egemma2/assets/*.npz` are present.

See [`docs/DESIGN_V02.md`](docs/DESIGN_V02.md) for the architecture and [`docs/TECHNICAL.md`](docs/TECHNICAL.md) for CLI and MCP examples.
