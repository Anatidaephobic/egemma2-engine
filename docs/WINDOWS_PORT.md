# Windows port (`windows-port` branch)

This branch runs egemma2-engine on Windows (and Linux) with PyTorch, while Apple Silicon keeps the MLX path unchanged. The research behind the choices is in [`WINDOWS_LANDSCAPE.md`](WINDOWS_LANDSCAPE.md).

**Status:** code complete for every CLI command, the SDK, the HTTP server, the MCP server and Watch. It was tested on Linux with a tiny random EmbeddingGemma 2 checkpoint and simulated Windows APIs. It has **not** yet run on a real Windows machine or with the real `google/embeddinggemma-2` weights. See [What is verified](#what-is-verified).

## Install on Windows

1. Install Python 3.13 and [uv](https://docs.astral.sh/uv/), then clone the repo and check out `windows-port`.
2. `uv sync` (or `uv tool install --editable .`). This pulls the PyTorch stack instead of MLX.
3. **NVIDIA GPU:** the `torch` wheel on PyPI is CPU-only on Windows. Replace it with a CUDA build from the PyTorch index that matches your driver, for example:
   ```powershell
   uv pip install --reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu130
   ```
   Pick the exact CUDA tag from the selector on pytorch.org.
4. Audio and video need ffmpeg on `PATH` (`winget install Gyan.FFmpeg`). Video decoding uses PyAV, which ships its own ffmpeg.
5. Optional OCR for screenshots and scanned PDFs: `uv pip install -e ".[windows-ocr]"`, then add an OCR language in **Settings > Time & language > Language & region**. Without Windows OCR, the extra's RapidOCR (ONNX) is used.
6. `egemma2 pull` downloads `google/embeddinggemma-2` (about 1.5 GB, bf16, not gated). `egemma2 info` shows the backend, for example `PyTorch 2.15.0 (NVIDIA GeForce RTX …, bfloat16)`.

### Settings

| Variable | Values | Default |
|---|---|---|
| `EGEMMA2_BACKEND` | `mlx`, `torch` | `mlx` on Apple Silicon with MLX installed, else `torch` |
| `EGEMMA2_DEVICE` | `cuda`, `xpu`, `mps`, `cpu` | first available, in that order |
| `EGEMMA2_DTYPE` | `bf16`, `fp32` | bf16 on CUDA with bf16 support and on XPU, else fp32 |
| `EGEMMA2_MODEL` | model id or local folder | `google/embeddinggemma-2` on torch |

`fp16` is refused: the model card warns that it returns NaN or degraded vectors.

## How the engine is split

| Module | Role |
|---|---|
| `engine.py` | Facade. Picks the backend once and re-exports it, so `from egemma2.engine import EmbeddingEngine` keeps working. |
| `engine_common.py` | Backend-free pieces: backend choice, model ids, task prompts, MRL truncation, image/audio loading, `MultimodalItem`. |
| `engine_base.py` | Shared orchestration: mode escalation, batching, probes, text/image/audio/video/interleaved/file embedding. |
| `engine_mlx.py` | The original MLX engine, now a subclass of `EngineBase`. |
| `engine_torch.py` | transformers `EmbeddingGemma2Model` with the same selective loading, early-exit layer-2 text probe and audio-tower probe taps. |

The torch backend pools exactly as mlx-vlm does (mean over the attention mask, prompt included, then L2 normalise), so vectors from either backend should land in the same index. The probes (`audio_probe.py`, `text_probe.py`) now have NumPy paths and run without MLX.

On Apple Silicon nothing changes: the dependency markers still install only `mlx` and `mlx-vlm`, and the MLX tests are unchanged.

## macOS pieces and their Windows replacements

| macOS | Windows (this branch) |
|---|---|
| MLX / mlx-vlm 8-bit | PyTorch + transformers, bf16 on CUDA/XPU, fp32 on CPU |
| `/`-joined path prefixes (folder contexts, reconcile ranges) | Native separator: contexts match `\` or `/`, and the reconcile range uses `os.sep` |
| Hugging Face cache at `~/.cache/huggingface/hub` | `engine_common.hf_hub_cache_dir()`: HF_HUB_CACHE, then HF_HOME/hub, then the default, as `huggingface_hub` does |
| bf16 wherever `torch.cuda.is_bf16_supported()` | bf16 only on compute 8.0+ (Ampere or newer); Turing and older CUDA cards, such as the RTX 2060 SUPER, run fp32, since their bf16 is emulated. `EGEMMA2_DTYPE` still overrides |
| `flock`, `openat`-style directory handles | `LockFileEx`; path-based directory references that refuse reparse points (`_fsio.py`) |
| Directory change stamps from `stat` | Live LastWriteTime and ChangeTime read from a directory handle (`_fsio.lstat`), because a by-name stat can return the parent index's lazily updated copy. NTFS stamps times from the ~15.6 ms system tick, so `_fsio.lstat` only returns directory times at least 50 ms old (it waits out the rest), like git's racily-clean rule; a change just after a checkpoint then always moves the stamp |
| APFS directory cookies for resumable discovery | Ordinal paging on local NTFS/ReFS; other filesystems are reported as partial, as on macOS |
| iCloud dataless files | OneDrive / cloud placeholders (`RECALL_ON_DATA_ACCESS`, `RECALL_ON_OPEN`, `OFFLINE`) are skipped, never hydrated |
| `/System`, `/Library`, `~/Library`, bundles | `C:\Windows`, `Program Files`, `ProgramData`, `$Recycle.Bin`, `System Volume Information`, `~/AppData`, other users' profiles |
| `host_statistics` CPU ticks | `GetSystemTimes` |
| IOKit power, Low Power Mode, thermal state | `GetSystemPowerStatus` (AC line, battery saver). Windows has no public thermal signal, so CPU load and battery saver stand in |
| Swift helper: Vision OCR | `Windows.Media.Ocr` through `winrt`, falling back to RapidOCR |
| Swift helper: PDFKit | pypdfium2 |
| Swift helper: WKWebView rendering | Headless Edge (or Chrome) with an isolated profile |
| LaunchAgent | Task Scheduler XML: twice daily, AC power only, stops on battery, below-normal priority, no elevation |
| `~/Documents` default root | The Documents known folder, which follows OneDrive redirection |

### Scheduled Watch on Windows

`egemma2 watch --setup` writes the task XML to `%LOCALAPPDATA%\egemma2\egemma2-watch.xml` and prints the `schtasks /Create /TN egemma2-watch /XML …` command. It never registers the task itself. `--setup --dry-run --json` prints the plan without writing anything. Run `egemma2 watch --dry-run` on your roots first.

## What is verified

All of this ran on Linux in the cloud. Hugging Face model downloads were blocked there, so a tiny random EmbeddingGemma 2 checkpoint (`tests/_tiny_torch_model.py`) stood in for the real weights.

- **Both backends, full weight-free suite:** the same results as `main` on Linux. The only failures are the two that already fail on Linux (`swiftc` missing; an APFS-only timed discovery test).
- **`tests/test_engine_torch.py`** (8 tests): text with MRL and batch invariance, early-exit text probe matching the mid-pass tap, images with pre-resize, audio probe tap matching the audio-only path, silence skip, interleaved text + image, and video through PyAV.
- **`tests/test_windows_port.py`** (23 pass on Linux, 3 Windows-only skips): backend choice, power/idle maths, task XML, setup plan, system folders, OneDrive placeholders, ordinal paging resume, locks, PDF rendering with pypdfium2, NumPy probe pooling.
- **NumPy vs MLX probe pooling:** identical to within 1e-6.
- **CLI end to end on the torch backend:** `info`, `embed`, `probe-text`, `watch` (one slice over a small folder) and `search` all worked.

## Not yet verified

- **Real Windows APIs:** `LockFileEx`, `GetSystemTimes`, `GetSystemPowerStatus`, idle time, volume checks, the Documents known folder, Windows OCR, headless Edge rendering, and registering the task with `schtasks`. Their tests skip off Windows.
- **Real weights:** cosine parity between `google/embeddinggemma-2` on PyTorch and `mlx-community/embeddinggemma-2-8bit` on MLX. The probes were already checked at Layer 2 on Colab (16/16), but full embeddings on this code path were not.
- **CUDA:** device choice, bf16 speed and memory, and the Watch memory budget on a GPU.
- **Long paths** beyond 260 characters when long-path support is off.

## Suggested first run on a Windows PC

On Windows the tests keep their temporary files in `C:\egemma2-pytest\<user>` instead of the system temp folder, which sits under AppData where Watch never looks. Set `EGEMMA2_TEST_TMP` to use another folder outside `C:\Users`.

```powershell
uv sync
uv run pytest -q --ignore=tests/test_engine.py --ignore=tests/test_v02_mlx_e2e.py
uv run pytest -q tests/test_windows_port.py tests/test_engine_torch.py
uv run egemma2 pull
uv run egemma2 info
uv run egemma2 embed "hello world" --summary
uv run egemma2 watch $env:USERPROFILE\Documents\some-small-folder --dry-run --json
uv run egemma2 watch $env:USERPROFILE\Documents\some-small-folder --max-minutes 5
uv run egemma2 search "a phrase from one of those files"
uv run egemma2 watch --setup --dry-run --json
```

For parity, embed the same few texts, images and audio clips on the Mac and on Windows and compare cosines; anything under about 0.999 needs a look.

## Not done (possible follow-ups)

- An ONNX Runtime backend (`onnx-community/embeddinggemma-2-ONNX`, q8) for machines without an NVIDIA GPU.
- Live change notifications (`ReadDirectoryChangesW` / USN journal). Watch stays a scheduled, resumable scanner, as on macOS.
- An installer or a PowerToys Command Palette extension as a search front end.

## Search in small indexes

Scores are centred per bucket (text, image, audio, ...) once a bucket has 20
samples. A smaller media bucket used to fall back to the global mean, which text
dominates, and text-to-image cosines sit well below text-to-text ones, so even a
good photo match missed the gate in a new or mostly-text index. Such a bucket is
now centred on the main bucket's mean plus the modality gap measured from the
stored vectors (`ranking_v2.estimate_cold_bucket_offsets`). Buckets with 20 or
more samples, and text search, are unchanged. This affects every platform, not
only Windows.
