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
| `flock`, `openat`-style directory handles | `LockFileEx`; path-based directory references that refuse reparse points (`_fsio.py`) |
| Directory change stamps from `stat` | Live LastWriteTime and ChangeTime read from a directory handle (`_fsio.lstat`), because a by-name stat can return the parent index's lazily updated copy. NTFS stamps times from the ~15.6 ms system tick, so `_fsio.lstat` only returns directory times at least 50 ms old (it waits out the rest), like git's racily-clean rule; a change just after a checkpoint then always moves the stamp |
| APFS directory cookies for resumable discovery | Ordinal paging on local NTFS/ReFS; other filesystems are reported as partial, as on macOS |
| iCloud dataless files | OneDrive / cloud placeholders (`RECALL_ON_DATA_ACCESS`, `RECALL_ON_OPEN`, `OFFLINE`) are skipped, never hydrated |
| `/System`, `/Library`, `~/Library`, bundles | `C:\Windows`, `Program Files` on any drive, `ProgramData`, `~\AppData`, other users' profiles, device and WSL paths; see [Folders Watch refuses on Windows](#folders-watch-refuses-on-windows) |
| `host_statistics` CPU ticks | `GetSystemTimes` |
| IOKit power, Low Power Mode, thermal state | `GetSystemPowerStatus` (AC line, battery saver). Windows has no public thermal signal, so CPU load and battery saver stand in |
| Swift helper: Vision OCR | `Windows.Media.Ocr` through `winrt`, falling back to RapidOCR |
| Swift helper: PDFKit | pypdfium2 |
| Swift helper: WKWebView rendering | Headless Edge (or Chrome) with an isolated profile |
| LaunchAgent | Task Scheduler XML: twice daily, AC power only, stops on battery, below-normal priority, no elevation |
| `~/Documents` default root | The Documents known folder, which follows OneDrive redirection |

### Scheduled Watch on Windows

`egemma2 watch --setup` writes the task XML to `%LOCALAPPDATA%\egemma2\egemma2-watch.xml` and prints the `schtasks /Create /TN egemma2-watch /XML …` command. It never registers the task itself. `--setup --dry-run --json` prints the plan without writing anything. Run `egemma2 watch --dry-run` on your roots first.

## Folders Watch refuses on Windows

Watch decides from the path alone first (no disk access), then checks each folder's own entry. The rules live in `fs_guards.GuardTables`: `windows_tables()` builds them from the environment and the known-folder API, `posix_tables()` keeps the macOS and Linux rules exactly as they were, and `PathRules` applies either set on any machine. That is what lets `tests/test_fs_guards_windows.py` check the Windows decisions on a Mac or in Linux CI; its last seven tests run only on Windows, against the real folders.

Paths are compared the way Win32 reads them: case-folded, `/` and `\` alike, `\\?\C:\` and `\\.\C:\` read as `C:\`, `\\?\UNC\host\share` as `\\host\share`, trailing dots and spaces dropped from each name (`C:\Windows.` opens `C:\Windows`), and 8.3 short names (`C:\PROGRA~1`) expanded. A name with a colon after the drive (`file:stream`) is refused as `invalid_path`.

| Folder or pattern | Reason code | Lifted by | Why |
|---|---|---|---|
| Any volume or share root (`C:\`, `D:\`, `\\nas\share`), the profiles folder (`C:\Users`) | `container_root` | never | Watching a whole disk or every profile is never what's meant; pick a folder inside |
| `%SystemRoot%`, `Program Files`, `Program Files (x86)`, `ProgramData` (environment and known folders, so a moved install still counts) | `system_tree` | `--include-system` | Installed by the OS or apps, not written by you |
| `Windows`, `Program Files`, `Program Files (x86)`, `WindowsApps`, `WpSystem`, `XboxGames` directly under any drive; any `steamapps` folder | `system_tree` | `--include-system` | Apps and games installed to a second drive; game assets would flood the index |
| `~\AppData` (Roaming, Local, LocalLow, so also `Local\Programs` and `Local\Microsoft\WindowsApps`) | `home_library` | never | App settings, caches, browser and mail profiles. Roaming holds credentials and tokens too, so none of it is lifted |
| Other folders in `C:\Users` (or the relocated profiles folder) | `other_home` | never | Other people's files |
| `C:\Users\Public` | allowed | | Shared with every account on purpose; `Public\AppData` stays refused |
| `C:\Users\Default` | `private_system` | never | Template for new accounts |
| `Windows.old`, `Recovery`, `PerfLogs` under any drive | `private_system` | never | Old installs, the recovery image and OS logs |
| `$Recycle.Bin`, `System Volume Information`, `$WINDOWS.~BT`, `$WINDOWS.~WS`, `$WinREAgent`, `$SysReset`, `$GetCurrent`, `Config.Msi`, `MSOCache`, `pagefile.sys`, `hiberfil.sys`, `swapfile.sys`, `DumpStack.log` at any depth | `private_system` | never | Recycle bins, restore points, upgrade staging and memory files. Also applied on macOS to Windows disks |
| `\\.\…`, `\\?\Volume{…}`, `\\?\GLOBALROOT\…` (shadow copies) | `virtual_tree` | never | Raw devices or a second name for a volume already reachable by its drive letter |
| `\\wsl$\…`, `\\wsl.localhost\…` | `virtual_tree` | never | A Linux file system behind a slow network share, with system folders these rules don't describe. Run egemma2 inside WSL for those files |
| Symlinks and junctions, including the legacy ones (`Documents and Settings`, `~\My Documents`, `~\Application Data`) | `symlink` | never | They point at folders Watch reaches by their real path; the legacy ones loop and deny listing |
| Cloud placeholders that aren't on this PC (OneDrive and other sync apps) | `dataless` | never | Reading one downloads it. Files kept on the device are indexed as usual |
| A different volume mounted inside the root | `mount` | never | Choose it as its own root |

Shared rules apply on Windows as on macOS: `.noindex` and `CACHEDIR.TAG` markers, hidden and build folders, secrets such as `.env` and `.key`, and Watch's own database and state folders (`excluded`).

### Proposed override layout (not built yet)

Today only `--include-system` exists, and it lifts `system_tree` and macOS app bundles together. Everything marked "never" above stays fixed in code, whatever the flags say, and so do your own `.noindex` markers. A proposal for the liftable rest:

1. **Keep one switch, add `--exclude`.** `--include-system` as it is, plus a repeatable `--exclude PATH` that always wins. Smallest change; still all-or-nothing for installed software.
2. **Two categories (suggested).** A repeatable `--include {system,apps}`: `system` is the OS itself (`C:\Windows`, `ProgramData`; `/System`, `/usr`, `/Library`), `apps` is installed software (`Program Files` on any drive, Store and Steam libraries; `/Applications` and `.app`/`.framework` bundles). `--include-system` stays as shorthand for both, so existing scheduled tasks keep working, and `--exclude PATH` always wins. The dry-run notice would name the flag that lifts each skip. Costs one new reason code (`app_tree`).
3. **Per-folder allow list.** `--allow PATH` lifts the liftable rules only under that folder, for example one vendor's manuals in `Program Files`. Most precise, but harder to reason about; could follow option 2 later.

`~\AppData` is deliberately in none of these. If a specific app folder there is wanted (a notes app's vault, say), that is a case for option 3 with its own review.

## What is verified

All of this ran on Linux in the cloud. Hugging Face model downloads were blocked there, so a tiny random EmbeddingGemma 2 checkpoint (`tests/_tiny_torch_model.py`) stood in for the real weights.

- **Both backends, full weight-free suite:** the same results as `main` on Linux. The only failures are the two that already fail on Linux (`swiftc` missing; an APFS-only timed discovery test).
- **`tests/test_engine_torch.py`** (8 tests): text with MRL and batch invariance, early-exit text probe matching the mid-pass tap, images with pre-resize, audio probe tap matching the audio-only path, silence skip, interleaved text + image, and video through PyAV.
- **`tests/test_windows_port.py`** (23 pass on Linux, 3 Windows-only skips): backend choice, power/idle maths, task XML, setup plan, system folders, OneDrive placeholders, ordinal paging resume, locks, PDF rendering with pypdfium2, NumPy probe pooling.
- **`tests/test_fs_guards_windows.py`** (85 pass on Linux, 7 Windows-only skips): every row of the folder table above, relocated installs, exclusions, the unchanged macOS rules, and how reparse points are classified.
- **NumPy vs MLX probe pooling:** identical to within 1e-6.
- **CLI end to end on the torch backend:** `info`, `embed`, `probe-text`, `watch` (one slice over a small folder) and `search` all worked.

## Not yet verified

- **Real Windows APIs:** `LockFileEx`, `GetSystemTimes`, `GetSystemPowerStatus`, idle time, volume checks, the Documents known folder, Windows OCR, headless Edge rendering, and registering the task with `schtasks`. Their tests skip off Windows.
- **Real weights:** cosine parity between `google/embeddinggemma-2` on PyTorch and `mlx-community/embeddinggemma-2-8bit` on MLX. The probes were already checked at Layer 2 on Colab (16/16), but full embeddings on this code path were not.
- **CUDA:** device choice, bf16 speed and memory, and the Watch memory budget on a GPU.
- **OneDrive folders:** placeholders are reparse points; only links and junctions are now refused as links, so a OneDrive folder kept on the PC should index. This follows the documented reparse-tag bits and has not run against a real OneDrive folder.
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

## Precision on the PyTorch backend

The default is bf16 on CUDA and XPU wherever torch reports bf16 support, and fp32
elsewhere. On cards older than Ampere (compute 8.0), such as the RTX 2060 SUPER,
torch emulates bf16; it still works and is the default. fp32 is an opt-in:
`--dtype fp32` on `embed`, `similarity`, `index`, `search`, `probe-audio`,
`probe-text`, `serve`, `mcp` and `watch`, or `EGEMMA2_DTYPE=fp32`.

Measured on an RTX 2060 SUPER (Dec 2026), peak while indexing and searching:

| | VRAM | RAM |
|---|---|---|
| bf16 (default) | about 1.7 GB | about 2.3 GB |
| fp32 (`--dtype fp32`) | about 2.3 GB | about 4.1 GB |

Re-index after switching precision; vectors from the two differ slightly.

A tiny index makes cross-modal z-scores noisy. With six files, a photo that a
description matches best ranked first but scored z 1.59, under the default
`--min-z 2.0`, so plain search hid it. Pass `--min-z 0` (or a lower value) when
searching a small index for images or audio; scores settle as the index grows.
