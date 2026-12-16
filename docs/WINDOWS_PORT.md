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

   **AMD GPU:** install AMD's ROCm build of PyTorch for your card instead. See [AMD GPUs (ROCm)](#amd-gpus-rocm).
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
| Swift helper: Vision OCR | `Windows.Media.Ocr` through `winrt`, falling back to RapidOCR, then the `tesseract` command |
| Swift helper: PDFKit | pypdfium2 |
| Swift helper: WKWebView rendering | Headless Edge (or Chrome) with an isolated profile |
| LaunchAgent | Task Scheduler XML: twice daily, AC power only, stops on battery, below-normal priority, no elevation |
| `~/Documents` default root | The Documents known folder, which follows OneDrive redirection |

### Scheduled Watch on Windows

`egemma2 watch --setup` writes the task XML to `%LOCALAPPDATA%\egemma2\egemma2-watch.xml` and prints the `schtasks /Create /TN egemma2-watch /XML …` command. It never registers the task itself. `--setup --dry-run --json` prints the plan without writing anything. Run `egemma2 watch --dry-run` on your roots first.

## Folders Watch refuses on Windows

Watch decides from the path alone first (no disk access), then checks each folder's own entry. The rules live in `fs_guards.GuardTables`: `windows_tables()` builds them from the environment and the known-folder API, `posix_tables()` holds the macOS rules and `linux_tables()` adds the Linux ones (see [LINUX.md](LINUX.md#folders-watch-refuses-on-linux)), and `PathRules` applies either set on any machine. That is what lets `tests/test_fs_guards_windows.py` check the Windows decisions on a Mac or in Linux CI; its last eight tests run only on Windows; `tests/test_fs_guards_rules.py` checks the allow, deny and `--include` precedence on both tables, against the real folders.

Paths are compared the way Win32 reads them: case-folded, `/` and `\` alike, `\\?\C:\` and `\\.\C:\` read as `C:\`, `\\?\UNC\host\share` as `\\host\share`, trailing dots and spaces dropped from each name (`C:\Windows.` opens `C:\Windows`), and 8.3 short names (`C:\PROGRA~1`) expanded. A name with a colon after the drive (`file:stream`) is refused as `invalid_path`.

| Folder or pattern | Reason code | Lifted by | Why |
|---|---|---|---|
| Any volume or share root (`C:\`, `D:\`, `\\nas\share`), the profiles folder (`C:\Users`) | `container_root` | `--allow` on that root itself | Watching a whole disk or every profile is rarely what's meant; pick a folder inside |
| `%SystemRoot%`, `ProgramData` (environment and known folders, so a moved install still counts); `Windows` directly under any drive | `system_tree` | `--include system`, `--allow` | The OS itself, not written by you |
| `Program Files`, `Program Files (x86)` (environment and known folders); `Program Files`, `Program Files (x86)`, `WindowsApps`, `WpSystem`, `XboxGames` directly under any drive; any `steamapps` folder | `app_tree` | `--include apps`, `--allow` | Installed apps and games, also on a second drive; game assets would flood the index |
| `~\AppData` (Roaming, Local, LocalLow, so also `Local\Programs` and `Local\Microsoft\WindowsApps`) | `home_library` | `--allow` | App settings, caches, browser and mail profiles. Roaming holds credentials and tokens, so no category lifts it; allow just the folder you mean |
| Other folders in `C:\Users` (or the relocated profiles folder) | `other_home` | `--allow` | Other people's files |
| `C:\Users\Public` | allowed | | Shared with every account on purpose; `Public\AppData` stays refused |
| `C:\Users\Default` | `private_system` | `--allow` | Template for new accounts |
| `Windows.old`, `Recovery`, `PerfLogs` under any drive | `private_system` | `--allow` | Old installs, the recovery image and OS logs |
| `$Recycle.Bin`, `System Volume Information`, `$WINDOWS.~BT`, `$WINDOWS.~WS`, `$WinREAgent`, `$SysReset`, `$GetCurrent`, `Config.Msi`, `MSOCache`, `pagefile.sys`, `hiberfil.sys`, `swapfile.sys`, `DumpStack.log` at any depth | `private_system` | `--allow` | Recycle bins, restore points, upgrade staging and memory files. Also applied on macOS to Windows disks |
| `\\?\Volume{…}`, `\\wsl$\…`, `\\wsl.localhost\…` | `virtual_tree` | `--allow` | A second name for a volume already reachable by its drive letter, or a Linux file system behind a slow share (run egemma2 inside WSL for those files) |
| `\\.\…`, `\\?\GLOBALROOT\…`, named pipes | `device` | never (hard floor) | Raw devices, pipes and shadow-copy device paths, where a read can block or return a whole disk |
| Symlinks and junctions, including the legacy ones (`Documents and Settings`, `~\My Documents`, `~\Application Data`) | `symlink` | never (hard floor) | They point at folders Watch reaches by their real path; the legacy ones loop. Allow the target instead |
| Cloud placeholders that aren't on this PC (OneDrive and other sync apps) | `dataless` | never (hard floor) | Reading one downloads it. Files kept on the device are indexed as usual |
| A different volume mounted inside the root | `mount` | never (hard floor) | Choose it as its own root |

Shared rules apply on Windows as on macOS, and `--allow` lifts them too: `.noindex` and `CACHEDIR.TAG` markers, hidden and build folders, and secrets such as `.env` and `.key`. Watch's own database and state folders (`excluded`) are on the hard floor.

## Choosing what Watch indexes

Three kinds of flag, on `egemma2 watch` and carried into the scheduled task by `watch --setup`:

- `--include system` and `--include apps` (repeatable) turn on a whole category that is skipped by default. `system` is the OS itself: `C:\Windows` and `ProgramData` on Windows, `/System`, `/Library`, `/usr`, `/bin`, `/sbin`, `/etc` on macOS. `apps` is installed software: `Program Files` on any drive, Store, Xbox and Steam folders on Windows, `/Applications` and `.app`, `.framework`, `.bundle`, `.kext`, `.pkg` bundles on macOS. `--include-system` is shorthand for `--include system` only, and `--include-apps` for `--include apps`. They are independent: turning on system files does not turn on apps. (Before December 2026 `--include-system` meant both, so a scheduled task made with it now skips apps until it is set up again with `--include-apps` too.)
- `--allow PATH` (repeatable) indexes that folder or file even where a built-in rule would skip it: an AppData folder, `~/Library/Mobile Documents`, a hidden folder, a `.noindex` folder, another account's shared folder, a whole drive.
- `--deny PATH` (repeatable) never indexes that folder or file, whatever else applies.

These are the only user-facing path lists. The database, its `-wal`, `-shm`, `-journal` and lock files, and the state folder that Watch passes to the guards internally are the `excluded` part of the hard floor, not a separate list you can edit.

### Which rule wins

1. **The hard floor.** Nothing lifts it, not even `--allow`. It holds only things that would make Watch misbehave, never privacy choices:
   - `excluded`: Watch's own database and state. Indexing them would index Watch's own writes, every run, forever.
   - `device`: `/dev`, `/proc`, `/sys`, `/.vol`, `\\.\…`, `\\?\GLOBALROOT\…`, pipes. A read can block forever or return a raw disk.
   - `special`: sockets, FIFOs and device files met inside a folder, for the same reason.
   - `symlink`: links and junctions. Following them causes loops and double indexing; allow the target instead.
   - `dataless`: cloud placeholders. Reading one downloads it.
   - `mount`: another volume mounted inside a root. Its identity can change under Watch; add it as its own root.
   - `invalid_path`, `outside_root`: names that aren't a file or folder (`file:stream`, a NUL), or paths outside the roots.
2. **Your `--allow` and `--deny` entries.** The most specific entry that covers the path decides. When an allow and a deny name the very same path, deny wins. Folders on the way down to an allowed path are opened so Watch can reach it, but nothing else in them is indexed.
3. **The built-in rules.** `--include` lifts its category everywhere. An `--allow` entry lifts every rule that matched the allowed path or a folder above it. Rules that match something inside the allowed folder still apply: allowing `AppData` still skips a `.ssh` folder, an `id_rsa` file or a recycle bin inside it, unless you allow those too.

Examples:

| Flags | Result |
|---|---|
| `--allow %APPDATA%\Zotero` | Zotero is indexed; the rest of AppData is not. `AppData` and `Roaming` are opened only to reach it |
| `--allow D:\Data --deny D:\Data\Raw --allow D:\Data\Raw\Keep` | `Data` indexed, `Raw` skipped, `Raw\Keep` indexed (the deepest entry wins each time) |
| `--allow D:\Data\Shared --deny D:\Data\Shared` | Skipped: a tie goes to deny |
| `--include apps --deny "C:\Program Files"` | Other app folders indexed, `Program Files` skipped: a deny beats a category |
| `--allow C:\Users\Ana\.egemma2` | Still skipped (`excluded`), and Watch prints why |
| `--allow D:\` | The whole drive is watched; built-in rules inside it (recycle bin, `System Volume Information`, hidden folders) still apply |

Entries are compared the same way as the folder rules (case, `\\?\`, trailing dots and short names don't matter on Windows). An `--allow` on a link is refused as `symlink` and does not allow the folder it points to; a `--deny` on a link also skips the folder it points to, since that only ever skips more.

When an `--allow` entry hits the hard floor, Watch logs it and the dry run prints a line such as `--allow C:\link can't be honoured: it is a link or junction, which Watch never follows (allow its target instead).`, and the dry-run JSON lists it under `allow_notes`. The plain-text dry run lists every `--allow` and `--deny` entry under "Your folder rules" and says which ones match nothing, because they aren't under any watched folder or don't exist yet; the JSON has the same under `rule_entries`. The dry-run notice for skipped categories names the flag that lifts each one (`--include system` or `--include apps`). Taking a flag away again stops new indexing there but does not remove files already indexed.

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

- An ONNX Runtime backend (`onnx-community/embeddinggemma-2-ONNX`, q8) for machines with neither an NVIDIA GPU nor a ROCm-capable AMD one (DirectML).
- Live change notifications (`ReadDirectoryChangesW` / USN journal). Watch stays a scheduled, resumable scanner, as on macOS.
- An installer or a PowerToys Command Palette extension as a search front end.

## AMD GPUs (ROCm)

AMD's ROCm builds of PyTorch run egemma2 on Radeon cards with no other setup. ROCm reuses PyTorch's
`cuda` device, so the engine picks the GPU and bf16 by itself, and `egemma2 info` names the ROCm
version and the card's gfx target, for example `PyTorch 2.12.0+rocm7.14.1 (Radeon RX 5500 XT, ROCm 7.14, gfx1012, bfloat16)`.

Install the build for your card's gfx target from AMD's multi-arch index instead of the CUDA step
above. Keep the project in a folder whose path has no spaces.

```powershell
uv venv --python 3.12
uv pip install --index-url https://repo.amd.com/rocm/whl-multi-arch/ "torch[device-gfx1012]==2.12.0+rocm7.14.1" "torchvision==0.27.0+rocm7.14.1"
uv pip install -e ".[windows-ocr]"
uv run --no-sync egemma2 info
```

Swap `gfx1012` for your card's target (RX 5500 XT: `gfx1012`; RX 5700 XT: `gfx1010`); the
`device-*` extras are listed in ROCm TheRock's `RELEASES.md` and `SUPPORTED_GPUS.md`. The index has
cp311 to cp313 wheels for Windows. Use `uv run --no-sync` afterwards, because a plain `uv sync`
puts PyPI's CPU-only torch back.

AMD's own release notes list only Windows 11 and RDNA3 and RDNA4 cards, while TheRock marks the
RDNA1 targets as built and tested. It runs on Windows 10 IoT Enterprise LTSC 21H2 with Adrenalin
32.0.21045 (Nov 2026).

Measured on a Radeon RX 5500 XT (4 GB, gfx1012) with a Ryzen 3 3100, Dec 2026, model loaded for
text and images:

| | Texts per second | Images per second | Peak VRAM |
|---|---|---|---|
| ROCm bf16 (default) | 126 | 0.9 | about 1.6 GB |
| ROCm fp32 (`--dtype fp32`) | 88 | 1.0 | about 2.5 GB |
| CPU fp32, same torch build | 0.56 | about 0.003 | |

RDNA1 has no bf16 hardware; torch emulates it at about fp32 speed, and bf16 still halves the
memory. The first GPU load in a new install takes about 45 seconds while HIP kernels are prepared;
after that, starting a new process and loading the model takes about 11 seconds, so a one-off
`egemma2 search` takes about 11 seconds while `egemma2 serve` (what the launcher uses) pays it once.
The ROCm wheel's CPU path uses OpenBLAS and is far slower than the
PyPI build, so keep a ROCm install for machines where the GPU works.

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
