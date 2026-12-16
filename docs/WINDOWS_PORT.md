# Windows port (`windows-port` branch)

This branch runs egemma2-engine on Windows (and Linux) with PyTorch. On Apple Silicon, the MLX path stays the same. The research behind these choices is in [`WINDOWS_LANDSCAPE.md`](WINDOWS_LANDSCAPE.md).

**Status:** the code is done for every CLI command, the SDK, the HTTP server, the MCP server and Watch. It was tested on Linux with a tiny random EmbeddingGemma 2 checkpoint and simulated Windows APIs. It has **not** yet run on a real Windows machine or with the real `google/embeddinggemma-2` weights. See [What is verified](#what-is-verified).

## Install on Windows

The quickest way is the install script in the [README](../README.md#install). It does the steps below for you, including the NVIDIA or AMD PyTorch build, OCR and the model download. To do it by hand:

1. Install Python 3.13 and [uv](https://docs.astral.sh/uv/). Then clone the repo and check out `windows-port`.
2. Run `uv sync` (or `uv tool install --editable .`). This installs the PyTorch stack instead of MLX.
3. **NVIDIA GPU:** on Windows, the `torch` wheel on PyPI only uses the CPU. Replace it with a CUDA build from the PyTorch index that matches your driver. For example:
   ```powershell
   uv pip install --reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu130
   ```
   Pick the exact CUDA tag from the selector on pytorch.org.

   **AMD GPU:** install AMD's ROCm build of PyTorch for your card instead. See [AMD GPUs (ROCm)](#amd-gpus-rocm).
4. Audio and video need ffmpeg on `PATH` (`winget install Gyan.FFmpeg`). Video decoding uses PyAV, which comes with its own ffmpeg.
5. Optional OCR for screenshots and scanned PDFs: run `uv pip install -e ".[windows-ocr]"`. Then add an OCR language in **Settings > Time & language > Language & region**. If there is no Windows OCR, the extra's RapidOCR (ONNX) is used.
6. `egemma2 pull` downloads `google/embeddinggemma-2` (about 1.5 GB, bf16, not gated). `egemma2 info` shows the backend, for example `PyTorch 2.15.0 (NVIDIA GeForce RTX …, bfloat16)`.

### Settings

| Variable | Values | Default |
|---|---|---|
| `EGEMMA2_BACKEND` | `mlx`, `torch` | `mlx` on Apple Silicon when MLX is installed, otherwise `torch` |
| `EGEMMA2_DEVICE` | `cuda`, `xpu`, `mps`, `cpu` | the first one available, in that order |
| `EGEMMA2_DTYPE` | `bf16`, `fp32` | bf16 on CUDA cards that support bf16 and on XPU, otherwise fp32 |
| `EGEMMA2_MODEL` | model id or local folder | `google/embeddinggemma-2` on torch |

`fp16` is not allowed. The model card warns that it gives NaN or lower-quality vectors.

## How the engine is split

| Module | Role |
|---|---|
| `engine.py` | The front door (facade). It picks the backend once and exports it again, so `from egemma2.engine import EmbeddingEngine` still works. |
| `engine_common.py` | Parts that don't depend on a backend: backend choice, model ids, task prompts, MRL truncation, image/audio loading, `MultimodalItem`. |
| `engine_base.py` | Shared control logic: mode escalation, batching, probes, and text/image/audio/video/interleaved/file embedding. |
| `engine_mlx.py` | The original MLX engine. It is now a subclass of `EngineBase`. |
| `engine_torch.py` | transformers `EmbeddingGemma2Model`, with the same selective loading, early-exit layer-2 text probe and audio-tower probe taps. |

The torch backend pools vectors exactly like mlx-vlm does. It takes the mean over the attention mask (prompt included), then does an L2 normalise. So vectors from either backend should fit in the same index. The probes (`audio_probe.py`, `text_probe.py`) now have NumPy paths and run without MLX.

On Apple Silicon nothing changes. The dependency markers still install only `mlx` and `mlx-vlm`, and the MLX tests are the same as before.

## macOS pieces and their Windows replacements

| macOS | Windows (this branch) |
|---|---|
| MLX / mlx-vlm 8-bit | PyTorch + transformers, bf16 on CUDA/XPU, fp32 on CPU |
| Path prefixes joined with `/` (folder contexts, reconcile ranges) | The native separator: contexts match `\` or `/`, and the reconcile range uses `os.sep` |
| Hugging Face cache at `~/.cache/huggingface/hub` | `engine_common.hf_hub_cache_dir()`: it tries HF_HUB_CACHE, then HF_HOME/hub, then the default, the same way `huggingface_hub` does |
| `flock`, `openat`-style directory handles | `LockFileEx`; directory references by path that refuse reparse points (`_fsio.py`) |
| Directory change stamps from `stat` | The current LastWriteTime and ChangeTime, read from a directory handle (`_fsio.lstat`). A stat by name can return the parent index's copy, which is updated late. NTFS sets times on the ~15.6 ms system tick. So `_fsio.lstat` only returns directory times that are at least 50 ms old (it waits out the rest), like git's racily-clean rule. This way, a change just after a checkpoint always moves the stamp |
| APFS directory cookies for discovery that can resume | Ordinal paging on local NTFS/ReFS. Other filesystems are reported as partial, as on macOS |
| iCloud dataless files | OneDrive and other cloud placeholders (`RECALL_ON_DATA_ACCESS`, `RECALL_ON_OPEN`, `OFFLINE`) are skipped. They are never downloaded (hydrated) |
| `/System`, `/Library`, `~/Library`, bundles | `C:\Windows`, `Program Files` on any drive, `ProgramData`, `~\AppData`, other users' profiles, device paths and WSL paths. See [Folders Watch refuses on Windows](#folders-watch-refuses-on-windows) |
| `host_statistics` CPU ticks | `GetSystemTimes` |
| IOKit power, Low Power Mode, thermal state | `GetSystemPowerStatus` (AC line, battery saver). Windows has no public heat (thermal) signal, so CPU load and battery saver are used instead |
| Swift helper: Vision OCR | `Windows.Media.Ocr` through `winrt`. If that fails, RapidOCR, and then the `tesseract` command |
| Swift helper: PDFKit | pypdfium2 |
| Swift helper: WKWebView rendering | Headless Edge (or Chrome) with its own separate profile |
| LaunchAgent | Task Scheduler XML: runs twice a day, only on AC power, stops on battery, below-normal priority, no admin rights (no elevation) |
| `~/Documents` default root | The Documents known folder. It follows OneDrive redirection |

### Scheduled Watch on Windows

`egemma2 watch --setup` writes the task XML to `%LOCALAPPDATA%\egemma2\egemma2-watch.xml`. It then prints the `schtasks /Create /TN egemma2-watch /XML …` command. It never registers the task itself. `--setup --dry-run --json` shows the plan without writing anything. Run `egemma2 watch --dry-run` on your roots first.

## Folders Watch refuses on Windows

Watch first decides from the path alone, without reading the disk. Then it checks each folder's own entry. The rules live in `fs_guards.GuardTables`. `windows_tables()` builds them from the environment and the known-folder API. `posix_tables()` holds the macOS rules, and `linux_tables()` adds the Linux ones (see [LINUX.md](LINUX.md#folders-watch-refuses-on-linux)). `PathRules` applies either set on any machine. Because of this, `tests/test_fs_guards_windows.py` can check the Windows decisions on a Mac or in Linux CI. Its last eight tests run only on Windows. `tests/test_fs_guards_rules.py` checks which of allow, deny and `--include` wins, on both tables, against the real folders.

Paths are compared the way Win32 reads them. Upper and lower case count as the same. `/` and `\` count as the same. `\\?\C:\` and `\\.\C:\` are read as `C:\`, and `\\?\UNC\host\share` is read as `\\host\share`. Trailing dots and spaces are dropped from each name (`C:\Windows.` opens `C:\Windows`). Short 8.3 names (`C:\PROGRA~1`) are expanded. A name with a colon after the drive (`file:stream`) is refused as `invalid_path`.

| Folder or pattern | Reason code | Lifted by | Why |
|---|---|---|---|
| Any volume or share root (`C:\`, `D:\`, `\\nas\share`), the profiles folder (`C:\Users`) | `container_root` | `--allow` on that root itself | You rarely mean to watch a whole disk or every profile. Pick a folder inside |
| `%SystemRoot%`, `ProgramData` (from the environment and known folders, so a moved install still counts); `Windows` directly under any drive | `system_tree` | `--include system`, `--allow` | The OS itself, not files you wrote |
| `Program Files`, `Program Files (x86)` (from the environment and known folders); `Program Files`, `Program Files (x86)`, `WindowsApps`, `WpSystem`, `XboxGames` directly under any drive; any `steamapps` folder | `app_tree` | `--include apps`, `--allow` | Installed apps and games, also on a second drive. Game files would flood the index |
| `~\AppData` (Roaming, Local, LocalLow, so also `Local\Programs` and `Local\Microsoft\WindowsApps`) | `home_library` | `--allow` | App settings, caches, browser and mail profiles. Roaming holds credentials and tokens, so no category lifts it. Allow just the folder you mean |
| Other folders in `C:\Users` (or the moved profiles folder) | `other_home` | `--allow` | Other people's files |
| `C:\Users\Public` | allowed | | Shared with every account on purpose. `Public\AppData` is still refused |
| `C:\Users\Default` | `private_system` | `--allow` | The template for new accounts |
| `Windows.old`, `Recovery`, `PerfLogs` under any drive | `private_system` | `--allow` | Old installs, the recovery image and OS logs |
| `$Recycle.Bin`, `System Volume Information`, `$WINDOWS.~BT`, `$WINDOWS.~WS`, `$WinREAgent`, `$SysReset`, `$GetCurrent`, `Config.Msi`, `MSOCache`, `pagefile.sys`, `hiberfil.sys`, `swapfile.sys`, `DumpStack.log` at any depth | `private_system` | `--allow` | Recycle bins, restore points, files staged for upgrades, and memory files. Also used on macOS for Windows disks |
| `\\?\Volume{…}`, `\\wsl$\…`, `\\wsl.localhost\…` | `virtual_tree` | `--allow` | A second name for a volume you can already reach by its drive letter, or a Linux file system behind a slow share. For those files, run egemma2 inside WSL |
| `\\.\…`, `\\?\GLOBALROOT\…`, named pipes | `device` | never (hard floor) | Raw devices, pipes and shadow-copy device paths. A read there can block or return a whole disk |
| Symlinks and junctions, including the old legacy ones (`Documents and Settings`, `~\My Documents`, `~\Application Data`) | `symlink` | never (hard floor) | They point at folders that Watch reaches by their real path. The legacy ones loop. Allow the target instead |
| Cloud placeholders that aren't on this PC (OneDrive and other sync apps) | `dataless` | never (hard floor) | Reading one downloads it. Files kept on the device are indexed as usual |
| A different volume mounted inside the root | `mount` | never (hard floor) | Choose it as its own root |

The shared rules apply on Windows just as on macOS, and `--allow` lifts them too. They cover `.noindex` and `CACHEDIR.TAG` markers, hidden and build folders, and secrets such as `.env` and `.key`. Watch's own database and state folders (`excluded`) are on the hard floor.

## Choosing what Watch indexes

There are three kinds of flag. They work on `egemma2 watch`, and `watch --setup` carries them into the scheduled task:

- `--include system` and `--include apps` (repeatable) turn on a whole category that is skipped by default. `system` is the OS itself: `C:\Windows` and `ProgramData` on Windows, and `/System`, `/Library`, `/usr`, `/bin`, `/sbin`, `/etc` on macOS. `apps` is installed software: `Program Files` on any drive and Store, Xbox and Steam folders on Windows, and `/Applications` and `.app`, `.framework`, `.bundle`, `.kext`, `.pkg` bundles on macOS. `--include-system` is short for `--include system` only. `--include-apps` is short for `--include apps`. The two are separate: turning on system files does not turn on apps. (Before December 2026, `--include-system` meant both. So a scheduled task made with it now skips apps, until you set it up again with `--include-apps` too.)
- `--allow PATH` (repeatable) indexes that folder or file even where a built-in rule would skip it. For example: an AppData folder, `~/Library/Mobile Documents`, a hidden folder, a `.noindex` folder, another account's shared folder, or a whole drive.
- `--deny PATH` (repeatable) never indexes that folder or file, no matter what else applies.

These are the only path lists you can set. Watch also passes some paths to the guards itself: the database, its `-wal`, `-shm`, `-journal` and lock files, and the state folder. These are the `excluded` part of the hard floor. They are not a separate list you can edit.

### Which rule wins

1. **The hard floor.** Nothing lifts it, not even `--allow`. It only holds things that would make Watch break or misbehave. It never holds privacy choices:
   - `excluded`: Watch's own database and state. Indexing them would index Watch's own writes, on every run, forever.
   - `device`: `/dev`, `/proc`, `/sys`, `/.vol`, `\\.\…`, `\\?\GLOBALROOT\…`, pipes. A read can block forever or return a raw disk.
   - `special`: sockets, FIFOs and device files found inside a folder, for the same reason.
   - `symlink`: links and junctions. Following them causes loops and indexes things twice. Allow the target instead.
   - `dataless`: cloud placeholders. Reading one downloads it.
   - `mount`: another volume mounted inside a root. Its identity can change while Watch runs. Add it as its own root.
   - `invalid_path`, `outside_root`: names that aren't a file or folder (`file:stream`, a NUL), or paths outside the roots.
2. **Your `--allow` and `--deny` entries.** The most specific entry that covers the path decides. If an allow and a deny name the exact same path, deny wins. Folders on the way down to an allowed path are opened so Watch can reach it. Nothing else in them is indexed.
3. **The built-in rules.** `--include` lifts its category everywhere. An `--allow` entry lifts every rule that matched the allowed path or a folder above it. Rules that match something inside the allowed folder still apply. For example, allowing `AppData` still skips a `.ssh` folder, an `id_rsa` file or a recycle bin inside it, unless you allow those too.

Examples:

| Flags | Result |
|---|---|
| `--allow %APPDATA%\Zotero` | Zotero is indexed. The rest of AppData is not. `AppData` and `Roaming` are opened only to reach it |
| `--allow D:\Data --deny D:\Data\Raw --allow D:\Data\Raw\Keep` | `Data` is indexed, `Raw` is skipped, `Raw\Keep` is indexed (the deepest entry wins each time) |
| `--allow D:\Data\Shared --deny D:\Data\Shared` | Skipped: a tie goes to deny |
| `--include apps --deny "C:\Program Files"` | Other app folders are indexed and `Program Files` is skipped: a deny beats a category |
| `--allow C:\Users\Ana\.egemma2` | Still skipped (`excluded`), and Watch prints why |
| `--allow D:\` | The whole drive is watched. Built-in rules inside it (recycle bin, `System Volume Information`, hidden folders) still apply |

Entries are compared the same way as the folder rules. On Windows, case, `\\?\`, trailing dots and short names don't matter. An `--allow` on a link is refused as `symlink`. It does not allow the folder the link points to. A `--deny` on a link also skips the folder it points to, because that can only ever skip more.

When an `--allow` entry hits the hard floor, Watch logs it. The dry run prints a line such as `--allow C:\link can't be honoured: it is a link or junction, which Watch never follows (allow its target instead).`, and the dry-run JSON lists it under `allow_notes`. The plain-text dry run lists every `--allow` and `--deny` entry under "Your folder rules". It also says which ones match nothing, because they aren't under any watched folder or don't exist yet. The JSON has the same list under `rule_entries`. The dry-run notice for skipped categories names the flag that lifts each one (`--include system` or `--include apps`). If you take a flag away again, Watch stops indexing there and removes the files it already indexed there after its next full pass. The same goes for a new `--deny` entry or `.noindex` file. A folder Watch can't open, a drive that isn't connected or a file that is only in the cloud never causes a removal.

## What is verified

All of this ran on Linux in the cloud. Hugging Face model downloads were blocked there. So a tiny random EmbeddingGemma 2 checkpoint (`tests/_tiny_torch_model.py`) was used in place of the real weights.

- **Both backends, full weight-free suite:** the same results as `main` on Linux. The only failures are the two that already fail on Linux (`swiftc` missing; an APFS-only timed discovery test).
- **`tests/test_engine_torch.py`** (8 tests): text with MRL and batch invariance (the same result in any batch), the early-exit text probe matching the mid-pass tap, images with pre-resize, the audio probe tap matching the audio-only path, silence skip, interleaved text + image, and video through PyAV.
- **`tests/test_windows_port.py`** (23 pass on Linux, 3 Windows-only skips): backend choice, power/idle maths, task XML, setup plan, system folders, OneDrive placeholders, resuming ordinal paging, locks, PDF rendering with pypdfium2, NumPy probe pooling.
- **`tests/test_fs_guards_windows.py`** (85 pass on Linux, 7 Windows-only skips): every row of the folder table above, moved installs, exclusions, the unchanged macOS rules, and how reparse points are classified.
- **NumPy vs MLX probe pooling:** the same to within 1e-6.
- **CLI end to end on the torch backend:** `info`, `embed`, `probe-text`, `watch` (one slice over a small folder) and `search` all worked.

## Not yet verified

- **Real Windows APIs:** `LockFileEx`, `GetSystemTimes`, `GetSystemPowerStatus`, idle time, volume checks, the Documents known folder, Windows OCR, headless Edge rendering, and registering the task with `schtasks`. Their tests are skipped when not on Windows.
- **Real weights:** cosine parity (whether the vectors match) between `google/embeddinggemma-2` on PyTorch and `mlx-community/embeddinggemma-2-8bit` on MLX. The probes were already checked at Layer 2 on Colab (16/16). Full embeddings on this code path were not.
- **CUDA:** device choice, bf16 speed and memory, and the Watch memory budget on a GPU.
- **OneDrive folders:** placeholders are reparse points. Now only links and junctions are refused as links, so a OneDrive folder kept on the PC should index. This follows the documented reparse-tag bits. It has not been run against a real OneDrive folder.
- **Long paths** over 260 characters when long-path support is off.

## Suggested first run on a Windows PC

On Windows, the tests keep their temporary files in `C:\egemma2-pytest\<user>`, not in the system temp folder. The system temp folder is under AppData, where Watch never looks. Set `EGEMMA2_TEST_TMP` to use another folder outside `C:\Users`.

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

To check parity, embed the same few texts, images and audio clips on the Mac and on Windows, and compare the cosines. Anything under about 0.999 needs a closer look.

## Not done (possible follow-ups)

- An ONNX Runtime backend (`onnx-community/embeddinggemma-2-ONNX`, q8) for machines with neither an NVIDIA GPU nor an AMD GPU that ROCm supports (DirectML).
- Live change notifications (`ReadDirectoryChangesW` / USN journal). Watch stays a scheduled scanner that can resume, as on macOS.
- An installer, or a PowerToys Command Palette extension as a search front end.

## AMD GPUs (ROCm)

egemma2 runs on Radeon cards with AMD's ROCm build of PyTorch, with no other setup. ROCm uses PyTorch's
`cuda` device name, so the engine picks the GPU and bf16 by itself. `egemma2 info` shows the ROCm
version and the card's gfx target (its chip family), for example
`PyTorch 2.12.0+rocm7.14.1 (Radeon RX 5500 XT, ROCm 7.14, gfx1012, bfloat16)`.

Do this instead of the NVIDIA step above. Install the build for your card's gfx target from AMD's
multi-arch index. Keep the project in a folder whose path has no spaces.

```powershell
uv venv --python 3.12
uv pip install --index-url https://repo.amd.com/rocm/whl-multi-arch/ "torch[device-gfx1012]==2.12.0+rocm7.14.1" "torchvision==0.27.0+rocm7.14.1"
uv pip install -e ".[windows-ocr]"
uv run --no-sync egemma2 info
```

Replace `gfx1012` with your card's target. For example, the RX 5500 XT is `gfx1012` and the RX 5700 XT
is `gfx1010`. ROCm TheRock's `RELEASES.md` and `SUPPORTED_GPUS.md` list the `device-*` extras. The
index has Windows wheels for Python 3.11 to 3.13. Afterwards, use `uv run --no-sync`. A plain
`uv sync` puts back PyPI's torch, which only uses the CPU.

AMD's own release notes list only Windows 11 and RDNA3 and RDNA4 cards. TheRock marks the older RDNA1
cards as built and tested. It was tested on Windows 10 IoT Enterprise LTSC 21H2 with the Adrenalin
32.0.21045 driver (Nov 2026).

Measured on a Radeon RX 5500 XT (4 GB, gfx1012) with a Ryzen 3 3100 (Dec 2026), with the model
loaded for text and images:

| | Texts per second | Images per second | Peak VRAM |
|---|---|---|---|
| ROCm bf16 (default) | 126 | 0.9 | about 1.6 GB |
| ROCm fp32 (`--dtype fp32`) | 88 | 1.0 | about 2.5 GB |
| CPU fp32, same torch build | 0.56 | about 0.003 | |

RDNA1 cards have no bf16 hardware. torch emulates bf16 at about fp32 speed, and bf16 still uses half
the memory.

The first GPU load in a new install takes about 45 seconds while the GPU code (HIP kernels) is
prepared. After that, starting a new process and loading the model takes about 11 seconds. So a
one-off `egemma2 search` takes about 11 seconds, while `egemma2 serve` (which the launcher uses)
waits only once.

The ROCm build's CPU path is far slower than PyPI's build. So only use a ROCm install on machines
where the GPU works.

## Search in small indexes

Scores are centred per bucket (text, image, audio, ...) once a bucket has 20
samples. Before, a smaller media bucket fell back to the global mean, and text
makes up most of that mean. Text-to-image cosines are much lower than
text-to-text ones. So even a good photo match missed the gate in a new or
mostly-text index. Now such a bucket is centred on the main bucket's mean plus
the modality gap (the gap between kinds of media). The gap is measured from the
stored vectors (`ranking_v2.estimate_cold_bucket_offsets`). Buckets with 20 or
more samples, and text search, are unchanged. This affects every platform, not
only Windows.

## Precision on the PyTorch backend

The default is bf16 on CUDA and XPU wherever torch reports bf16 support, and
fp32 elsewhere. On cards older than Ampere (compute 8.0), such as the RTX 2060
SUPER, torch emulates bf16. It still works and is the default. fp32 is opt-in:
use `--dtype fp32` on `embed`, `similarity`, `index`, `search`, `probe-audio`,
`probe-text`, `serve`, `mcp` and `watch`, or set `EGEMMA2_DTYPE=fp32`.

Measured on an RTX 2060 SUPER (Dec 2026), peak use while indexing and searching:

| | VRAM | RAM |
|---|---|---|
| bf16 (default) | about 1.7 GB | about 2.3 GB |
| fp32 (`--dtype fp32`) | about 2.3 GB | about 4.1 GB |

Re-index after you switch precision. Vectors from the two are slightly different.

In a tiny index, cross-modal z-scores are noisy. With six files, a photo that a
description matched best ranked first, but it scored z 1.59. That is under the
default `--min-z 2.0`, so plain search hid it. Pass `--min-z 0` (or a lower
value) when you search a small index for images or audio. Scores settle as the
index grows.
