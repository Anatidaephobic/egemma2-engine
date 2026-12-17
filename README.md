# egemma2-engine

Search your own files by what they mean: documents, code, pictures, audio and video. egemma2 turns each file into a vector with Google's EmbeddingGemma 2 model, keeps them in a SQLite index on your computer, and searches by meaning and by keywords.

It runs on macOS with Apple Silicon (using MLX), and on Windows and Linux (using PyTorch, on an NVIDIA or AMD GPU, or on the CPU).

## What you get

- **A search window** (the launcher): press a shortcut from any app, type, and open the file. See [launcher/README.md](launcher/README.md).
- **Watch**: indexes the folders you choose in short runs, and can run on a schedule in the background.
- **The `egemma2` command**: index, search and embed from a terminal.
- **Local servers** for other apps: an HTTP server with OpenAI-compatible embeddings and search, and a read-only MCP server for AI tools.

## Install

One script sets everything up: it installs [uv](https://docs.astral.sh/uv/) if you don't have it, installs the `egemma2` command with the right PyTorch for your graphics card, puts it on your `PATH`, downloads the model (about 1.5 GB) and checks that it runs.

**Windows** (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/Anatidaephobic/egemma2-engine/main/install.ps1 | iex"
```

**macOS (Apple Silicon) and Linux:**

```bash
curl -LsSf https://raw.githubusercontent.com/Anatidaephobic/egemma2-engine/main/install.sh | sh
```

Then open a new terminal and run `egemma2 info`. Run the script again to update egemma2. `uv tool uninstall egemma2-engine` removes it. From a clone, run `.\install.ps1` or `./install.sh` instead, and it installs that copy.

- **Graphics card:** on Windows the script picks CUDA for NVIDIA cards and AMD's ROCm build for Radeon RX 5000 to 9000 cards, and the CPU otherwise. On Linux, uv picks CUDA, ROCm or the CPU from your drivers. `EGEMMA2_GPU=cpu` forces the CPU build. For AMD cards the script doesn't know, set `EGEMMA2_GFX` to the card's gfx target (see [AMD GPUs](docs/WINDOWS_PORT.md#amd-gpus-rocm)).
- **ffmpeg** reads audio files. On Windows the script offers to install it with winget, and on macOS with Homebrew. On Linux it tells you the command.
- `EGEMMA2_SKIP_MODEL=1` skips the model download, and `EGEMMA2_NO_MODIFY_PATH=1` leaves your `PATH` alone.

### Install by hand

You need Python 3.11 to 3.13, [uv](https://docs.astral.sh/uv/), and ffmpeg for audio and video.

```bash
git clone https://github.com/anatidaephobic/egemma2-engine.git
cd egemma2-engine
uv sync
uv run egemma2 pull    # download the model
uv run egemma2 info    # check which backend and device it uses
```

To get a global `egemma2` command instead of `uv run egemma2`, run `uv tool install --editable .`.

- **macOS:** Apple Silicon only. It installs MLX and no PyTorch.
- **Windows:** the default PyTorch is CPU-only. For an NVIDIA or AMD GPU, OCR, and other details, see [docs/WINDOWS_PORT.md](docs/WINDOWS_PORT.md#install-on-windows).
- **Linux:** the default PyTorch is the CUDA build. For a smaller CPU-only install and the extra system packages, see [docs/LINUX.md](docs/LINUX.md#install).

## Index your files

```bash
egemma2 watch ~/Documents/notes --dry-run          # see what would be indexed
egemma2 watch ~/Documents/notes --max-minutes 10   # index for up to 10 minutes
egemma2 watch --setup                              # print how to run it on a schedule
```

- With no folder given, Watch uses your Documents folder.
- Each run picks up where the last one stopped. Run it again until everything is indexed.
- It skips system folders, installed apps, secrets, caches and files that are only in the cloud. `--include system`, `--include apps`, `--allow PATH` and `--deny PATH` change that.
- By default it stops on battery and when the computer runs hot, and it runs at low priority so your apps stay fast.
- `--setup` prints a plan for a LaunchAgent (macOS), Task Scheduler (Windows) or a systemd timer (Linux). It never installs a scheduled job by itself.

## Search

Use the launcher, or the terminal:

```bash
egemma2 search "quarterly revenue"
egemma2 search --image reference.jpg
egemma2 search "binary search implementation" --scope code
```

If your index is small and image or audio results are missing, add `--min-z 0`.

## Run the search window

You need [rustup](https://rustup.rs) and egemma2 installed.

```sh
cd launcher
cargo run --release
```

The default shortcut is ⌥⌘Space on macOS and Ctrl+Alt+Space on Windows. The launcher starts `egemma2 serve` by itself when it needs it. See [launcher/README.md](launcher/README.md) for build requirements and keys.

## Learn more

- [docs/TECHNICAL.md](docs/TECHNICAL.md): every command, model variants, the language probes, Watch in detail, the HTTP and MCP servers, the Python SDK and tests.
- [docs/SERVER_API.md](docs/SERVER_API.md): the HTTP routes the launcher uses.
- [docs/WINDOWS_PORT.md](docs/WINDOWS_PORT.md) and [docs/LINUX.md](docs/LINUX.md): platform details.
- [docs/DESIGN_V02.md](docs/DESIGN_V02.md): the design of the index and search.

## Credits

Built on [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) by Google DeepMind and [MLX / `mlx-vlm`](https://github.com/Blaizzy/mlx-vlm). Ideas from [DigUp](https://github.com/ARahim3/DigUp), [Omni](https://github.com/hanxiao/omni-macos) and [QMD](https://github.com/tobi/qmd); see [docs/TECHNICAL.md](docs/TECHNICAL.md#prior-art).
