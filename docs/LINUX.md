# Linux

egemma2-engine runs on Linux with the PyTorch backend, the same one Windows uses (see [WINDOWS_PORT.md](WINDOWS_PORT.md) for how the engine is split and the `EGEMMA2_*` settings). Watch has Linux versions of its file, power, idle and scheduling code, and an in-process helper in place of the macOS Swift helper.

## Install

1. Python 3.11 to 3.13 and [uv](https://docs.astral.sh/uv/), then `uv sync`. On Linux the locked `torch` wheel is the CUDA build from PyPI. Without an NVIDIA GPU, the CPU build is much smaller:
   ```bash
   uv venv && uv pip install --torch-backend=cpu -e . --group dev
   ```
   Then use `uv run --no-sync …`, so uv doesn't swap the CUDA wheel back in.
2. From your distribution: `ffmpeg` for audio and video, `tesseract-ocr` (or `uv pip install -e ".[linux-ocr]"` for RapidOCR) for screenshots and scanned PDFs, and Chromium or Google Chrome for HTML pages.
3. `egemma2 pull`, then `egemma2 info`.

## The helper on Linux

`linux_helper.LinuxHelperClient` does what the Swift helper does on macOS, in the same process. It shares its code with the Windows helper (`portable_helper.py`):

| Job | Linux |
|---|---|
| PDF text, page count, rendering | pypdfium2 |
| OCR | RapidOCR when the `linux-ocr` extra is installed, else the `tesseract` command, else none (text layers still index) |
| HTML | Headless Chromium, Chrome, Edge or Brave with scripts off, an isolated profile and no network. `EGEMMA2_HTML_BROWSER` points at any other Chromium-family binary. Running as root adds `--no-sandbox`, which Chromium requires there. On Ubuntu 23.10 and later, a Chromium without its own AppArmor profile can't start its sandbox; the snap and Google's `.deb` have one, and the error names the setting `EGEMMA2_BROWSER_NO_SANDBOX=1` for a machine you trust |
| Power | `/sys/class/power_supply`: on battery when a system battery is discharging and no mains or USB supply is online. Mouse and headset batteries are ignored, and a desktop never reads as on battery |
| Low power | `/sys/firmware/acpi/platform_profile` set to `low-power` |
| Thermal | Each `/sys/class/thermal` zone against its own trip points: passive is fair, hot is serious, critical is critical. Serious and critical hold Watch, as on macOS |
| Input idle | GNOME's Mutter idle monitor over D-Bus, else the X11 screensaver extension. Other Wayland desktops report unknown, and Watch then skips the idle-based micro-sleeps |
| CPU load | `/proc/stat` |
| Default root | The XDG Documents folder (`~/Documentos`, `~/Dokumente`…) from `user-dirs.dirs`, else `~/Documents` |

## Background runs with systemd

`egemma2 watch --setup` writes a systemd **user** service and timer to `~/.config/systemd/user/` and prints how to turn them on. It never enables them; `--setup --dry-run --json` writes nothing.

```bash
egemma2 watch ~/Documents --dry-run              # check the roots first
egemma2 watch ~/Documents --setup                # write egemma2-watch.service and .timer
systemctl --user daemon-reload
systemctl --user enable --now egemma2-watch.timer
systemctl --user list-timers egemma2-watch.timer
journalctl --user -u egemma2-watch.service       # what each run did
```

The policy matches the LaunchAgent and the Windows task: a 10-minute slice at 02:00 and 13:00, missed runs skipped, only on AC power (`ConditionACPower`), lowest CPU and I/O priority, stopped after 15 minutes, never two at once. Your `--include`, `--allow` and `--deny` flags and the `HF_HOME`, `HF_HUB_CACHE` and `EGEMMA2_*` variables are carried into the unit; `HF_TOKEN` never is. A user timer runs only while you are logged in, unless you run `loginctl enable-linger`.

To remove it: `systemctl --user disable --now egemma2-watch.timer`, then delete the two files.

## Folders Watch refuses on Linux

On top of the shared rules (hidden and build folders, secrets, caches, `.noindex`, other homes):

| Folder | Reason code | Lifted by |
|---|---|---|
| `/usr`, `/etc`, `/bin`, `/sbin`, `/boot`, `/lib*`, `/nix`, `/gnu` | `system_tree` | `--include system`, `--allow` |
| `/opt`, `/snap` | `app_tree` | `--include apps`, `--allow` |
| `/run`, `/var/lib`, `/var/cache`, `/var/log`, `/var/spool`, `/var/snap`, `/root`, `lost+found` | `private_system` | `--allow` |
| `~/snap` | `home_library` | `--allow` |
| `/afs` | `virtual_tree` | `--allow` |
| `/proc`, `/sys`, `/dev` | `device` | never |

Removable drives under `/run/media/<user>` and `/media/<user>` are allowed, as are `/mnt` and `/srv` folders; `/`, `/home`, `/media`, `/mnt`, `/run/media` and `/srv` themselves count as roots too broad to watch whole. NFS, SMB/CIFS, FUSE (sshfs, rclone, gvfs), 9p, Ceph, Lustre and AFS volumes are refused for resumable paging and show as partial in a timed run, like non-APFS volumes on macOS; an uncapped run (`--max-minutes 0`) walks them more slowly.

On local filesystems (ext4, btrfs, xfs, tmpfs and others) Watch saves its place inside a large folder with `getdents64` offsets, as it does with APFS cookies on macOS.

## What is verified

On Ubuntu 24.04 in the cloud, with a tiny random EmbeddingGemma 2 checkpoint (`tests/_tiny_torch_model.py`), because Hugging Face downloads were blocked there:

- The full weight-free suite, including `tests/test_linux_port.py`.
- Resumable paging on ext4, tmpfs, btrfs and xfs.
- `watch` over a folder with a text file, an HTML page, a text PDF, a scanned PDF, a screenshot and a photo, then `search` finding each, with OCR by tesseract and by RapidOCR.
- X11 idle from a virtual display, and the systemd units through `systemd-analyze verify`.

Not yet verified: the real `google/embeddinggemma-2` weights, a GPU, GNOME's idle monitor on a real desktop, a laptop's battery and thermal readings, the timer running under a real user session, and HTML rendering on a machine with Chromium (it runs in CI on GitHub's Ubuntu and Windows images).
