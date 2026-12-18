# egemma2 Launcher

A search window for the files in the folders you choose. You use it mainly from the keyboard. It is built
with [GPUI](https://www.gpui.rs). Press the shortcut from any app, type, and open the file.

- **Search** inside documents, pictures, audio, video and code. Results are grouped by kind, with the top
  result first. Less likely results stay hidden behind a "Show N more" row.
- **Filters**: All, Documents, Pictures, Audio, Video, Code. Tab and Shift-Tab move between them.
  Pictures switches to a grid of thumbnails. The groups in the list use the same names.
- **Search by picture**: ⌘I / Ctrl+I picks a picture. You can also drop one on the window.
  ⌘D / Ctrl+D finds files like the selected one.
- **Preview** on the right. It shows a thumbnail, where the match is (page, lines, time), the score,
  folder notes, and the matched words highlighted.
- **Footer** shows how many files you can search and when they were last updated. When you hover over
  it, it highlights with a › and opens the Folders page. A Settings button sits at the right (⌘, / Ctrl+,).
- **Menu bar icon** (macOS) or **tray icon** (Windows), with Search, Settings, Update Now and Quit. On
  Windows, click the icon to search and right-click it for the menu. Hover over it to see what egemma2
  is doing.
- **Get started**: opens by itself the first time, when no folders are saved yet. Pick folders (Documents
  is one click), turn on background updates, and build the first index, all in the window. It stays in
  Settings to come back to.
- **Settings**: General (shortcut, open at login, appearance, where to look). Folders (folders to search,
  exceptions, updates, and System files and Apps switches; these switches show up only when one of your
  folders holds such files). Advanced (the search engine and how it runs). About. No setting
  asks for a command, a path or an argument.

## How it talks to egemma2

The app calls `egemma2 serve` on `http://127.0.0.1:8174` (see `docs/SERVER_API.md`). If nothing answers
there, the app starts `egemma2 serve --idle-timeout 300` itself. That way the model unloads after 5 idle
minutes. To find `egemma2`, it looks first at `egemma2_path` in `launcher.json` (not shown in the app), then in `PATH`, then in the usual
install folders (`~/.local/bin`, Homebrew, and Python's user Scripts folder on Windows). A server that the
app started stops when you quit the app, whether from the menu bar icon or any other way. The app stops it
when it quits. The server also exits by itself within a second or two if the app is gone
(`EGEMMA2_PARENT_PID`). Its log is in the app's data folder (Settings → Advanced → Show log).

## Run it

You need rustup (<https://rustup.rs>) and egemma2 installed. GPUI needs Rust 1.100 or newer. So
`launcher/rust-toolchain.toml` pins 1.100. The first build here downloads it for this folder only. Your
default toolchain stays as it is. If your rustup is too old to do that by itself, run
`rustup toolchain install 1.100` once.

```sh
cd launcher
cargo run --release
```

- **macOS**: the Command Line Tools are enough (`xcode-select --install`). The app lives in the menu bar,
  not the Dock. The default shortcut is ⌥⌘Space.
- **Windows**: install the "Desktop development with C++" workload of Visual Studio Build Tools. This gives
  you the MSVC linker. The default shortcut is Ctrl+Alt+Space. The icon is in the tray. Windows hides new
  tray icons under the ^ arrow at first. To keep it in view, drag it from there onto the taskbar.
- **Linux** builds are for CI and testing. There is no tray icon there, and the window is a plain window
  with no title bar or borders. First install `libxkbcommon-dev libxkbcommon-x11-dev libwayland-dev
  libx11-xcb-dev libfontconfig1-dev libfreetype-dev`.

`--background` starts the app without opening the search window. Open at login uses this.

Open at login is off until you turn it on in Settings → General.

## Keys in the search window

| Key | Does |
| --- | --- |
| ↑ ↓ | Move through the results (in the grid, ↑ ↓ move one picture at a time) |
| ↵ | Open |
| ⌘↵ / Ctrl+↵ | Show in Finder / Explorer |
| ⌘C / Ctrl+C | Copy the path (or the selected text in the search field) |
| ⌘K / Ctrl+K | More actions |
| ⌘D / Ctrl+D | Find similar files |
| ⌘I / Ctrl+I | Search by image |
| Tab, Shift-Tab | Next or previous filter |
| ⌘, / Ctrl+, | Settings |
| Esc | Close the menu, clear the picture, clear the text, then hide the window |

## Settings file

The settings are in `launcher.json` in the config folder. That is `~/Library/Application Support/egemma2/`
on macOS, `%APPDATA%\egemma2\` on Windows, and `~/.config/egemma2/` on Linux.
`EGEMMA2_LAUNCHER_SETTINGS` points it to another place. Watch's own settings are saved by the server, in
the same file that `egemma2 watch --config` uses. The "Keep updating in the background" switch (Folders,
and Get started) registers the twice-daily and catch-up runs with Task Scheduler on Windows or as systemd
user timers on Linux, through `PUT /v1/watch/background`; they read those saved settings on every run.
On macOS that switch isn't available yet, because the helper needs signing and Full Disk Access.

## Tests

`cargo test` runs the unit tests. You can also run the API client against a real server on a tiny test
index. This needs no model download:

```sh
uv run python launcher/tests/fixture.py /tmp/lfx
EGEMMA2_BACKEND=torch EGEMMA2_DEVICE=cpu uv run egemma2 serve --db /tmp/lfx/index_v2.db \
  --watch-config /tmp/lfx/watch_config.json --state-dir /tmp/lfx/watch_state \
  --model /tmp/lfx/tiny-model --dtype fp32 &
cd launcher && EGEMMA2_LAUNCHER_LIVE_URL=http://127.0.0.1:8174 cargo test live_server
```
