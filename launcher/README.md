# egemma2 Launcher

A keyboard-first search window for what egemma2 Watch has indexed, built with
[GPUI](https://www.gpui.rs). Press the shortcut from any app, type, and open the file.

- **Search** documents, pictures, audio, video and code. Results are grouped by kind with a
  best match on top; weak matches stay behind a "Show weak matches" row.
- **Filters**: All, Documents, Images, Audio, Video, Code (Tab and Shift-Tab move between them).
  Images switches to a thumbnail grid.
- **Search by image**: ⌘I / Ctrl+I picks a picture, or drop one on the window.
  ⌘D / Ctrl+D finds files like the selected one.
- **Preview** on the right: thumbnail, where the match is (page, lines, time), score, folder
  notes, and the matched words highlighted.
- **Footer** shows how Watch is doing; click it for Watch settings.
- **Menu bar icon** (macOS) or **tray icon** (Windows) with Search, Settings, Run Watch Now, Quit.
- **Settings**: shortcut, open at login, appearance (follows the system by default), search
  defaults, Watch folders and rules, Watch runs (preview or run now), engine and server.

## How it talks to egemma2

The app calls `egemma2 serve` on `http://127.0.0.1:8174` (see `docs/SERVER_API.md`). If nothing
answers there, it starts `egemma2 serve --idle-timeout 300` itself, so the model unloads after
5 idle minutes. It looks for `egemma2` in Settings → Engine, then `PATH`, then the usual install
folders (`~/.local/bin`, Homebrew, Python's user Scripts folder on Windows). A server it started
stops when you quit the app from the menu bar icon. Its log is in the app's data folder
(Settings → Engine → Show server log).

## Run it

You need rustup (<https://rustup.rs>) and egemma2 installed. GPUI needs Rust 1.100 or newer, so
`launcher/rust-toolchain.toml` pins 1.100: the first build here downloads it for this folder only,
and your default toolchain stays as it is. If your rustup is too old to do that by itself, run
`rustup toolchain install 1.100` once.

```sh
cd launcher
cargo run --release
```

- **macOS**: the Command Line Tools are enough (`xcode-select --install`). The app lives in the
  menu bar, not the Dock. The default shortcut is ⌥⌘Space.
- **Windows**: install the "Desktop development with C++" workload of Visual Studio Build Tools
  for the MSVC linker. The default shortcut is Ctrl+Alt+Space. The icon is in the tray (it may
  be under the ^ overflow arrow).
- **Linux** builds for CI and testing; there is no tray icon there, and the window is a plain
  undecorated window. Install `libxkbcommon-dev libxkbcommon-x11-dev libwayland-dev
  libx11-xcb-dev libfontconfig1-dev libfreetype-dev` first.

`--background` starts it without opening the search window (this is what open at login uses).

Open at login is off until you turn it on in Settings → General.

## Keys in the search window

| Key | Does |
| --- | --- |
| ↑ ↓ | Move through results (in the grid, ↑ ↓ step one picture) |
| ↵ | Open |
| ⌘↵ / Ctrl+↵ | Show in Finder / Explorer |
| ⌘C / Ctrl+C | Copy the path (or the selected text in the search field) |
| ⌘K / Ctrl+K | More actions |
| ⌘D / Ctrl+D | Find similar files |
| ⌘I / Ctrl+I | Search by image |
| Tab, Shift-Tab | Next or previous filter |
| ⌘, / Ctrl+, | Settings |
| Esc | Close the menu, clear the picture, clear the text, then hide |

## Settings file

`launcher.json` in the config folder (`~/Library/Application Support/egemma2/` on macOS,
`%APPDATA%\egemma2\` on Windows, `~/.config/egemma2/` on Linux). `EGEMMA2_LAUNCHER_SETTINGS`
points it somewhere else. Watch's own settings are saved by the server, the same file
`egemma2 watch --setup --config` uses. Scheduled background Watch runs are still set up once with
`egemma2 watch --setup`.

## Tests

`cargo test` runs the unit tests. To run the API client against a real server on a tiny test
index (no model download):

```sh
uv run python launcher/tests/fixture.py /tmp/lfx
EGEMMA2_BACKEND=torch EGEMMA2_DEVICE=cpu uv run egemma2 serve --db /tmp/lfx/index_v2.db \
  --watch-config /tmp/lfx/watch_config.json --state-dir /tmp/lfx/watch_state \
  --model /tmp/lfx/tiny-model --dtype fp32 &
cd launcher && EGEMMA2_LAUNCHER_LIVE_URL=http://127.0.0.1:8174 cargo test live_server
```
