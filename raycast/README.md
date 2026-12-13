# egemma2 for Raycast

A Raycast extension (macOS and Windows, Raycast API 2.16) over the local egemma2 server. It doesn't
index anything itself: it talks to `egemma2 serve` on this computer (see `../docs/SERVER_API.md`).

| Command | What it does |
| --- | --- |
| **Search Files** | Search by meaning as you type. The detail pane shows the matching passage, where it is (page, lines or time), the score and folder notes. Filter by kind in the search bar. Actions: Open, Show in Finder/Explorer, Find Similar, Show Surrounding Text, copy path/name/folder. |
| **Search Images** | A grid of photos, video frames and PDF pages that match, with thumbnails. Same actions, plus Quick Look on macOS. Find Similar shows a grid of similar pictures. |
| **Watch Status** | Whether Watch is running, the last run, files indexed, problems, the watched folders and the allow/deny rules. Actions: Run Now, Dry Run (and its plan), Stop Run, Manage Watch. Follows a run while it's going. |
| **Manage Watch** | Folders, allow and deny rules, system/app folders, scope, time cap and battery. Saved with `PUT /v1/watch/config`, the same file `egemma2 watch --config` and the scheduled job read. |
| **Model Info** | The loaded model, backend, device, memory use and idle unload time. Action: Unload Model. |
| **egemma2 Watch** (widget) | A Stats card for Root Search: files indexed, the last run and how many problems. Actions: Open Watch Status, Run Watch Now. |

## Setup

1. Start the server: `egemma2 serve` (it answers on `http://127.0.0.1:8174`). To keep the scheduled job and
   Raycast on the same settings, set Watch up once with `egemma2 watch --setup --config`.
2. Install the extension in development mode (needs Node.js 22.22.2 or later):

   ```
   cd raycast
   npm install
   npm run dev
   ```

   `npm run dev` adds the commands to Raycast and rebuilds on save. Add the widget with **Manage Widgets**.
3. If the server runs on another port, change **Server URL** in the extension's preferences. Only
   `127.0.0.1`, `localhost` and `[::1]` are accepted, matching the server's own local-only rule.

When the server isn't running, every command shows "egemma2 isn't running" with the start command to copy.

## How thumbnails work

Raycast's images and markdown can show a local file but can't make requests themselves. The extension
fetches each picture from `/v1/thumbnail` with Node (which sends no `Origin` header, so the server's
browser block doesn't apply), saves it in the extension's support folder, and shows that file. The cache
key includes the file's modification time and size, and the folder keeps the newest 600 pictures.

## Development

```
npm run check         # ESLint, Prettier and TypeScript
npm test              # unit tests (no server needed)
npm run test:server   # the client against a real `egemma2 serve` with a tiny random-weight model
npm run build         # Raycast's production build into dist/
npm run lint          # Raycast's full lint; it checks the author with raycast.com, so it needs the network
```

`npm run test:server` uses the repo's `.venv` (run `uv sync` at the repo root first) or the interpreter in
`EGEMMA2_PYTHON`, builds a tiny model and a small indexed folder in a temp directory, starts the server on a
free port and exercises search, images, Find Similar, context, Watch settings, Dry Run, Run Now, the widget
summary and unload. CI runs it on Linux.

The extension isn't published to the Raycast Store. `author` in `package.json` should be your Raycast
handle before publishing.
