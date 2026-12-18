# egemma2 server API (for Raycast and other local clients)

`egemma2 serve` runs a small HTTP server for light clients, such as a Raycast extension. By default it
answers on `http://127.0.0.1:8174`. The API version is `"1"`. `GET /health` reports it as `api_version`.

```
egemma2 serve [--host 127.0.0.1] [--port 8174] [--db PATH] [--state-dir PATH] [--watch-config PATH]
```

- `--db` is the v0.2 index that the search and Watch routes use. The default is
  `~/.local/share/egemma2/index_v2.db`.
- `--watch-config` is the file with the saved Watch settings. The default is
  `~/.local/share/egemma2/watch_config.json`, or `EGEMMA2_WATCH_CONFIG`.

## Local only

- By default the server listens only on loopback (this computer). If you make it listen elsewhere, it
  prints a warning.
- When it listens on loopback, every request must carry `Host: 127.0.0.1`, `localhost` or `[::1]` (any
  port). Other requests get `403`. This blocks web pages that use DNS rebinding.
- Any request with an `Origin` header gets `403`. So a web page in a browser can't call the API. Raycast
  and other native clients don't send `Origin`.
- `/v1/thumbnail` only serves files that are already in the index.

Errors use FastAPI's shape: `{"detail": "message"}`. Validation errors use `{"detail": [...]}` with `422`.

## Model routes (unchanged)

| Route | What it does |
| --- | --- |
| `GET /health` | `{status, model, backend, loaded, idle_unload_seconds, api_version, db_path}` |
| `GET /v1/models` | A model list in the OpenAI style. |
| `POST /v1/unload` | Unloads the model right away. |
| `POST /v1/embeddings`, `/v1/embeddings/multimodal`, `/v1/audio/probe`, `/v1/text/probe` | Same as before. |

## Search Files and Search Images

### `POST /v1/search`

Request. Every field is optional, but you must give a `query`, `image`, `audio` or `video`:

```json
{
  "query": "tax receipts 2025",
  "image": null, "audio": null, "video": null,
  "modalities": ["image", "video", "composite_vision"],
  "formats": ["pdf", "jpg"],
  "scope": "personal",
  "top_k": 10,
  "min_z": null,
  "languages": null, "roles": null,
  "exclude_noise": false, "confident_only": false,
  "group_by_file": true,
  "with_thumbnail_only": false
}
```

- `scope`: `personal` (the default), `code` or `all`.
- `modalities`: the chunk groups `text`, `image`, `audio`, `video`, `composite_vision`, `folder_gist`.
- `formats`: kinds of file (`image`, `video`, `pdf`, `html`, `doc`, `code`, `audio`, `ts`) or file
  extensions.
- `top_k`: 0 to 100. `min_z`: the cut-off for how close in meaning a hit must be. `0` turns it off. `null`
  uses the default.
- `with_thumbnail_only`: keep only hits that have a picture. Search Images sends this together with the
  visual modalities above.
- Media queries (`image`/`audio`/`video`) take a local path or a URL.

Response:

```json
{
  "query": "tax receipts 2025", "dim": 768, "count": 1,
  "hits": [{
    "rank": 1,
    "file_path": "/Users/me/Documents/receipts/2025.pdf",
    "file_name": "2025.pdf", "folder": "/Users/me/Documents/receipts", "exists": true,
    "scope": "personal", "kind": "pdf", "centering_bucket": "text",
    "score": 0.61, "z": 4.2, "z_dir": 4.0, "z_eff": 4.2, "cov": 1.0, "weak": false,
    "chunk_index": 3, "loc_start": 2, "loc_end": 2,
    "preview": "…matching chunk text…",
    "contexts": [{"path_prefix": "/Users/me/Documents/receipts", "description": "Scanned receipts"}],
    "matched_terms": ["tax", "receipts"], "is_lookup": false,
    "metadata": {},
    "thumbnail": "pdf_page",
    "thumbnail_url": "/v1/thumbnail?path=%2FUsers%2F…&chunk_index=3"
  }]
}
```

`thumbnail` is `"image"`, `"video_frame"`, `"pdf_page"` or `null`. `contexts` are the folder notes that
apply to the file. `409` means the index was built with a different model from the one the server runs.

### `POST /v1/search/similar` (Find Similar)

```json
{"path": "/Users/me/Pictures/a.jpg", "chunk_index": 0, "modalities": null, "scope": "all",
 "top_k": 10, "include_same_file": false, "with_thumbnail_only": false}
```

This uses the vector already stored for that chunk, so it does not load the model. The response is the
same as for `/v1/search`, with `query: null`. You get `404` for an unknown chunk, and `409` if the chunk
has no vector.

### `GET /v1/context?path=…&chunk_index=…&window=2`

Returns the chunks next to a hit, for the hit's detail view:
`{path, chunk_index, window, found, scope, kind, contexts, chunks: [{chunk_index, centering_bucket, loc_start, loc_end, preview, metadata}]}`.

### Folder notes

| Route | Body / query | Response |
| --- | --- | --- |
| `GET /v1/contexts` | | `{contexts: [{path_prefix, description}]}` |
| `PUT /v1/contexts` | `{path, description}` (an absolute path) | `{path_prefix, description}` |
| `DELETE /v1/contexts?path=…` | | `{removed}`, or `404` if there is none |

### `GET /v1/thumbnail?path=…&chunk_index=0&size=256`

Returns `image/jpeg`. The long side is at most `size` pixels (32 to 1024). Photos are resized and turned
upright, including HEIC, HEIF and AVIF. Video hits show the frame at the chunk's start time. PDF page hits
show that page. You get `404` when the file isn't indexed, is gone, or has no picture. You get `415` when
the picture can't be made on this system. Results are cached by path, size and modification time.

## Watch Status, Manage Watch and the widget

### Saved Watch settings

`GET /v1/watch/config` → `{path, saved, config, rules}`. `saved` is `false` until something is saved.
Until then, `config` holds the defaults (the Documents folder).

`PUT /v1/watch/config` with:

```json
{
  "version": 1,
  "folders": ["/Users/me/Documents", "/Users/me/Pictures"],
  "allow": ["/Users/me/Documents/.notes"],
  "deny": ["/Users/me/Documents/Private"],
  "include": ["system"],
  "scope": "personal",
  "max_minutes": 5,
  "on_battery": false,
  "priority": "low",
  "catch_up": "overnight",
  "overnight_hours": [1, 7]
}
```

- `folders`: at least one absolute path. `allow`/`deny`: absolute paths. The most specific rule wins. If
  two rules are equally specific, deny wins. A path can't be in both lists.
- `include`: `system`, `apps`. `scope`: `personal` or `code`.
- `max_minutes`: how long one run may take, including time spent waiting while the CPU is busy. `0` means
  no limit. Then the run goes on until the work is done, and it waits out busy-CPU pauses however long
  they last. Battery, Low Power and heat still stop any run right away.
- `priority`: `low` (the default) or `normal`. At `low`, each run lowers its own process priority. Your
  apps always get the processor and disk first, and Watch uses what is left. It keeps going while you're
  busy, just more slowly, instead of pausing. At `normal` it runs at normal priority. It pauses while other
  programs use most of the CPU (90% on 8 or more cores). Battery, Low Power and heat stop it in both cases.
- `catch_up`: `overnight` (the default), `idle` or `off`. This sets what the hourly catch-up job does while
  a first index still has work waiting. `overnight` runs during `overnight_hours` at normal priority, and
  keeps the computer awake while it runs. `overnight_hours` are local hours `[start, end)`. The default is
  `[1, 7]`, and the range may cross midnight. `idle` runs for up to 55 minutes at low priority, once the
  computer has been idle for 15 minutes. `off` adds no runs.
- Unknown keys or bad values get `400`, with a `detail` you can read.

The response is the same as for `GET`. `rules` lists each allow/deny entry with a `status`: `applies`,
`outside_roots` or `missing`. `DELETE /v1/watch/config` removes the file.

The CLI reads the same file: `egemma2 watch --config` (or `--config PATH`). Folders you give on the
command line replace the saved ones. Other flags add to the saved settings. `egemma2 watch --setup --config`
installs a scheduled job that reads the file on every run. So later edits from Raycast take effect without
setting it up again.

### `GET /v1/watch/status`

```json
{
  "running": false,
  "config_path": "…/watch_config.json", "config_saved": true, "config": {…}, "rules": […],
  "index": {"db_path": "…/index_v2.db", "exists": true, "model_id": "…", "dim": 768, "files": 1520, "chunks": 9031, "vectors": 8800},
  "folders": [{"path": "/Users/me/Documents", "exists": true, "files_indexed": 1200, "reaches": []}],
  "left_out": {"system": 0, "apps": 14},
  "last_run": {…report…},
  "job": {…job…} ,
  "problems": ["3 files couldn't be read and were set aside."]
}
```

Each folder's `reaches` lists the `--include` categories the folder runs into, based on where it is. A
whole drive or `/` reaches both. `/Applications` or `Program Files` reaches `apps`. `/System` or
`C:\Windows` reaches `system`. An ordinary folder reaches none. `left_out` counts what the newest run or
finished preview skipped in each category. `system` means system trees. `apps` means app trees and app
bundles found inside your folders. This lets an app offer those switches only where they apply.

`last_run` is the report that every real Watch run writes next to the index (`<db>.watch-report.json`).
This is true whether the run came from the CLI, the scheduled job or the server. Its fields are
`{state, trigger, started_at, finished_at, duration_seconds, roots,
scope, db_path, config_path, max_minutes, stats, error, files_indexed, files_indexed_at_start,
files_per_minute, catch_up, priority, version}`. `state` is `running`, `finished`, `failed`, `cancelled` or
`interrupted`. `interrupted` means a run that never finished. `trigger` is `server` for runs started
through the API, `catch_up` for catch-up runs, and `cli` for everything else, including scheduled runs. A
launcher can set `EGEMMA2_WATCH_TRIGGER` to label its own runs. `catch_up` says why a catch-up run ran
("catching up overnight"). `priority` says how the run was scheduled ("low priority (macOS background)").
A catch-up run that had nothing to do writes no report.

### `GET /v1/watch/summary` (widget)

This is small and cheap. It is for a widget that refreshes every 10 seconds or more:

```json
{
  "state": "idle",
  "files_indexed": 1520,
  "last_run": {"state": "finished", "trigger": "cli", "started_at": "…", "finished_at": "…",
               "duration_seconds": 41.2, "files_scanned": 12, "chunks_embedded": 30,
               "chunks_backfilled": 0, "files_deleted": 1, "files_quarantined": 0, "quarantined_files": [],
               "audio_waiting_files": 0, "missing_audio_tools": [],
               "timed_out": false, "held": false, "hold_reason": null},
  "waiting": null,
  "catch_up": {"mode": "overnight", "overnight_hours": [1, 7], "backlog": true, "files_waiting": 5200,
               "folders_waiting": 0, "still_finding_files": false, "folders_not_started": [],
               "files_per_minute": 21.4, "estimate_minutes": 243.0},
  "problems": []
}
```

`catch_up` shows how much of a first index is left. `backlog` is true in two cases. One is while a
watched folder hasn't finished its first pass (`still_finding_files`, with `folders_waiting` still to look
through). The other is while found files are waiting to be indexed (`files_waiting`). `files_per_minute`
is the speed of the last run that added at least 20 files in a minute or more. `estimate_minutes` is the
indexing time left at that speed. It is `null` until every file has been found, because the total isn't
known yet. `/v1/watch/status` has the same `catch_up` object.

`state` is `running`, `waiting`, `idle` or `never_run`. `waiting` means a run started here was paused by a
safety hold, and it will try again by itself. In that case the `waiting` object is
`{"reason": "the computer is on battery", "resume_at": "…", "attempts": 2}`, and `problems` says the same
thing in a sentence. Otherwise `waiting` is `null`. A file that Watch can't read (a corrupt photo, for
example) doesn't stop the run. The file is set aside until it changes. It is counted in
`files_quarantined`, named in `quarantined_files` (up to 50) and mentioned in `problems`.

Sound needs ffmpeg. When ffmpeg isn't installed, `missing_audio_tools` names what is missing. The sound in
audio and video files waits, and `audio_waiting_files` counts those files. They are not set aside. The
pictures in videos are still indexed. The first run after ffmpeg is installed picks up the sound. Video
files with no picture track (a sound-only `.mp4`, for example) are indexed as audio.

Photos are read upright (EXIF rotation). Photos over 40 megapixels are read at 4096 pixels on the long
side. Photos over 400 megapixels are set aside. Text files are read as UTF-8, UTF-16 or Windows-1252
(Latin-1). Only their first 8 MB are indexed.

### Run Now and Dry Run

- `GET /v1/watch/background` → `{supported, enabled}`: whether scheduled background updates are on
  (Task Scheduler on Windows, systemd user timers on Linux; `supported` is false on macOS for now).
- `PUT /v1/watch/background` with `{"enabled": true}` registers the twice-daily and catch-up runs, which
  read the saved Watch settings with `--config`, saving the folders shown first if they were never saved; `409` when there are no folders. `{"enabled": false}`
  removes them and leaves the index alone.
- `POST /v1/watch/run` with `{"dry_run": false}` → `202 {job}`. The server first unloads its own model.
  Then it starts `egemma2 watch --json` as a separate process. That process uses the saved settings, the
  same index, and the model the index was built with. You get `409` if a run is already going. That can be
  a run from the server, or a real run from anywhere else.
- `GET /v1/watch/run` → `{job}` or `{job: null}`.
- `POST /v1/watch/run/cancel` → stops the server's run, or the wait before its next try. You get `404` if
  there is none. The run is asked to stop. If it is still going 5 seconds later, it is ended by force. The
  progress made so far stays saved.

`job`: `{id, dry_run, state, started_at, finished_at, exit_code, result, error, stderr_tail, attempts,
will_resume, resume_at, waiting_reason, gave_up}`. Its `state` is `running`, `waiting`, `finished`,
`failed` or `cancelled`.

A safety hold can stop a real run. The holds are: on battery, Low Power Mode, too hot, or another Watch run
using the index. The run doesn't end there. The job goes to `waiting`, with `will_resume: true`. The plain
reason is in `waiting_reason`, and the time of the next try is in `resume_at`. It tries again after 1, 2, 5
and 10 minutes, and then every 30 minutes. Each try checks the holds before it loads anything. So a try
made while the hold lasts ends at once. Each try gets the saved `max_minutes` budget again. `attempts`
counts the tries. While a run waits, `POST /v1/watch/run` means "try now" and returns the same job. A dry
run gets `409`. `POST /v1/watch/run/cancel` ends the wait. After a day of holds, the job finishes with
`gave_up: true` and a line in `problems`. A run does not wait if it ends because it reached its time limit,
or because the computer stayed busy until then. Instead, the next scheduled run carries on from where it
stopped. The wait ends when the server stops. For a dry run, `result` is the plan
(`{dry_run: true, roots, scope, …, files: […]}`), and nothing is embedded. For a real run, `result` is the
run's stats. Poll `GET /v1/watch/run` every second or two while `state` is `running`.

Searches come first. While a search is being answered, a running Watch pauses between batches. It stays
paused for 4 seconds after the last search, and for at most 20 seconds per pause. So someone typing a few
searches in a row isn't slowed down by it. The server writes one line per search to stderr, with its time
(`[14:02:11] search 312 ms · query 290 ms · 200`). It adds `loaded the model first` when it had to load the
model. It also writes one line each time a run starts or stops, naming the client's `User-Agent`.
