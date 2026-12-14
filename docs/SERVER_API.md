# egemma2 server API (for Raycast and other local clients)

`egemma2 serve` runs a small HTTP server for thin clients such as a Raycast extension. It answers on
`http://127.0.0.1:8174` by default. API version: `"1"` (reported by `GET /health` as `api_version`).

```
egemma2 serve [--host 127.0.0.1] [--port 8174] [--db PATH] [--state-dir PATH] [--watch-config PATH]
```

- `--db` is the v0.2 index the search and Watch routes use (default `~/.local/share/egemma2/index_v2.db`).
- `--watch-config` is the saved Watch settings file (default `~/.local/share/egemma2/watch_config.json`,
  or `EGEMMA2_WATCH_CONFIG`).

## Local only

- The server binds to loopback by default. Binding elsewhere prints a warning.
- On a loopback bind, every request must carry `Host: 127.0.0.1`, `localhost` or `[::1]` (any port), or it
  gets `403`. This blocks DNS-rebinding pages.
- Any request with an `Origin` header gets `403`, so a web page in a browser can't call the API. Raycast
  and other native clients don't send `Origin`.
- `/v1/thumbnail` only serves files that are already in the index.

Errors use FastAPI's shape: `{"detail": "message"}` (validation errors: `{"detail": [...]}` with `422`).

## Model routes (unchanged)

| Route | What it does |
| --- | --- |
| `GET /health` | `{status, model, backend, loaded, idle_unload_seconds, api_version, db_path}` |
| `GET /v1/models` | OpenAI-style model list. |
| `POST /v1/unload` | Unloads the model now. |
| `POST /v1/embeddings`, `/v1/embeddings/multimodal`, `/v1/audio/probe`, `/v1/text/probe` | As before. |

## Search Files and Search Images

### `POST /v1/search`

Request (all fields optional except that a `query`, `image`, `audio` or `video` must be given):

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

- `scope`: `personal` (default), `code` or `all`.
- `modalities`: chunk buckets `text`, `image`, `audio`, `video`, `composite_vision`, `folder_gist`.
- `formats`: file kinds (`image`, `video`, `pdf`, `html`, `doc`, `code`, `audio`, `ts`) or extensions.
- `top_k`: 0 to 100. `min_z`: semantic cut-off; `0` turns it off, `null` uses the default.
- `with_thumbnail_only`: keep only hits that have a picture. Search Images sends this with the visual
  modalities above.
- Media queries (`image`/`audio`/`video`) take a local path or URL.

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
apply to the file. `409` means the index was built with another model than the one the server runs.

### `POST /v1/search/similar` (Find Similar)

```json
{"path": "/Users/me/Pictures/a.jpg", "chunk_index": 0, "modalities": null, "scope": "all",
 "top_k": 10, "include_same_file": false, "with_thumbnail_only": false}
```

Uses the stored vector of that chunk (no model load). Same response as `/v1/search` with `query: null`.
`404` for an unknown chunk, `409` if the chunk has no vector.

### `GET /v1/context?path=…&chunk_index=…&window=2`

Neighbouring chunks for a hit's detail view:
`{path, chunk_index, window, found, scope, kind, contexts, chunks: [{chunk_index, centering_bucket, loc_start, loc_end, preview, metadata}]}`.

### Folder notes

| Route | Body / query | Response |
| --- | --- | --- |
| `GET /v1/contexts` | | `{contexts: [{path_prefix, description}]}` |
| `PUT /v1/contexts` | `{path, description}` (absolute path) | `{path_prefix, description}` |
| `DELETE /v1/contexts?path=…` | | `{removed}`, `404` if none |

### `GET /v1/thumbnail?path=…&chunk_index=0&size=256`

Returns `image/jpeg`, at most `size` pixels on the long side (32 to 1024). Photos (HEIC, HEIF and AVIF included) are resized and turned upright; video hits
show the frame at the chunk's start time; PDF page hits render that page. `404` when the file isn't
indexed, is gone, or has no picture; `415` when the picture can't be made on this system. Results are
cached by path, size and modification time.

## Watch Status, Manage Watch and the widget

### Saved Watch settings

`GET /v1/watch/config` → `{path, saved, config, rules}`. `saved` is `false` until something is saved; then
`config` holds the defaults (the Documents folder).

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

- `folders`: at least one absolute path. `allow`/`deny`: absolute paths; the most specific rule wins and a
  tie goes to deny. A path can't be in both.
- `include`: `system`, `apps`. `scope`: `personal` or `code`.
- `max_minutes`: the time budget for one run, busy-CPU waits included. `0` means no cap: the run goes until
  the work is done and waits out busy-CPU pauses, however long. Battery, Low Power and heat still stop any
  run at once.
- `priority`: `low` (default) or `normal`. At `low`, each run lowers its own process priority, so your apps
  always get the processor and disk first and Watch takes what's left. It keeps going, more slowly, while
  you're busy, instead of pausing. At `normal` it runs at normal priority and pauses while other programs use
  most of the CPU (90% on 8 or more cores). Battery, Low Power and heat stop it either way.
- `catch_up`: `overnight` (default), `idle` or `off`: what the hourly catch-up job does while a first index
  still has a backlog. `overnight` runs during `overnight_hours` (local hours `[start, end)`, default
  `[1, 7]`, may wrap past midnight) at normal priority, keeping the computer awake while it runs. `idle`
  runs up to 55 minutes at low priority once the computer has been idle for 15 minutes. `off` adds no runs.
- Unknown keys or bad values get `400` with a readable `detail`.

Response is the same as `GET`. `rules` lists each allow/deny entry with `status`: `applies`,
`outside_roots` or `missing`. `DELETE /v1/watch/config` removes the file.

The CLI reads the same file: `egemma2 watch --config` (or `--config PATH`). Folders given on the command
line replace the saved ones; other flags add to them. `egemma2 watch --setup --config` installs a scheduled
job that reads the file at each run, so later edits from Raycast take effect without setting up again.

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

Each folder's `reaches` lists the `--include` categories it runs into by where it is: a whole drive or
`/` reaches both, `/Applications` or `Program Files` reaches `apps`, `/System` or `C:\Windows` reaches
`system`, and an ordinary folder reaches none. `left_out` counts what the newest run or finished preview
skipped per category (`system`: system trees; `apps`: app trees and app bundles found inside your folders),
so an app can offer those switches only where they apply.

`last_run` is the report every real Watch run writes next to the index (`<db>.watch-report.json`), from the
CLI, the scheduled job or the server: `{state, trigger, started_at, finished_at, duration_seconds, roots,
scope, db_path, config_path, max_minutes, stats, error, files_indexed, files_indexed_at_start,
files_per_minute, catch_up, priority, version}`. `state` is `running`, `finished`, `failed`, `cancelled` or
`interrupted` (a run that never finished). `trigger` is `server` for runs started through the API,
`catch_up` for catch-up runs and `cli` for everything else, scheduled runs included (a launcher can set
`EGEMMA2_WATCH_TRIGGER` to label its runs). `catch_up` says why a catch-up run ran ("catching up
overnight") and `priority` how the run was scheduled ("low priority (macOS background)"). A catch-up run
that had nothing to do writes no report.

### `GET /v1/watch/summary` (widget)

Small and cheap, for a widget that refreshes every 10 seconds or more:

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

`catch_up` shows how far a first index has to go: `backlog` is true while a watched folder hasn't finished
its first pass (`still_finding_files`, with `folders_waiting` still to look through) or found files wait to be
indexed (`files_waiting`). `files_per_minute` is the speed of the last run that added at least 20 files in a
minute or more, and `estimate_minutes` is the indexing time left at that speed; it is `null` until every file
has been found, since the total isn't known yet. `/v1/watch/status` has the same `catch_up` object.

`state` is `running`, `waiting`, `idle` or `never_run`. `waiting` means a run started here was paused by a
safety hold and will try again by itself; then the `waiting` object is
`{"reason": "the computer is on battery", "resume_at": "…", "attempts": 2}` and `problems` says the same in a
sentence. Otherwise `waiting` is `null`. A file Watch can't read (a corrupt photo, say) doesn't stop the
run: it is set aside until it changes, counted in `files_quarantined`, named in `quarantined_files` (up to 50)
and mentioned in `problems`.

Sound needs ffmpeg. When it isn't installed, `missing_audio_tools` names what's missing and the sound in
`audio_waiting_files` audio and video files waits: those files are not set aside, video pictures are still
indexed, and the first run after ffmpeg is installed picks the sound up. Video files with no picture track
(sound-only `.mp4`, say) are indexed as audio.

Photos are read upright (EXIF rotation), and photos over 40 megapixels are read at 4096 pixels on the long side;
over 400 megapixels they are set aside. Text files are read in UTF-8, UTF-16 or Windows-1252 (Latin-1), and only
their first 8 MB are indexed.

### Run Now and Dry Run

- `POST /v1/watch/run` with `{"dry_run": false}` → `202 {job}`. The server unloads its own model first and
  starts `egemma2 watch --json` as a separate process with the saved settings, the same index and the
  model the index was built with. `409` if a run is already going (from the server, or a real run from
  anywhere else).
- `GET /v1/watch/run` → `{job}` or `{job: null}`.
- `POST /v1/watch/run/cancel` → stops the server's run, or the wait before its next try; `404` if none. The
  run is asked to stop and, if it is still going 5 seconds later, ended outright. Progress so far stays saved.

`job`: `{id, dry_run, state, started_at, finished_at, exit_code, result, error, stderr_tail, attempts,
will_resume, resume_at, waiting_reason, gave_up}`, with `state` `running`, `waiting`, `finished`, `failed` or
`cancelled`.

A real run that a safety hold stops (on battery, Low Power Mode, too hot, or another Watch run using the index)
doesn't end there. The job goes to `waiting`, with `will_resume: true`, the plain reason in `waiting_reason`
and the next try in `resume_at`, and tries again after 1, 2, 5 and 10 minutes, then every 30 minutes. Each try
checks the holds before loading anything, so a try while the hold lasts ends at once, and each try gets the
saved `max_minutes` budget again. `attempts` counts the tries. While a run waits, `POST /v1/watch/run` means
"try now" and returns the same job, a dry run gets `409`, and `POST /v1/watch/run/cancel` ends the wait. After a
day of holds the job finishes with `gave_up: true` and a line in `problems`. A run that ends because it reached
its time cap, or because the computer stayed busy until then, does not wait: the next scheduled run picks up
where it left off. The wait ends when the server stops. For a dry run, `result` is the plan
(`{dry_run: true, roots, scope, …, files: […]}`) and nothing is embedded. For a real run, `result` is the
run's stats. Poll `GET /v1/watch/run` every second or two while `state` is `running`.

Searches go first. A running Watch pauses between batches while a search is being answered and for 4 seconds
after the last one (at most 20 seconds per pause), so someone typing a few searches in a row isn't slowed by it.
The server writes one line per search to stderr with its time (`[14:02:11] search 312 ms · query 290 ms · 200`,
plus `loaded the model first` when it had to), and one line per start or stop of a run naming the client's
`User-Agent`.
