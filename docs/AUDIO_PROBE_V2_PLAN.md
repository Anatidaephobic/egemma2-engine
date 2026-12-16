# Audio Linear Probe v2 Handoff Plan (`audio_lid_probe_v2`)

> **Status update:** v2 is trained and shipped. Two things were simplified after evaluation (see [PROBE_V2_RELEASE_EVAL.md](evals/PROBE_V2_RELEASE_EVAL.md)). (1) The `music_vocals` class is shown only as generic `music` (`has_music`, `music_ratio`, `p_music`). This is because it fired just as often for songs with vocals as for the backing music alone. The class name in the `.npz` file is unchanged. (2) A plain `language_confident` flag replaced the idea of a learned abstention head (a trained part that decides when not to answer). The flag is set when the named language clears its calibrated threshold, music doesn't outweigh speech, and there are at least 2 s of speech. The abstention head was archived in [archive/trust_pilot](../archive/trust_pilot/README.md). The sections below are the original design spec. They still use the old `music_vocals` / `vocal_music_ratio` names.

This document records what testing showed about v1 (`35.5 KiB`, 3-class). It also spells out the v2 plan in exact detail: the runtime design, the sub-window pooling math, small speed-ups, and the 20-class Colab training recipe. The goal is that a future session can start right away, without looking into it all again.

---

## 1. v1 Baseline & Live Apple M1 Stress-Test Findings

### Shipped v1 Baseline
- **Artifact:** [`src/egemma2/assets/audio_lid_probe.npz`](../src/egemma2/assets/audio_lid_probe.npz) (`35.5 KiB` compressed, `36.01 KiB` raw `float32` `W_eff (3, 3072)` + `b_eff (3,)`).
- **Report:** [`docs/audio_lid_report.json`](audio_lid_report.json).
- **Classes:** `["en_speech", "other_speech", "non_speech"]`.
- **Held-out Test (`n = 912`):** **`99.67%` accuracy**, **`0.9972` Macro-F1** (`95% CI: [0.9935, 1.0000]`), **`0.9938` `en_speech` PR-AUC**, **`0.0030` 10-bin ECE**. With the `en_speech` gate at `tau = 0.750`: **`99.00%` precision / `100.00%` recall**.
- **Runtime Latency (Apple M1):**
  - Plain NumPy `(3, 3072)` linear head: **`11.1 µs` / clip**.
  - Stats pooling on the MLX Conformer output during the main pass, plus the head (`10 s`, `250 × 1536`): **`0.684 ms` / clip** (about `0.3%` extra time).
  - CPU-only silence gate (`RMS <= 0.003` / `-50 dBFS`): **`~15 µs`**. It does no GPU work and loads no model weights.

### Mixed-Audio Stress Test Results (M1 Hardware)
These cases were tested against `mlx-community/embeddinggemma-2-8bit`: music, beat and pink noise playing at once; short speech inside long music; and clips with two languages.

| Scenario | Global Pool Result | `p_en` | `p_other` | `p_non` | Behavior |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Clean EN speech | `en_speech` | `0.999` | `0.000` | `0.001` | Pass |
| EN + music/noise @ `+6 dB` SNR | `en_speech` | `0.993` | `0.003` | `0.004` | Holds up (the Conformer tunes out the background) |
| EN + music/noise @ `0 dB` SNR *(equal power)* | `en_speech` | `0.990` | `0.005` | `0.004` | Holds up |
| EN + music/noise @ `-6 dB` SNR *(music 2x louder)* | `en_speech` | `0.965` | `0.017` | `0.018` | Holds up |
| PT + music/noise @ `0 dB` / `-3 dB` SNR | `other_speech` | `0.040` / `0.002` | `0.935` / `0.988` | `0.025` / `0.010` | Holds up (no false EN) |
| **Sparse EN (`3.5 s` in `24 s` music, `15%` duty)** | **`non_speech`** | **`0.000`** | `0.000` | **`1.000`** | **Fails #1: temporal dilution (speech gets lost in the average)** |
| **Bilingual 50/50 (`6 s` EN + `6 s` PT)** | `en_speech` | `0.795` | `0.184` | `0.021` | **Fails #2: mixed scores pass the `0.75` gate** |

### Three Failure Modes to Fix in v2
1. **#1 Temporal dilution (sparse speech):** Averaging over the whole clip (a `24–30 s` window) lets `85%` `non_speech` frames fully drown out a `3.5 s` spoken phrase. The fix is to cut the Conformer tensor that is *already computed* (`25 Hz`, `(T, 1536)`) into overlapping `5.0 s` (`125`-frame) sub-windows. This finds the speech at `t = 9.9..14.9 s` with `p_en = 0.997`, and needs no extra GPU passes.
2. **#2 Bilingual / code-switched windows & left-context bleed:** Averaging over the whole clip hides the second language. It also lets mixed `EN+PT` audio pass `tau = 0.75`. On top of that, `audio_tower` uses 12-layer chunked local Conformer attention. Because of this, each language or speaker spills over by `~1.0–1.5 s` at the point where it changes.
3. **#3 Sung lyrics / vocal music (`music_vocals`):** v1 had no vocal music at all in training (`ESC-50` + synthetic instrumental waveforms). Google's Conformer keeps the shape of the voice (vocal formants). So songs with singing are easy to confuse with plain speech, unless vocal music is its own class.

---

## 2. v2 Runtime Architecture (`src/egemma2/audio_probe.py` & `engine.py`)

### 2.1 Sliding `5.0 s` Sub-Window Pooling (Fixes #1 & #2, Zero Extra GPU Passes)
`audio_tower` outputs `(B, T, 1536)` at **`25 Hz`** (`40 ms/frame`), together with a mask:
- **Important: the mask means opposite things in the two libraries:**
  - **MLX (`mlx_vlm`):** in `invalid_mask`, **`True` = padding/invalid** and `False` = valid frames.
  - **PyTorch (`transformers`):** `audio_tower(..., attention_mask=...)` expects **`True` = valid** frames.

At runtime, on `hv = audio_encodings[i, :T_valid]` (`(T_valid, 1536)`, `float32`):
1. If `T_valid <= 150` (`<= 6.0 s`), use one slice, `K = 1`: `[0 : T_valid]`.
2. If `T_valid > 150`, use `win_frames = 125` (`5.0 s`) and `hop_frames = 62` (`2.48 s`):
   - `starts = list(range(0, T_valid - win_frames + 1, hop_frames))`
   - **Tail guard:** if `starts[-1] != T_valid - win_frames`, add `T_valid - win_frames` to the list. This way the end of the clip is never cut off.
3. On each slice, compute `concat(mean(0), sqrt(var(0, ddof=0) + 1e-6))`. This gives a matrix `S_sub` of shape `(K, 3072)`.
4. Score all `K` sub-windows in one vectorized matrix multiply: `S_sub @ W_eff.T + b_eff`. This gives probabilities `P` of shape `(K, 20)`. It takes `< 0.05 ms` for `K = 12` windows on a 30 s clip.

### 2.2 Sub-Window Aggregation & Dual English Gates (`AudioProbeResult` v2)
For a 20-class model (`17` named languages + `other_speech` + `music_vocals` + `non_speech`):
- Let `LANG_IDXS = [0..17]` (`17` named languages + `other_speech`), `VOCALS_IDX = 18`, `NON_SPEECH_IDX = 19`.
- Speech share for each window:
  $$P_k(\text{speech}) = 1 - P_k(\text{non\_speech}) - P_k(\text{music\_vocals}) = \sum_{\ell \in \text{LANG\_IDXS}} P_k(\ell)$$
- Windows with speech: $S = \{k : P_k(\text{speech}) \ge 0.50\}$.
- Ratios over all $K$ sub-windows:
  - `speech_ratio = len(S) / K`
  - `vocal_music_ratio = float(np.mean(P[:, VOCALS_IDX] >= 0.50))`
- **If $S$ is empty:**
  - `label = "music_vocals"` if `P[:, VOCALS_IDX].max() >= 0.50` else `"non_speech"`.
  - `has_speech = False`, `primary_language = None`, `detected_languages = []`, `has_english_speech = False`, `is_pure_english_speech = False`.
- **If $S$ is not empty (this fixes #1: even 1 spoken sub-window in 30 s sets `has_speech = True`):**
  - Give each speech window $k \in S$ a weight. This damps the Conformer's `1.0–1.5 s` spill-over at language changes:
    $$w_k = P_k(\text{speech}) \cdot \left(\max_{\ell \in \text{LANG\_IDXS}} P_k(\ell)\right)^2$$
  - Spoken-language scores over `LANG_IDXS`, weighted toward windows with one clear language:
    $$\text{lang\_scores}[\ell] = \frac{\sum_{k \in S} w_k \, P_k(\ell)}{\sum_{k \in S} w_k}$$
  - `primary_language = CLASSES[argmax_l lang_scores[l]]`.
  - `detected_languages`: the spoken languages $\ell$, sorted, where **either**:
    - `lang_scores[l] >= 0.20`, **or**
    - $\exists k \in S$ with $P_k(\text{speech}) \ge 0.70$ and $P_k(\ell) \ge \tau_\ell$ ($\tau_\ell$ is the per-language out-of-fold (OOF) threshold stored in `class_thresholds`).
  - `is_bilingual = (len(detected_languages) >= 2)` (this fixes #2).
  - **Two separate English flags:**
    - `has_english_speech = ("en" in detected_languages)`: a broad filter, for routing personal search and transcription.
    - `is_pure_english_speech = (primary_language == "en" and not is_bilingual and lang_scores["en"] >= class_thresholds[0])`: a strict gate for audio rerankers that only handle English (e.g. `LiquidAI/d1-omni-600M-MLX-8bit`).

### 2.3 Two Remaining Runtime Micro-Optimizations
1. **Lazy MLX Graph Fusion (`< 0.02 ms` mid-pass overhead):** Keep `W_eff` (`~240 KiB`) and `b_eff` on the device as `mx.array` buffers. Do not force an early `mx.eval()` inside `get_audio_features`. Instead, compute the sub-window logits in the one `mx.eval(embeds, ...)` call that `_run_model` already makes.
2. **`"audio_only"` Loader Mode for Standalone `classify_audio` (`~582 MB` vs `857 MB`):** When `EmbeddingEngine.classify_audio()` / `egemma2 probe-audio` loads from cold and does not need text embeddings, let it skip the `TextModel` weights (`~275 MB`), instead of calling `ensure_mode("audio")`.

---

## 3. v2 20-Class Taxonomy & Colab Training Recipe

### 3.1 Class List (20 Classes)
1. **`0..16` (17 Named Spoken Languages):**
   `en`, `pt`, `es`, `fr`, `de`, `it`, `nl`, `pl`, `ru`, `uk`, `tr`, `ar`, `hi`, `zh`, `ja`, `ko`, `vi`
   - Taken from **Google FLEURS** (the official `train` / `dev` / `test` splits, where no speaker appears in more than one split) + **PolyAI MINDS-14** (8 kHz natural phone speech, for the locales it has: `en-US/GB/AU`, `pt-PT`, `es-ES`, `fr-FR`, `de-DE`, `it-IT`, `nl-NL`, `pl-PL`, `ru-RU`, `zh-CN`, `ko-KR`).
2. **`17` — `other_speech` (Open-Set Catch-All):**
   - Trained on **12 varied FLEURS spoken languages that are kept out of the named classes** (`sv_se`, `fi_fi`, `cs_cz`, `el_gr`, `he_il`, `id_id`, `th_th`, `tl_ph`, `sw_ke`, `ta_in`, `bn_in`, `fa_ir`). This way, human languages the model has never seen go to `other_speech`, and do not wrongly trigger a named class.
3. **`18` — `music_vocals` (Sung Lyrics / Vocal Music — Fixes #3):**
   - Streamed from open singing sources on HF (e.g., `renumics/gtzan-audio` / `marsyas/gtzan` vocal genres such as `pop`, `hiphop`, `rock`, `country`, `reggae`, `blues`, `disco` + singing datasets with fallback probes). Each artist/track is hashed, so it always lands in the same one of `train` / `val` / `test`.
4. **`19` — `non_speech` (Instrumental Music, Ambient, SFX, Non-Verbal Human Sounds):**
   - `ashraq/esc50` (official folds 1–3 for train, fold 4 for val, fold 5 for test), music with no vocals (`classical`/`jazz` or instrumental parts), and synthetic chords, pulses and filtered colored noise.

### 3.2 Window-Matched & Mixed-SNR Training Augmentations (Train Split Only!)
- **Short sub-window matching (`50%` of train clips):** Randomly crop clips to `2.0–5.5 s` (`Uniform`). This makes the linear probe's `std` statistics match the `5.0 s` runtime sub-windows. Otherwise it would overfit to the frame counts of `10–12 s` clips.
- **Mixed-SNR augmentation (`30%` of spoken train clips):** Mix train speech with randomly picked train `non_speech` backgrounds (ESC-50 / instrumental / synth) at `SNR ~ Uniform(-3 dB, +15 dB)`. Keep the train backgrounds fully apart from `val`/`test`, so that no data leaks between splits.

### 3.3 Artifact Format (`audio_lid_probe_v2.npz`)
- `format_version`: `"2"` (`U`)
- `W_eff`: `float32 (20, 3072)` (`StandardScaler` and OOF temperature `T` already folded in) -> `~240 KiB` raw / `~175 KiB` compressed `.npz`
- `b_eff`: `float32 (20,)`
- `classes`: `U[20]` (`["en", "pt", ..., "vi", "other_speech", "music_vocals", "non_speech"]`)
- `class_thresholds`: `float32 (20,)` (a high-precision OOF threshold $\tau_c$ for each class, aiming for `>= 98%` precision, clipped to `[0.65, 0.95]`)
- `window_seconds`: `float32` (`5.0`), `hop_seconds`: `float32` (`2.5`)
- `metadata_json`: a JSON summary of the CV results, temperature, bootstrap 95% CIs, ECE, per-class F1, how well vocal music is told apart, and short-window slice metrics.

---

## 4. Critical Colab Operational Guardrails (Lessons Learned in v1)
1. **Turn off HF's hidden vault lookup before you import or call `datasets`:** Always set `os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"` and `huggingface_hub.utils._auth.get_token = lambda *a, **kw: None`. If you don't, the Colab CLI hangs ~10 s on each HF call while it waits for the browser's secret vault.
2. **NEVER use `load_dataset("google/fleurs", ..., streaming=True)` on Colab's 13.6 GB VM:** Its Parquet conversion uses `~5.7 GB` for each PyArrow row group. This gets the process killed with `SIGKILL` (`Kernel restarting`). Instead, stream the `tarfile` directly over HTTP (`r|gz`) from `https://huggingface.co/datasets/google/fleurs/resolve/main/data/{cfg}/audio/{train,dev,test}.tar.gz`, as done in [`scripts/colab_train_audio_probe_v2.py`](../scripts/colab_train_audio_probe_v2.py).
3. **Call `pyarrow.default_memory_pool().release_unused()`** after any stream that reads Parquet (`minds14`, `esc50`, `gtzan`).
4. **Always pass `--timeout 0`** to `colab exec` (by default it gives up after 30 s with no output). **Always run `colab stop -s <name>`** right after you download the artifacts.
5. **Keep the PyTorch ↔ MLX parity check:** If runtime dependencies change, make an `mlx_parity_ref.npz` locally and upload it. Check that `cosine >= 0.9999` before you start feature extraction.
