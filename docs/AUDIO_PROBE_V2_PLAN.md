# Audio Linear Probe v2 Handoff Plan (`audio_lid_probe_v2`)

> **Status update:** v2 is trained and shipped. Two simplifications were made after evaluation (see [PROBE_V2_RELEASE_EVAL.md](evals/PROBE_V2_RELEASE_EVAL.md)): (1) the `music_vocals` class is exposed only as generic `music` (`has_music`, `music_ratio`, `p_music`), since it fired equally for vocal mixes and accompaniment alone; the `.npz` class name is unchanged. (2) A plain `language_confident` flag (named language clears its calibrated threshold, music doesn't outweigh speech, at least 2 s of speech) replaced the idea of a learned abstention head, which was archived in [archive/trust_pilot](../archive/trust_pilot/README.md). The sections below are the original design spec and still use the old `music_vocals` / `vocal_music_ratio` names.

This document captures the empirical findings from v1 (`35.5 KiB`, 3-class) and specifies the exact runtime architecture, sub-window pooling math, micro-optimizations, and 20-class Colab training recipe for v2 so a future session can execute immediately without re-investigating.

---

## 1. v1 Baseline & Live Apple M1 Stress-Test Findings

### Shipped v1 Baseline
- **Artifact:** [`src/egemma2/assets/audio_lid_probe.npz`](../src/egemma2/assets/audio_lid_probe.npz) (`35.5 KiB` compressed, `36.01 KiB` raw `float32` `W_eff (3, 3072)` + `b_eff (3,)`).
- **Report:** [`docs/audio_lid_report.json`](audio_lid_report.json).
- **Classes:** `["en_speech", "other_speech", "non_speech"]`.
- **Held-out Test (`n = 912`):** **`99.67%` accuracy**, **`0.9972` Macro-F1** (`95% CI: [0.9935, 1.0000]`), **`0.9938` `en_speech` PR-AUC**, **`0.0030` 10-bin ECE**, gated `en_speech` @ `tau = 0.750` -> **`99.00%` precision / `100.00%` recall**.
- **Runtime Latency (Apple M1):**
  - Pure NumPy `(3, 3072)` linear head: **`11.1 µs` / clip**.
  - Mid-pass MLX Conformer stats pool + head (`10 s`, `250 × 1536`): **`0.684 ms` / clip** (~`0.3%` overhead).
  - Pure-CPU silence gate (`RMS <= 0.003` / `-50 dBFS`): **`~15 µs`**, zero GPU work, zero model weight load.

### Mixed-Audio Stress Test Results (M1 Hardware)
Tested simultaneous music+beat+pink-noise beds, sparse speech in long music, and bilingual clips against `mlx-community/embeddinggemma-2-8bit`:

| Scenario | Global Pool Result | `p_en` | `p_other` | `p_non` | Behavior |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Clean EN speech | `en_speech` | `0.999` | `0.000` | `0.001` | Pass |
| EN + music/noise @ `+6 dB` SNR | `en_speech` | `0.993` | `0.003` | `0.004` | Resilient (Conformer suppresses bed) |
| EN + music/noise @ `0 dB` SNR *(equal power)* | `en_speech` | `0.990` | `0.005` | `0.004` | Resilient |
| EN + music/noise @ `-6 dB` SNR *(music 2x louder)* | `en_speech` | `0.965` | `0.017` | `0.018` | Resilient |
| PT + music/noise @ `0 dB` / `-3 dB` SNR | `other_speech` | `0.040` / `0.002` | `0.935` / `0.988` | `0.025` / `0.010` | Resilient (no false EN) |
| **Sparse EN (`3.5 s` in `24 s` music, `15%` duty)** | **`non_speech`** | **`0.000`** | `0.000` | **`1.000`** | **Fails #1: temporal dilution** |
| **Bilingual 50/50 (`6 s` EN + `6 s` PT)** | `en_speech` | `0.795` | `0.184` | `0.021` | **Fails #2: blended scores pass `0.75` gate** |

### Three Failure Modes to Fix in v2
1. **#1 Temporal dilution (sparse speech):** Global clip-wide averaging over a `24–30 s` window lets `85%` `non_speech` frames completely drown out a `3.5 s` spoken phrase. Slicing the *already-computed* `25 Hz` `(T, 1536)` Conformer tensor into overlapping `5.0 s` (`125`-frame) sub-windows recovers `t = 9.9..14.9 s` at `p_en = 0.997` with zero extra GPU passes.
2. **#2 Bilingual / code-switched windows & left-context bleed:** Clip-wide averaging hides the second language and lets mixed `EN+PT` pass `tau = 0.75`. In addition, `audio_tower`'s 12-layer chunked local Conformer attention bleeds `~1.0–1.5 s` across language/speaker transitions.
3. **#3 Sung lyrics / vocal music (`music_vocals`):** v1 had zero vocal music in training (`ESC-50` + synthetic instrumental waveforms). Google's Conformer preserves vocal formants, so songs with singing are ambiguous with pure speech unless vocal music is represented explicitly.

---

## 2. v2 Runtime Architecture (`src/egemma2/audio_probe.py` & `engine.py`)

### 2.1 Sliding `5.0 s` Sub-Window Pooling (Fixes #1 & #2, Zero Extra GPU Passes)
`audio_tower` emits `(B, T, 1536)` at **`25 Hz`** (`40 ms/frame`) alongside a mask:
- **Critical Mask Sign Convention:**
  - **MLX (`mlx_vlm`):** `invalid_mask` uses **`True` = padding/invalid**, `False` = valid frames.
  - **PyTorch (`transformers`):** `audio_tower(..., attention_mask=...)` expects **`True` = valid** frames.

At runtime on `hv = audio_encodings[i, :T_valid]` (`(T_valid, 1536)`, `float32`):
1. If `T_valid <= 150` (`<= 6.0 s`), form `K = 1` slice `[0 : T_valid]`.
2. If `T_valid > 150`, use `win_frames = 125` (`5.0 s`) and `hop_frames = 62` (`2.48 s`):
   - `starts = list(range(0, T_valid - win_frames + 1, hop_frames))`
   - **Tail guard:** if `starts[-1] != T_valid - win_frames`, append `T_valid - win_frames` so the end of the clip is never truncated.
3. Compute `concat(mean(0), sqrt(var(0, ddof=0) + 1e-6))` on each slice -> matrix `S_sub` of shape `(K, 3072)`.
4. Evaluate all `K` sub-windows in one vectorized matmul: `S_sub @ W_eff.T + b_eff` -> probabilities `P` of shape `(K, 20)` (`< 0.05 ms` for `K = 12` windows on a 30 s clip).

### 2.2 Sub-Window Aggregation & Dual English Gates (`AudioProbeResult` v2)
For a 20-class model (`17` named languages + `other_speech` + `music_vocals` + `non_speech`):
- Let `LANG_IDXS = [0..17]` (`17` named languages + `other_speech`), `VOCALS_IDX = 18`, `NON_SPEECH_IDX = 19`.
- Per-window speech mass:
  $$P_k(\text{speech}) = 1 - P_k(\text{non\_speech}) - P_k(\text{music\_vocals}) = \sum_{\ell \in \text{LANG\_IDXS}} P_k(\ell)$$
- Speech-active windows: $S = \{k : P_k(\text{speech}) \ge 0.50\}$.
- Ratios across all $K$ sub-windows:
  - `speech_ratio = len(S) / K`
  - `vocal_music_ratio = float(np.mean(P[:, VOCALS_IDX] >= 0.50))`
- **If $S$ is empty:**
  - `label = "music_vocals"` if `P[:, VOCALS_IDX].max() >= 0.50` else `"non_speech"`.
  - `has_speech = False`, `primary_language = None`, `detected_languages = []`, `has_english_speech = False`, `is_pure_english_speech = False`.
- **If $S$ is non-empty (fixes #1 — even 1 spoken sub-window in 30 s sets `has_speech = True`):**
  - Weight each speech window $k \in S$ to suppress Conformer `1.0–1.5 s` boundary bleed on transitions:
    $$w_k = P_k(\text{speech}) \cdot \left(\max_{\ell \in \text{LANG\_IDXS}} P_k(\ell)\right)^2$$
  - Purity-weighted spoken distribution over `LANG_IDXS`:
    $$\text{lang\_scores}[\ell] = \frac{\sum_{k \in S} w_k \, P_k(\ell)}{\sum_{k \in S} w_k}$$
  - `primary_language = CLASSES[argmax_l lang_scores[l]]`.
  - `detected_languages`: sorted spoken languages $\ell$ where **either**:
    - `lang_scores[l] >= 0.20`, **or**
    - $\exists k \in S$ with $P_k(\text{speech}) \ge 0.70$ and $P_k(\ell) \ge \tau_\ell$ (per-language OOF threshold stored in `class_thresholds`).
  - `is_bilingual = (len(detected_languages) >= 2)` (fixes #2!).
  - **Two distinct English booleans:**
    - `has_english_speech = ("en" in detected_languages)` — inclusive filter for personal search/transcription routing.
    - `is_pure_english_speech = (primary_language == "en" and not is_bilingual and lang_scores["en"] >= class_thresholds[0])` — strict gate for English-only audio rerankers (e.g. `LiquidAI/d1-omni-600M-MLX-8bit`).

### 2.3 Two Remaining Runtime Micro-Optimizations
1. **Lazy MLX Graph Fusion (`< 0.02 ms` mid-pass overhead):** Store `W_eff` (`~240 KiB`) and `b_eff` as `mx.array` buffers on device instead of forcing an early `mx.eval()` inside `get_audio_features`. Defer evaluation of sub-window logits to `_run_model`'s single existing `mx.eval(embeds, ...)` call.
2. **`"audio_only"` Loader Mode for Standalone `classify_audio` (`~582 MB` vs `857 MB`):** When `EmbeddingEngine.classify_audio()` / `egemma2 probe-audio` loads cold without needing text embeddings, allow skipping `TextModel` weights (`~275 MB`) rather than calling `ensure_mode("audio")`.

---

## 3. v2 20-Class Taxonomy & Colab Training Recipe

### 3.1 Class List (20 Classes)
1. **`0..16` (17 Named Spoken Languages):**
   `en`, `pt`, `es`, `fr`, `de`, `it`, `nl`, `pl`, `ru`, `uk`, `tr`, `ar`, `hi`, `zh`, `ja`, `ko`, `vi`
   - Sourced from **Google FLEURS** (official speaker-disjoint `train` / `dev` / `test`) + **PolyAI MINDS-14** (8 kHz spontaneous phone speech where locale exists: `en-US/GB/AU`, `pt-PT`, `es-ES`, `fr-FR`, `de-DE`, `it-IT`, `nl-NL`, `pl-PL`, `ru-RU`, `zh-CN`, `ko-KR`).
2. **`17` — `other_speech` (Open-Set Catch-All):**
   - Trained on **12 diverse held-out FLEURS spoken languages** (`sv_se`, `fi_fi`, `cs_cz`, `el_gr`, `he_il`, `id_id`, `th_th`, `tl_ph`, `sw_ke`, `ta_in`, `bn_in`, `fa_ir`) so unseen human languages route safely to `other_speech` rather than false-triggering a named class.
3. **`18` — `music_vocals` (Sung Lyrics / Vocal Music — Fixes #3):**
   - Streamed from open vocal-singing HF sources (e.g., `renumics/gtzan-audio` / `marsyas/gtzan` vocal genres such as `pop`, `hiphop`, `rock`, `country`, `reggae`, `blues`, `disco` + singing corpora with fallback probes), artist/track-hashed deterministically across `train` / `val` / `test`.
4. **`19` — `non_speech` (Instrumental Music, Ambient, SFX, Non-Verbal Human Sounds):**
   - `ashraq/esc50` (official folds 1–3 train, fold 4 val, fold 5 test), purely instrumental music (`classical`/`jazz` or instrumental segments), and synthetic chords/pulses/filtered colored noise.

### 3.2 Window-Matched & Mixed-SNR Training Augmentations (Train Split Only!)
- **Short sub-window matching (`50%` of train clips):** Randomly crop to `2.0–5.5 s` (`Uniform`) so the linear probe's `std` statistics match the `5.0 s` runtime sub-windows instead of overfitting to `10–12 s` frame counts.
- **Mixed-SNR augmentation (`30%` of spoken train clips):** Mix train speech waveforms with randomly sampled train `non_speech` (ESC-50 / instrumental / synth) beds at `SNR ~ Uniform(-3 dB, +15 dB)`. Strictly isolate train beds from `val`/`test` to guarantee zero data leakage.

### 3.3 Artifact Format (`audio_lid_probe_v2.npz`)
- `format_version`: `"2"` (`U`)
- `W_eff`: `float32 (20, 3072)` (`StandardScaler` + OOF temperature `T` pre-folded) -> `~240 KiB` raw / `~175 KiB` compressed `.npz`
- `b_eff`: `float32 (20,)`
- `classes`: `U[20]` (`["en", "pt", ..., "vi", "other_speech", "music_vocals", "non_speech"]`)
- `class_thresholds`: `float32 (20,)` (per-class OOF high-precision threshold $\tau_c$ targeting `>= 98%` precision, clipped to `[0.65, 0.95]`)
- `window_seconds`: `float32` (`5.0`), `hop_seconds`: `float32` (`2.5`)
- `metadata_json`: JSON summary of CVs, temperature, bootstrap 95% CIs, ECE, per-class F1, vocal-music separation, and short-window slice metrics.

---

## 4. Critical Colab Operational Guardrails (Lessons Learned in v1)
1. **Disable HF implicit vault lookup before importing/calling `datasets`:** Always set `os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"` and `huggingface_hub.utils._auth.get_token = lambda *a, **kw: None`; otherwise Colab CLI hangs ~10 s per HF call waiting on the browser UI secret vault.
2. **NEVER use `load_dataset("google/fleurs", ..., streaming=True)` on Colab's 13.6 GB VM:** Its Parquet conversion allocates `~5.7 GB` per PyArrow row group and triggers `SIGKILL` (`Kernel restarting`). Use direct HTTP `tarfile` streaming (`r|gz`) from `https://huggingface.co/datasets/google/fleurs/resolve/main/data/{cfg}/audio/{train,dev,test}.tar.gz` as implemented in [`scripts/colab_train_audio_probe_v2.py`](../scripts/colab_train_audio_probe_v2.py).
3. **Call `pyarrow.default_memory_pool().release_unused()`** after any Parquet-backed stream (`minds14`, `esc50`, `gtzan`).
4. **Always pass `--timeout 0`** to `colab exec` (default is 30 s silence timeout) and **always run `colab stop -s <name>`** immediately after downloading artifacts.
5. **Maintain PyTorch ↔ MLX parity check:** Upload an `mlx_parity_ref.npz` generated locally if runtime dependencies change, and verify `cosine >= 0.9999` before launching feature extraction.
