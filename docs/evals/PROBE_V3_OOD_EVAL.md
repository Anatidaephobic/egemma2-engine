# Audio LID probe v3: out-of-distribution (OOD) voice evaluation

**Tested probes (frozen weights, Apple Silicon MLX `mlx-community/embeddinggemma-2-8bit` rev `7505ef2f8ddef45efef6d060865f27989b3c9cec`):**
- **v3 (`audio_lid_probe_v3.npz`):** SHA-256 `cb459891f2f7da3bcb5bccb992f9995f65d0eb9df8667510fb285a57853c554b`
- **v2 (`audio_lid_probe_v2.npz`):** SHA-256 `f6998eb2e90f7e56dd54bba21bf523e6aab32f7c0171453675f6458ed45a6cc7`
- **Results JSON:** [`docs/evals/v3/audio_probe_v3_ood.json`](v3/audio_probe_v3_ood.json) · **Runner:** [`scripts/eval_probe_ood.py`](../../scripts/eval_probe_ood.py)
- **Peak MLX memory across all suites (including 25-minute recordings):** `1305.07 MB` (`769.55 s` total time for both probes together)

---

## Summary Takeaways

- **Retraining with balanced classes and permissively licensed accented English closed the `EDACC` accent gap, with no growth in model size:** On 60 fully unseen `edinburghcstr/edacc` clips covering 15 L1 English accents, v3 rose from `63.3%` (v3.0, before balancing) to **`88.3%` (`93.3%` detected recall vs v2's `90.0%`)**. It reached **`100.0%` (`33/33`) `language_confident` precision** at `71.7%` `≥ 2 s` coverage. That coverage ties v2, and the precision is higher than v2's `97.0%`.
- **Holds up well under noise, distant microphones, lossy audio channels, and conversation:** `Earnings-22` (`100%`, `40/40`), `Multilingual LibriSpeech` (`93.3%` across `pt`/`es`/`fr`/`de`), `AMI` far-field meetings (`92.5%` vs v2's `90.0%`), `URGENT-2024` noisy speech (**`96.7%`** accuracy, **`100.0%` `57/57`** `language_confident` precision), `12 kbps` WhatsApp Opus (**`100.0%` `24/24`**), and `+3 dB` colored noise with echo (**`87.5%`** vs v2's `83.3%`, **`100.0%`** vs `90.5%` precision).
- **Long-form stability:** Across **5 full-length TED-LIUM talks** (up to `25.1` min), `classify_long_audio` with silence-trimmed `30 s` chunks reached **`100%` (`159/159`) chunk consistency**, with `all language_confident = True`. It also cleanly found both languages in bilingual recordings several minutes long, built by joining clips. Simply keeping the first `30 s` missed the second language there.
- **Remaining OOD failure mode:** Very heavy Kenyan English (`1/4` primary `en`; the rest unsure, `nl`, or `non_speech`) and utterances under 1.5 s are still uncertain by nature. `language_confident` safely holds back on these (`100.0%` precision across all confident `EDACC` and `URGENT-2024` predictions).

---

## Suite A: Heavy Accents & Conversational Speech (`n = 160` clips)

| Corpus | `n` | v3 Primary Acc | v3 `lang_conf` Cov / Prec | v2 Primary Acc | v2 `lang_conf` Cov / Prec | Notes |
|---|---:|---:|---:|---:|---:|---|
| `edinburghcstr/edacc` (`test`, 15 accents) | 60 | **`88.3%`** (`93.3%` det) | `55.0%` / **`100.0%`** (`33/33`) | `88.3%` (`90.0%` det) | `55.0%` / `97.0%` | `46` clips ≥ 2 s: v3 `89.1%` acc, `71.7%` cov, `100.0%` prec |
| `earnings22/test` (corporate calls, `en`) | 40 | **`100.0%`** | **`100.0%`** / **`100.0%`** | `100.0%` | `100.0%` / `100.0%` | 100% accuracy, coverage, and precision |
| `multilingual_librispeech` (`pt`/`es`/`fr`/`de`) | 60 | **`93.3%`** (`96.7%` det) | `98.3%` / `94.9%` | `93.3%` (`96.7%` det) | `98.3%` / `94.9%` | `pt` `15/15`, `fr` `15/15`, `es` `13/15` (`2` → `it`), `de` `13/15` (`2` → `en`) |

### `EDACC` per-accent breakdown (`n = 60`)

| Accent | `n` | v3 Acc | v3 Conf Cov (Prec) | v2 Acc | v2 Conf Cov |
|---|---:|---:|---:|---:|---:|
| Chinese | 4 | `100%` | `25%` (`100%`) | `100%` | `50%` |
| French | 2 | `100%` | `100%` (`100%`) | `100%` | `100%` |
| Ghanaian English | 3 | **`100%`** | `67%` (`100%`) | `67%` | `67%` |
| Indian English | 5 | `80%` | `20%` (`100%`) | `100%` | `40%` |
| Israeli | 4 | `100%` | **`75%`** (`100%`) | `100%` | `25%` |
| Italian | 4 | `75%` | `50%` (`100%`) | `75%` | `50%` |
| Jamaican English | 4 | `100%` | `100%` (`100%`) | `100%` | `100%` |
| Kenyan English | 4 | `25%` | `0%` (`n/a`) | `50%` | `0%` |
| Mainstream US English | 4 | `75%` | `75%` (`100%`) | `75%` | `75%` |
| Nigerian English | 4 | `75%` | `0%` (`n/a`) | `75%` | `0%` |
| Romanian | 4 | `100%` | `100%` (`100%`) | `100%` | `100%` |
| Scottish English | 4 | `100%` | **`75%`** (`100%`) | `100%` | `50%` |
| Southern British English | 4 | `100%` | `25%` (`100%`) | `100%` | `50%` |
| Spanish | 4 | **`100%`** | **`75%`** (`100%`) | `75%` | `50%` |
| Vietnamese | 6 | `100%` | `67%` (`100%`) | `100%` | `83%` |

---

## Suite B: Noise, Far-Field Reverb, & WhatsApp/Phone Channel Stress

### Real noisy & far-field corpora (`URGENT-2024`, `AMI`)

| Corpus / Slice | `n` | v3 Primary Acc | v3 `lang_conf` Cov / Prec | v2 Primary Acc | v2 `lang_conf` Cov / Prec |
|---|---:|---:|---:|---:|---|
| `urgent2024/test` (all SNR buckets) | 60 | **`96.7%`** | `95.0%` / **`100.0%`** (`57/57`) | `96.7%` | `95.0%` / `98.3%` (`56/57`) |
| — `snr_db < 5 dB` | 20 | `90.0%` | `85.0%` / **`100.0%`** | `90.0%` | `90.0%` / `94.4%` |
| — `5 ≤ snr_db < 15 dB` | 20 | **`100.0%`** | `100.0%` / **`100.0%`** | `100.0%` | `95.0%` / `100.0%` |
| — `snr_db ≥ 15 dB` | 20 | **`100.0%`** | `100.0%` / **`100.0%`** | `100.0%` | `100.0%` / `100.0%` |
| `ami/test` (far-field meetings) | 40 | **`92.5%`** | `92.5%` / **`97.3%`** | `90.0%` | `92.5%` / `97.3%` |

### Controlled `ffmpeg` codec & channel stress (`24` OOD clips: `8 en`, `4 pt`, `4 es`, `4 fr`, `4 de`)

| Channel Condition | v3 Primary Acc | v3 `lang_conf` Cov / Prec | v2 Primary Acc | v2 `lang_conf` Cov / Prec | Notes |
|---|---:|---:|---:|---:|---|
| `clean_ref` (16 kHz PCM) | **`100.0%`** (`24/24`) | `100.0%` / **`100.0%`** | `100.0%` (`24/24`) | `95.8%` / `100.0%` | Baseline |
| `whatsapp_opus_12k` (`12 kbps` VoIP Opus) | **`100.0%`** (`24/24`) | **`100.0%`** / **`100.0%`** | `100.0%` (`24/24`) | `95.8%` / `100.0%` | No drop in any of the 5 languages |
| `phone_8k_narrowband` (`300–3400 Hz`, `8k` Opus) | `95.8%` (`23/24`) | `91.7%` / **`100.0%`** | `100.0%` (`24/24`) | `95.8%` / `100.0%` | `detected_recall = 100%`; `pt`/`es`/`fr`/`de` all `4/4`; 1 `en` clip → `nl` (`language_confident=False`) |
| `reverb_noise_3dB` (echo + `+3 dB` colored noise) | **`87.5%`** (`21/24`) | `83.3%` / **`100.0%`** | `83.3%` (`20/24`) | `87.5%` / `90.5%` | v3 beat v2 under strong room echo + noise |

---

## Suite C: Minutes-Long Recordings (Silence-Trimmed 30 s Chunking vs Naive 30 s Head Truncation)

### Full-length `distil-whisper/tedlium-long-form` talks (`5` talks, `~78.2` min total)

| Recording | Duration | Trimmed Active | Chunks (≤ 30 s) | v3 Chunk `en` Consistency | v3 Long Result (`p_en`) | v2 Long Result (`p_en`) |
|---|---:|---:|---:|---:|---|---|
| `AimeeMullins` | `20.8 m` (`1249.0 s`) | `1237.0 s` | `42` | **`100%`** | `en` (`conf=True`, `0.986`) | `en` (`conf=True`, `0.998`) |
| `BillGates` | `25.1 m` (`1505.8 s`) | `1504.3 s` | `51` | **`100%`** | `en` (`conf=True`, `0.949`) | `en` (`conf=True`, `0.994`) |
| `DanBarber` | `13.9 m` (`834.1 s`) | `834.1 s` | `28` | **`100%`** | `en` (`conf=True`, `0.946`) | `en` (`conf=True`, `0.980`) |
| `DanBarber_2010_S103` | `5.6 s` | `5.6 s` | `1` | **`100%`** | `en` (`conf=True`, `0.983`) | `en` (`conf=True`, `0.995`) |
| `DanielKahneman` | `18.3 m` (`1095.5 s`) | `1095.5 s` | `37` | **`100%`** | `en` (`conf=True`, `0.960`) | `en` (`conf=True`, `0.994`) |

### Constructed multilingual & bilingual long-form recordings (with `4 s` inserted silent pauses)

| Recording | Total → Active | Chunks | Naive `30 s` (`v3`) | Trimmed Long `30 s` (`v3`) | Notes |
|---|---|---:|---|---|---|
| `long_pt` (`pt`) | `141.5 s` → `112.5 s` | `4` | `['pt']` | `['pt']` (`primary='pt'`, `conf=True`) | `29.0 s` silent pauses trimmed |
| `long_es` (`es`) | `140.4 s` → `110.0 s` | `4` | `['es']` | `['es', 'it']` (`primary='es'`, `conf=True`) | Same false minority `it` peak as in v2 (`['es', 'it']`) |
| `long_fr` (`fr`) | `130.9 s` → `98.0 s` | `4` | `['fr']` | `['fr']` (`primary='fr'`, `conf=True`) | `32.9 s` silent pauses trimmed |
| `long_de` (`de`) | `130.2 s` → `102.5 s` | `4` | `['de']` | `['de']` (`primary='de'`, `conf=True`) | `27.7 s` silent pauses trimmed |
| `bilingual_pt_en` (`pt` + `en`) | `234.0 s` → `171.5 s` | `6` | `['pt']` *(missed `en`)* | **`['pt', 'en', 'other_speech']`** (`bi=True`) | Both languages found (`v2`: `['pt', 'en']`) |
| `bilingual_es_fr` (`es` + `fr`) | `234.2 s` → `177.5 s` | `6` | `['es']` *(missed `fr`)* | **`['es', 'fr']`** (`bi=True`) | Exact bilingual set found (`v2`: `['es', 'fr']`) |

---

## Testing Local Voice Files (Batch Runner)

[`scripts/probe_audio_batch.py`](../../scripts/probe_audio_batch.py) takes any mix of local audio/video files and folders. It trims silence and cuts the audio into `≤ 30 s` chunks on its own:

```sh
uv run python scripts/probe_audio_batch.py ~/Downloads/voice_notes/ memo.m4a
uv run python scripts/probe_audio_batch.py --compare-v2 --json /tmp/my_voice_ood.json ~/Recordings
```
