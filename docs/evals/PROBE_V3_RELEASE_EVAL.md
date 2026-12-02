# Audio LID probe v3: frozen-weight release evaluation

**Release artifact:** `src/egemma2/assets/audio_lid_probe_v3.npz` (`format_version = "3"`, 20 classes, `music` baked natively at index 18)  
**Artifact SHA-256:** `cb459891f2f7da3bcb5bccb992f9995f65d0eb9df8667510fb285a57853c554b` (Colab Tesla T4, PyTorch ↔ MLX parity cosines `1.000000` / `0.99999994`)  
**MLX evaluation runtime:** `mlx-community/embeddinggemma-2-8bit` revision `7505ef2f8ddef45efef6d060865f27989b3c9cec` on Apple Silicon (`macOS` M1).

**Supported by these tests:** sustained single-language speech identification across the 17 named languages (including global/non-native English accents), broad open-set rejection into `other_speech` (49 FLEURS + 42 VoxLingua107 training languages; tested unseen on Hungarian, Romanian, Danish), generic `music` detection across both instrumental accompaniments and vocal mixes (`48/48` and `46/48` on MUSDB18), and conservative `language_confident` gating (`100.0%`, `558/558` dominant-language precision on ASCEND). **Not supported:** reliable exact tag sets on brief spontaneous code-switches (`≤ 3 s`), or separating singing vocals from instrumental accompaniment.

---

## 1. What changed in v3 (and why)

1. **Native `"music"` class (`classes[18] = "music"`):** Covers instrumental + vocal music across all genres rather than mislabeling a genre proxy as `music_vocals` or placing classical music inside `non_speech`.
2. **Multi-domain & global-accent spoken diversity (`17,657` clips total vs `9,165` in v2):** Added wild YouTube speech (`TalTechNLP/voxlingua107_wds`, deduplicated to max 1 clip per YouTube video ID) and multi-accent English (`DTU54DL/common-accent`, `facebook/voxpopuli` `en_accented`) alongside `google/fleurs` read speech and `PolyAI/minds14` 8 kHz telephony speech.
3. **Broad open-set `other_speech` + spoken-balanced group CV:** Expanded `other_speech` from 12 languages to **49 FLEURS + 42 VoxLingua107 languages** (strictly holding out Hungarian `hu`, Romanian `ro`, and Danish `da` as 100% unseen test languages), balanced all 18 spoken classes to the median named-language dev count (`spoken_balanced_music_nonspeech_unit`) so `other_speech` keeps its breadth without a `4.3×` prior bias, and selected hyperparameters with 5-fold `StratifiedGroupKFold` (`13,882` dev groups by speaker/video/artist/uploader).
4. **100% commercially permissive training provenance:** Dropped non-commercial / restricted `marsyas/gtzan` and `ashraq/esc50`; trained exclusively on `CC BY 4.0`, `CC0 1.0`, `MIT`, and `Public Domain Mark 1.0` audio.

---

## 2. Head-to-head comparison: v2 vs v3

### Held-out single-label test split (`audio_lid_report_v2.json` vs `audio_lid_report_v3.json`)

> Note: v2's held-out split (`n = 1,655`) evaluated primarily clean FLEURS + GTZAN + ESC-50, whereas v3's group-disjoint held-out split (`n = 2,869`) spans 8 sources including wild YouTube (`VoxLingua107`), `CommonAccent`, `VoxPopuli en_accented`, commercial `FMA`, CC-licensed `FSD50K` SFX/music, `1.5–5.5 s` crops, and `-3..+15 dB` noise/music mixtures in train.

| Metric | v2 (`n = 1,655`) | v3 (`n = 2,869`) | Notes |
|---|---:|---:|---|
| Held-out accuracy | `99.64%` | `96.72%` | Group-disjoint across 8 domains |
| Held-out macro-F1 | `0.9965` | `0.9758` | 95% bootstrap CI `[0.9703, 0.9807]` |
| `en` PR-AUC / ECE (10-bin) | `0.9854` / `0.0021` | `0.9841` / `0.0075` | Temperature `T = 0.95763`, `C = 0.01`, `en` F1 `0.9756` |
| `5.0 s` slice accuracy / macro-F1 | `96.67%` / `0.9649` (`n=1,590`) | `94.98%` / `0.9552` (`n=2,488`) | — |
| `2.0 s` slice accuracy / macro-F1 | n/a | `68.90%` / `0.6976` (`n=2,810`) | — |
| Held-out by source (`v3`) | — | `VoxPopuli en_acc 100.0%` (`29`), `synth 100.0%` (`27`), `FLEURS 98.71%` (`1,314`), `MINDS-14 97.99%` (`149`), `FMA 97.47%` (`79`), `VoxLingua107 96.71%` (`791`), `CommonAccent 96.67%` (`60`), `FSD50K 89.52%` (`420`) | 16/17 named languages achieve F1 ≥ `0.975` (`hi` `0.9271`) |

---

### Controlled FLEURS & unseen-language probes ([audio_probe_v3_multilingual.json](audio_probe_v3_multilingual.json) · [runner](../../scripts/eval_probe_multilingual_v2.py))

| Condition | v2 Exact (strict-EN FP) | v3 Exact (strict-EN FP) | Notes |
|---|---:|---:|---|
| 8 s monolingual (17 named languages × 4) | `68/68` (`0/64`) | **`68/68` (`0/64`)** | `100.0%` exact tag set |
| Unsupported unseen (`hu`, `ro`, `da`), expect `other_speech` | `8/12` (`0/12`) | **`12/12` (`0/12`)** | Unseen open-set catch improved from `66.7%` to **`100.0%`** |
| 8 s + 1 s minority language | `0/48` (`8/48`) | `0/48` (`8/48`) | — |
| 8 s + 3 s minority language | `27/48` (`2/48`) | `25/48` (`1/48`) | Precision `0.9865`, minority recall `0.5208` |
| 8 s + 6 s minority language | `48/48` (`0/48`) | **`48/48` (`0/48`)** | `100%` exact tag set |
| Sparse speech (`en`/`pt`, 3.5 s in 24 s bed, −6/0/+6 dB) | `24/24` (`0/12`) | `22/24` (`0/12`) | `8/8` (`+6 dB`), `7/8` (`0 dB`), `7/8` (`-6 dB`), micro-recall `1.000` |
| Synthetic instrumental-bed controls | `4/4` (`0/4`) | **`4/4` (`0/4`)** | Zero spurious speech tags |

---

### Natural conversation: Mandarin–English ([v3/audio_probe_v2_codeswitch.json](v3/audio_probe_v2_codeswitch.json) · `CAiRE/ASCEND`, all `1,315` test utterances)

| Utterance length | `n` | v2 Dom. acc (all) | v2 `language_confident` (prec) | v3 Dom. acc (all) | v3 `language_confident` (prec) |
|---|---:|---:|---:|---:|---|
| `< 1.5 s` | 547 | `45.7%` | `0%` (`n/a`) | `46.4%` | `0%` (`n/a`) |
| `1.5–2 s` | 148 | `88.5%` | `3%` (`100%`, `5/5`) | `88.5%` | `3%` (`100%`, `4/4`) |
| `2–3 s` | 211 | `94.3%` | `91%` (`99.5%`, `192/193`) | `94.8%` | `84%` (**`100.0%`**, `178/178`) |
| `3–5 s` | 250 | `99.2%` | `96%` (`99.6%`, `239/240`) | `98.0%` | `92%` (**`100.0%`**, `229/229`) |
| `≥ 5 s` | 159 | `99.4%` | `96%` (`100%`, `153/153`) | `98.7%` | `92%` (**`100.0%`**, `147/147`) |
| **All** | **1,315** | `75.0%` | `45%` (`99.7%`, `589/591`) | **`75.1%`** | `42%` (**`100.0%`**, **`558/558`**) |

Exact tag counts on ASCEND (`strict_en_false_pass` in parentheses):
- `mixed` (`373`): v2 `17/373` (`50`), v3 `13/373` (`44`)
- `en` (`257`): v2 `191/257` (`0`), v3 `189/257` (`0`, prec `0.7590`, rec `0.8210`)
- `zh` (`685`): v2 `397/685` (`27`, prec `0.5645`), v3 `380/685` (**`9`**, prec `0.6568`)

For `≥ 2 s` utterances by group in v3: `en` covered `91%` (`91/100`, **`100.0%`** precision), `zh` covered `95%` (`203/214`, **`100.0%`** precision), and `mixed` covered `85%` (`260/306`, **`100.0%`** precision). Because `ASCEND` and the controlled `FLEURS` splits were inspected during development, treat them as **regression diagnostics** rather than fresh held-out estimates (see [PROBE_V3_OOD_EVAL.md](PROBE_V3_OOD_EVAL.md) for unseen OOD tests).

---

### Music: same track, with and without its vocal stem ([v3/audio_probe_v2_music.json](v3/audio_probe_v2_music.json) · `MUSDB18` test, `96` passages)

| Input (`n = 48` each) | Expected (`v3`) | v2 result | v3 result | Tagged as speech | `strict_en` false pass |
|---|---|---|---|---:|---:|
| Original vocal-active mix | `music` | `47/48` `music`, `1/48` `non_speech` | **`46/48` `music`** (`2` vocal-heavy tracks flagged speech) | `2/48` (vocal) | `0/48` |
| Accompaniment only (drums/bass/other) | `music` | `48/48` `music` *(scored `0/48` in v2 only because v2 labeled accompaniment `non_speech`)* | **`48/48` `music` (`100%`)** | `0/48` | `0/48` |

---

## 3. Threshold policy (`uniform_calibrated_0.65`)

Temperature scaling (`T = 0.95763`) yields tightly calibrated posteriors (`ECE = 0.0075`), so v3 ships uniform `class_thresholds = 0.65` across all 20 classes (matching v2's shipped `0.65` threshold policy) while still logging the diagnostic 1-vs-rest 98% OOF precision-recall thresholds under `oof_pr98_thresholds` in [`docs/audio_lid_report_v3.json`](../audio_lid_report_v3.json). Avoiding per-class 1-vs-19 PR-98 cliffs prevented brittle over-rejection on accented English and sister-language pairs while keeping `100.0%` `language_confident` precision on `ASCEND`, `EDACC`, and `URGENT-2024`.

---

## 4. Permissive training data & Colab cost ledger

- **`google/fleurs`** (`7,289` clips, rev `70bb2e84b976b7e960aa89f1c648e09c59f894dd`): `CC BY 4.0`
- **`TalTechNLP/voxlingua107_wds`** (`5,468` unique-video clips): `CC BY 4.0`
- **`PolyAI/minds14`** (`1,020` clips): `CC BY 4.0`
- **`DTU54DL/common-accent`** (`360` sentence-deduped global English accent clips across `train` & `test` splits): `CC0 1.0` (Mozilla Common Voice) / `MIT`
- **`facebook/voxpopuli` (`en_accented`)** (`240` speaker-disjoint European L2 English accent clips): `CC0 1.0`
- **`philgzl/fsd50k`** (`2,450` clips): Filtered via metadata strictly to **`CC0 1.0` / `CC BY 3.0` / `CC BY 4.0`** (`CC BY-NC` and `Sampling+` clips excluded; `0` uploader overlap between `dev` and `eval`)
- **`benjamin-paine/free-music-archive-commercial-16khz-full`** (`650` clips): Filtered strictly to `license in {0,1,2,3,4,6,9}` (**`CC BY 1.0–4.0` / `CC0 1.0` / `Public Domain Mark 1.0`**; Sampling+, Common Law, Free Art License, and spoken-word titles excluded; max 2 tracks per artist)
- **Synthetic `non_speech` (`synth_non_speech`, `180` clips):** Public Domain (generated impulses, sweeps, narrowband beeps, colored noise, clicks)
- **Compute ledger:** Final Colab Tesla T4 training run (`gpu-4114jkmb`, `spoken_balanced_music_nonspeech_unit` CUDA `float64 L-BFGS-B` CV, peak `5,747 MiB` host RSS) consumed **`0.90` compute units** (`2.94` CU total across all v3 development attempts from `533.65` → `530.71` CU). Confirmed `No active sessions found on server` immediately after download.
