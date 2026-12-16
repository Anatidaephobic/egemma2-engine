# Text LID & Content-Role Probes v1 (v1.3 + Short-Text Confidence Scaling, Opt-In `@mention`/URL Mask): OOD Stress Evaluation

**Tested probes (frozen weights, Apple Silicon MLX `mlx-community/embeddinggemma-2-8bit` rev `7505ef2f8ddef45efef6d060865f27989b3c9cec`):**
- **v1.3 `text_lid_probe_v1.npz`:** SHA-256 `d90e60b8ca25f301d6273d022ba895133550c7c81ea6299bf56a69ef75bd4b24` *(v1.2: `0c35b013...`; v1.1: `53e4e729...`; v1.0: `7a26539e...`)*
- **v1.3 `text_role_probe_v1.npz`:** SHA-256 `42b891e03eecdbba4993ea7b447e88032ac04a8e698ab1e698f22e8080f64f6d` *(v1.2: `b8ceb1a5...`; v1.1: `44350181...`; v1.0: `7100fb7b...`)*
- **Default runtime behavior (`text_probe.py`):**
  - `MIN_PROSE_TOKENS = 5` + **short-text confidence scaling** (`BAYESIAN_PRIOR_TOKENS = 6.0`, $T_{\text{len}}(n) = \sqrt{1 + 6/n}$)
  - Unicode `NFC` normalization (`normalize_text_nfc`) in `embed_texts`, `embed_items`, `classify_text`, and training extraction
  - Input tokens are left as they are by default (`mask_social_wrappers=False`). Turn on `--mask-social` / `mask_social_wrappers=True` if you want `RT`/@mention/URL/#hashtag tokens left out of `L02` pooling
- **Results JSON:** [`docs/evals/v1/text_probe_v1_ood.json`](v1/text_probe_v1_ood.json) · **Baselines:** [`v1.3`](v1/text_probe_v1_3_ood_baseline.json), [`v1.2`](v1/text_probe_v1_2_ood_baseline.json), [`v1.1`](v1/text_probe_v1_1_ood_baseline.json), [`v1.0`](v1/text_probe_v1_0_ood_baseline.json) · **Runner:** [`scripts/eval_text_probe_ood.py`](../../scripts/eval_text_probe_ood.py)
- **Run time for all 4 OOD suites + the opt-in `--mask-social` check (`3,800+` evaluations + 48-file repo scan):** **`29.33 s`**, peak MLX memory **`521.27 MB`**

---

## Confident False-Positive Reduction (v1.3 → v1.3.1 Default Settings)

| Scope | v1.3 Confident Errors | Default (`mask=False`) | Opt-In `--mask-social` |
|---|---|---|---|
| Open-set `massive_unseen` (`n = 440`, 11 langs) | `9 / 440` (`2.05%`) | **`7 / 440` (`1.59%`)** | `7 / 440` (`1.59%`) |
| Open-set `Suite C` (`n = 420`, 14 langs) | **`0 / 420`** (`0.00%`) | **`0 / 420` (`0.00%`)** | **`0 / 420`** (`0.00%`) |
| `massive_targets` (`n = 658`, 17 targets) | `3 / 596` (`99.50%` prec) | **`2 / 582` (`99.66%` prec)** | `2 / 582` (`99.66%` prec) |
| `cardiffnlp` tweets (`n = 480`, 8 langs) | `16 / 438` (`96.39%` prec) | **`14 / 438` (`96.80%` prec)** | `13 / 438` (`97.03%` prec) |
| `cardiffnlp` tweets excl. Hinglish `hi` (`n = 420`) | `5 / 404` | **`4 / 406` (`99.01%` prec)** | `2 / 404` (`99.50%` prec) |
| **Combined Real OOD (`Suite A + Suite C`, `n = 1,998`)** | `28` (`17` ex-`hi`) | **`23` (`13` ex-`hi`)** | `22` (`11` ex-`hi`) |
| `Suite B social_wrapper` (`n = 400`) | `108 / 175` (`28.25%` acc) | `96 / 159` (`28.25%` acc, `70` code/noise) | **`6 / 380` (`97.25%` acc, `0` code/noise)** |

---

## Head-to-Head Summary: v1.0 → v1.3 → v1.3.1 (Default Settings)

| OOD Benchmark | `n` | v1.0 Acc (`conf` Prec) | v1.3 Acc (`conf` Prec) | v1.3.1 Default (`conf` Prec) | Notes |
|---|---:|---|---|---|---|
| `cardiffnlp` Tweets (8 langs) | 480 | `88.33%` (`96.08%`) | `90.83%` (`96.39%`) | **`90.83%` (`96.80%`)** | **`96.67%` (`406/420`, `99.01%` conf. prec)** ex-`hi` |
| **`mteb/massive_scenario` (16 targets + `zh-TW`)** | 658 | `96.20%` (`98.88%`) | `97.11%` (`99.50%`) | **`97.11%` (`99.66%`)** | Only `2` conf errors (`pt` `1`, `nl` `1`) |
| `clean_ref` (`massive_scenario`, 10 langs) | 400 | `97.50%` (`98.70%`) | `98.00%` (`98.93%`) | `98.00%` (`98.93%`) | — |
| `no_punct_lower` | 400 | `97.50%` (`98.70%`) | `98.25%` (`98.93%`) | `98.25%` (`98.93%`) | `0` code/noise FPs |
| `diacritic_stripped` (overall / `pt`) | 400 / 40 | `95.50%` / `82.50%` | **`97.50%` / `97.50%`** | **`97.50%` / `97.50%`** | `pt` `+15.0%` vs v1.0 |
| `ocr_noise_8pct` | 400 | `86.75%` (`97.69%`) | `92.25%` (`97.28%`) | **`92.25%` (`97.53%`)** | — |
| `social_wrapper` (`mask=False` / opt-in `--mask-social`) | 400 | — | `28.25%` (`38.29%`) | `28.25%` / **`97.25%`** opt-in | Opt-in removes all `70` code/noise FPs |
| `all_caps` | 400 | `82.50%` (`99.06%`) | `96.50%` (`98.17%`) | **`96.50%` (`98.41%`)** | — |
| `sib200` 14 unseen `other_lang` | 420 | `100.0%` (`0` FPs) | `99.76%` (`0` FPs) | `99.76%` (**`0` FPs**) | **`0/420` confident FPs** |
| `massive_scenario` 11 unseen `other_lang` | 440 | `96.14%` (`13` FPs) | `96.14%` (`9` FPs) | **`96.14%` (`7` FPs)** | **`1.59%`** conf FP rate |
| Bilingual 64-tok windows (6 pairs) | 12 | `11/12` (`0` EN FP) | `12/12` (`0` EN FP) | **`12/12` (`0` EN FP)** | — |
| Repo whole-disk scan | 40–48 | `40/40` (`100%` LID) | `45/45` (`100%` LID) | **`48/48` (`100%` LID)** | `3,444.2 ms` |

---

## Suite A: Unseen Social Media & Short Commands (`n = 1,578`, Default Settings)

### `cardiffnlp/tweet_sentiment_multilingual` (`test.jsonl`, `n = 480`, `60` per language)

| Language | `n` | Primary Acc | Detected Recall | `lang_conf` Cov / Prec | Conf Errs | Notes |
|---|---:|---:|---:|---:|---:|---|
| **`en`** (`english`) | 60 | **`100.0%`** | `100.0%` | `100.0%` / **`100.0%`** | **0** | — |
| **`pt`** (`portuguese`) | 60 | **`98.3%`** | **`100.0%`** | `98.3%` / **`100.0%`** | **0** | (`100.0%` acc with opt-in `--mask-social`) |
| **`es`** (`spanish`) | 60 | **`100.0%`** | `100.0%` | `100.0%` / **`100.0%`** | **0** | — |
| **`fr`** (`french`) | 60 | **`100.0%`** | `100.0%` | `100.0%` / **`100.0%`** | **0** | — |
| **`it`** (`italian`) | 60 | **`98.3%`** | `98.3%` | `98.3%` / `98.3%` | 1 | `6× @user` tweet (`0` conf errs with `--mask-social`) |
| **`ar`** (`arabic`) | 60 | `93.3%` | `95.0%` | `93.3%` / **`100.0%`** | **0** | 3 fan tweets use Persian `گ`/`ی` |
| `de` (`german`) | 60 | `86.7%` | `86.7%` | `86.7%` / `94.2%` | 3 | The `german` split has English tweets with the wrong label |
| `hi` (`hindi`) | 60 | `50.0%` | `55.0%` | `53.3%` / `68.8%` | 10 | The `hindi` split has Hinglish in Latin letters + English tweets |
| **Overall** | **480** | **`90.8%`** | **`91.9%`** | `91.3%` / **`96.8%`** | **14** | Without `hi`: **`96.7%` acc**, **`99.0%` conf. prec** |

### Body-Token Length Calibration (`n = 1,138` tweets + short commands)

| Body Length Bucket | `n` | Primary Acc | `lang_conf` Cov | `lang_conf` Prec | Notes |
|---|---:|---:|---:|---:|---|
| `1–2` tokens | 4 | `25.0%` | `0.0%` | `n/a` | Below 5-token minimum (`MIN_PROSE_TOKENS = 5`) |
| `3–4` tokens | 48 | `79.2%` | **`0.0%`** | `n/a` | Below 5-token minimum |
| `5–8` tokens | 355 | `94.4%` | `91.8%` | **`98.8%`** | Short-text confidence scaling (`322/326`) |
| `9–16` tokens | 371 | **`98.4%`** | `95.7%` | **`99.4%`** | `353/355` |
| `17+` tokens | 360 | `93.3%` | `94.2%` | **`97.1%`** | Includes Hinglish tweets |

---

## Suite B, C & D Highlights

- **Suite B (`no_punct_lower` `98.25%`, `clean_ref` `98.00%`, `diacritic_stripped` `97.50%`, `all_caps` `96.50%`, `ocr_noise_8pct` `92.25%`):**
  - By default (no masking), `social_wrapper` scores `28.25%` (`conf_cov 39.75%`). This is because ~14 English/URL boilerplate tokens outweigh ~5 command tokens. With the opt-in `mask_social_wrappers=True`, it reaches **`97.25%` acc (`98.42%` conf. prec, `0` code/noise FPs)**.
- **Suite C (`Davlan/sib200` 14 unseen languages, `n = 420`):** `419/420` (`99.76%`) `other_lang`, **`0/420` confident FPs**.
- **Suite D (`Bilingual`, `Prefix Parity`, `Repo Scan`):**
  - Bilingual (`12` docs, `50/50` & `80/20` across `en+pt`, `en+es`, `en+ja`, `fr+de`, `es+pt`, `en+zh`): **`12/12` exact tag sets**, **`0/12`** `is_pure_english_prose` false passes.
  - Tricky prefixes & mid-pass parity (`20` OOD texts): `19/20` gave the same result with a prefix added; **`20/20`** matched between a standalone run and a mid-pass run (**`max_prob_delta = 0.000025`**).
  - Whole-disk repo scan (`48` files in `3,444.2 ms`): `.md` `8/8 en`, `.json` `17/17 code`, `.toml` `1/1 code`, `.py` `22/22 code` (`20` `source_code`, `2` `config`).
