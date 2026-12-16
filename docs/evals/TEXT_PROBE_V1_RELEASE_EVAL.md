# Text LID & Content-Role Probes v1: Release Evaluation

**Release artifacts (v1.3: NFC normalization and Turkish/Portuguese sister-language fixes):**
- [`src/egemma2/assets/text_lid_probe_v1.npz`](../../src/egemma2/assets/text_lid_probe_v1.npz) (`42,809` bytes, `format_version = "1"`, `probe_kind = "lid"`, `20` classes)
  - **SHA-256:** `d90e60b8ca25f301d6273d022ba895133550c7c81ea6299bf56a69ef75bd4b24`
- [`src/egemma2/assets/text_role_probe_v1.npz`](../../src/egemma2/assets/text_role_probe_v1.npz) (`17,772` bytes, `format_version = "1"`, `probe_kind = "role"`, `7` classes)
  - **SHA-256:** `42b891e03eecdbba4993ea7b447e88032ac04a8e698ab1e698f22e8080f64f6d`

**Evaluation runtime:** `mlx-community/embeddinggemma-2-8bit` on Apple Silicon (`macOS` M1, 8 GB RAM).

---

## 1. Architecture & Layer/Pooling Findings (`L02` vs `text_embeds`)

A sweep over EmbeddingGemma 2's 24 bidirectional `TextModel` layers (`L00_in`, `L00..L05`, `L08`, `L11`, `L14`, `L17`, `L20`, `L23`, `norm_23`, `proj_23`, `text_embeds` `768d`, and MRL `128/256/512`) showed a sharp split by depth:

- **Written language and file structure peak at Layer 2 (`L02`, `layers[0..2]`, `512`-d `body_mean_l2`):**
  - On the 24-layer sweep (`n_train=2,805`, `n_val=1,062`, `n_test=1,573`), `L02__body_mean_l2` reached **`0.9809` TestAcc (`0.9878` Macro-F1)**, **`1.0000` on parallel translations**, **`1.0000` on web prose**, **`0.9358` on strings of <=32 chars**, **`0.9797` under `title:` prefixes**, and **`0.9968` on 7-way Content-Role**.
  - Deeper layers (`L05..L23`) blend language identity into a shared meaning space across languages. `L08` parallel-translation accuracy fell to `0.7745`. The final `text_embeds` scored `0.8627` TestAcc / `0.6640` on unseen `other_lang`. Meanwhile, cross-lingual `Topic` accuracy rose from `0.457` at `L02` to `0.608` at `text_embeds`.
- **Apple M1 early-exit runtime (`mode="text_probe_only"`):**
  - When run on its own, `classify_text` loads only `embed_tokens`, `ple`, and `layers[:3]` (`~158.3 MB` active/peak MLX memory, `0.15 s` load time). It runs at **`10.17 ms/text`** on `64` texts. That is `10.7x` faster than `109.27 ms/text` through all 24 layers.
  - During `embed_texts`, `embed_items`, and `embed_file`, `layers[2]` is read directly inside `_TappedEncoderLayer`, in the same `mx.eval(...)` call.
  - Body tokens are pooled with `body_mean_l2`. This includes Unicode `NFC` normalization via `normalize_text_nfc` and leaving out prefix tokens via `prefix_token_count`. An opt-in `mask_social_wrappers=True` / `--mask-social` also ignores `RT`/@mention/URL/#hashtag tokens. Pooling uses `64`-token sliding windows (`hop = 32`; a single window for up to `80` tokens).
  - Short-text confidence uses `MIN_PROSE_TOKENS = 5`, plus shrinkage that grows as texts get shorter (`bayesian_shrink_probabilities`, $T_{\text{len}}(n) = \sqrt{1 + 6/n}$). This keeps `L02`-normalized vectors from 3- or 4-token texts from scoring above `0.65` by accident.
- **Extensible tag-probe schema:** Every `.npz` stores `probe_kind`, `tap_point`, `tap_layer`, `pooling`, `window_tokens`, `hop_tokens`, `single_window_max`, `classes`, `class_thresholds`, `W_eff`, `b_eff`, and `metadata_json`. This supports both `L02` probes and future semantic tag probes on `text_embeds` that users train themselves.

---

## 2. Held-Out Evaluation (`text_lid_report_v1.json` & `text_role_report_v1.json`)

Both heads were trained on `n_dev = 18,377` `NFC`-normalized records. Training added these changed copies, on the train split only: `ALL CAPS`; Latin text with diacritics removed (`20%` for `pt`/`es` and `10%` otherwise); paired short crops with diacritics removed (`12%` for `pt`/`es`); and light `5%` OCR noise. Training used 5-fold `StratifiedGroupKFold` grouped by sentence/article/repo ID, class-balanced weights, temperature-scaled OOF calibration, and uniform `0.65` thresholds. Both heads were then evaluated on `n_test = 5,154` records that share no groups with training:

| Metric | `text_lid_probe_v1` (`20` classes) | `text_role_probe_v1` (`7` classes) |
|---|---|---|
| Selected `C` / Temperature `T` | `C = 0.25` / `T = 0.9295` | `C = 0.25` / `T = 1.1503` |
| **Held-out Accuracy** | **`0.9973` (`99.73%`)** | **`0.9950` (`99.50%`)** |
| **Held-out Macro-F1 (95% CI)** | **`0.9978` `[0.9967, 0.9990]`** | **`0.9844` `[0.9770, 0.9902]`** |
| 10-bin ECE | `0.0016` | `0.0017` |
| `en` PR-AUC | `0.9994` | — |
| Unseen `other_lang` (`n = 570`, 8 languages) | **`0.9965` (`568/570`)** | `1.0000` (`prose`) |
| Adversarial `task:` / `title:` prefix invariance | **`0.9963` (`0.9969` F1)** | **`0.9940` (`0.9801` F1)** |
| Short crops (`22–52` chars) | `0.9519` (`0.9591` F1) | `0.9666` (`0.8469` F1) |

### Unseen Open-Set Languages (`other_lang`, `568/570 = 99.65%`)
These languages were kept out of every `train`/`val` split and CV fold across `Davlan/sib200`, `google/fleurs`, and `papluca`:
- Hungarian (`hu_hu`, `hun_Latn`), Romanian (`ro_ro`, `ron_Latn`), Danish (`da_dk`, `dan_Latn`), Bulgarian (`bg_bg`, `bul_Cyrl`, `papluca/bg` `0.9800`), Catalan (`ca_es` `1.0000`, `cat_Latn` `0.9750`), Norwegian Bokmål (`nb_no`, `nob_Latn`), Slovak (`sk_sk`, `slk_Latn`), Croatian (`hr_hr`, `hrv_Latn`). Scores: `1.0000` across `15` slices, `0.9800` on `papluca/bg`, `0.9750` on `cat_Latn`.
- *Known dialect and script edge cases:*
  - Traditional Chinese (`zho_Hant`) is trained under `zh`. Standard written Cantonese in Traditional Han characters (`yue_Hant`) uses the same script and vocabulary. So it is left out of the unseen `other_lang` evaluation.
  - Galician (`glg_Latn` / `gl_es`, which overlaps with `pt-PT` as Galician-Portuguese) and Azerbaijani (`az_az`, which overlaps with `tr` as Oghuz Turkic) are left out of `other_lang` training.

### Domain Slices (`text_lid_probe_v1`)
- `sib200`: `1.0000` (`n=1,530`), `sib200_hant`: `1.0000` (`n=30`)
- `fleurs`: `1.0000` (`n=1,020`)
- `papluca`: `0.9944` (`n=900`)
- `ud_pt_bosque_cp` (`pt-PT` CETEMPúblico): `1.0000` (`n=60`, `pt` test `F1 = 0.9982`)
- `commitpackft_markdown`: `1.0000` (`n=50`)
- `commitpackft` code/config/markup: `python 0.9667`, `python_short 1.0000`, `sql 0.9333`, `html 0.9250`, `yaml 0.9730`, `c/css/go/ini/java/javascript/json/rust/shell/shell_short/toml/typescript/xml 1.0000`
- Synthetic structured non-prose: `synth_logs 1.0000` (`75`), `synth_tabular 1.0000` (`75`), `synth_noise 1.0000` (`75`)

---

## 3. Live CLI Smoke Check (`egemma2 probe-text` on M1)

Small batches with a token budget (`max_length=1024`, `max_batch_tokens=1024`) ran over 5 repository files + a 1-line Python snippet in **`2.77 s` total** (including the cold model load), at **`361.84 MB` peak MLX RAM**:

- `def add(a: int, b: int) -> int:\n    return a + b` → `code` / `source_code` (`p_code=0.999`)
- `README.md` → `en` / `prose` (`p_en=0.999`)
- `pyproject.toml` → `code` / `config` (`p_code=0.999`)
- `src/egemma2/audio_probe.py` → `code` / `config` (`p_code=0.652`, `p_en=0.342`, from the docstrings and constants at the top)
- `docs/audio_lid_report_v3.json` → `code` / `config` (`p_code=0.999`)
- `docs/evals/PROBE_V3_RELEASE_EVAL.md` → `en` / `prose` (`p_en=0.993`)

---

## 4. Training Data & Licenses

- **`Davlan/sib200`** (`CC BY-SA 4.0`): 17 named languages + `zho_Hant` + 33 open-set `other_lang` training languages (8 held out as unseen; `glg_Latn` excluded).
- **`google/fleurs`** (`CC BY 4.0` TSV transcripts): 17 named languages + 34 open-set `other_lang` languages (8 held out as unseen; `gl_es` and `az_az` excluded).
- **`commul/universal_dependencies` `pt_bosque` (`CP` split)** (`CC BY-SA 4.0`): European Portuguese (`pt-PT`) news sentences (`150` train / `40` val / `60` test, grouped by article via `CP<n>`).
- **`papluca/language-identification`**: web, news and review text from many domains (`bg` held out as unseen).
- **`bigcode/commitpackft`**: filtered to only `mit`, `bsd-2-clause`, `bsd-3-clause`, `apache-2.0`, `isc`, `unlicense`, `cc0-1.0` across `markdown`, `python`, `javascript`, `typescript`, `rust`, `go`, `c`, `java`, `sql`, `shell`, `json`, `yaml`, `toml`, `ini`, `html`, `css`, `xml` (splits kept apart by repo hash, plus short snippets with no comments).
- **Synthetic structured `non_prose`**: generated ISO/HTTP/stacktrace `logs`, CSV/TSV/pipe `tabular`, and base64/JWT/SHA-256/UUID/URL/numeric `noise`.
