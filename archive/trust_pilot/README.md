# Experimental language-trust router (not the bundled v2 probe)

> **ARCHIVED, not part of the shipped probe.** This learned "is the language tag reliable?" head was dropped in favour of a plain rule, `AudioProbeResult.language_confident` (named language wins, clears its calibrated threshold, music doesn't outweigh speech, at least 2 s of speech; see `src/egemma2/audio_probe.py`). Reasons:
> 1. It was fit on short conversational turns where **clip length correlates with code-switching** (mixed turns are 5% of clips under 1.5 s but 56% over 5 s), so it learned "long = unreliable" and rejected every clean 8 s clip on FLEURS (0/68 asserted).
> 2. Its measured gain was against exact tag-*set* errors (a missing or spurious secondary language). We decided the dominant language is the answer (a few borrowed words in another language should simply read as the dominant one), which makes that target much less important.
>
> Kept as a record. The files are byte-identical to what produced `report.json` (hashes are checked by `tests/test_trust_pilot_report.py`), so the scripts are **not** re-runnable in place: they expect the old `docs/evals/trust_pilot` location and `ROOT/docs/evals` inputs. To re-check the archive's integrity: `uv run pytest archive/trust_pilot/tests`. Paths in the commands below are the original ones.

**Decision contract:** `assert_language` means the proposed **set** of named languages passed the reliability gate. `language_unreliable` means do not assert a language from this probe; keep the tentative set for debugging only. The flag does **not** mean “no speech,” “music,” “Gemini is wrong,” or even “the tentative language is definitely wrong.” An empty proposal or one containing `other_speech` always flags. A plausible English label can flag if the set may be missing another language. Do not discard the audio on a flag.

[Pre-evaluation protocol](PROBE_TRUST_PROTOCOL.md) · [Fitted experimental coefficients](experimental_heads.json) · [Detailed report](report.json) · [Per-case decisions (gzip JSONL)](decisions.jsonl.gz)

## What was trained

The original 20-class weights and the MLX encoder are unchanged. The new supervised target is **error in the proposed named language set** (wrong, spurious, or missing tag). The error head is ridge logistic regression on standardized clip-level summaries: duration, number of tentative tags, speech mass, posterior confidence/entropy/margin, fraction of windows agreeing with the primary language, peak evidence outside the proposal, weakest proposed tag's peak, and window-to-window change. No corpus, speaker, language ID or transcript is a feature. `score` on a learned head is `1 − estimated error`; it ranks trust, not a certified probability of correctness.

We tested additional 50-frame and 25-frame windows (2 s and 1 s, half-window hops, with tail coverage), scoring the same valid 25 Hz tower frames rather than re-encoding audio. Short windows can be noisy: the frozen head wasn't calibrated on 1 s windows. `trust_multiscale` uses them to judge the existing v2 tags without inventing labels. `trust_expanded` is an ablation: also allow a new tag if it is the top class with ≥0.75 in a full 2 s window and ≥0.85 in a contained 1 s window. Its error head is fitted to **those** proposals. Neither path changes the engine or CLI default.

Fit: 1,040 ASCEND training turns from 13 speakers; calibration: 480 different turns from 5 other training speakers. Thresholds fixed before evaluating on ASCEND's official **validation** split (three other speakers; the older test split had already been inspected). Split-local IDs are namespaced; audio digests are checked for cross-partition reuse. FLEURS transfer uses the next four eligible clips per language *after* those in the previous release diagnostic, and new mixture pairs. Neither the FLEURS clips nor their labels trained the error detector. The base probe had seen FLEURS as a corpus. These pilots do not establish trust on an arbitrary microphone, speaker, or language.

## Results

### Calibration (`n = 480`, 5 held-out ASCEND training speakers)
- **`trust_5s` (5 s windows only) failed closed** (`cutoff = null`, `0/480` asserted): 5-second posteriors alone could not reach the predeclared `≥ 90%` exact-set precision target with `≥ 50` accepted turns.
- **`trust_multiscale`** (`5 s + 2 s + 1 s` windows judging unchanged `v2` proposals) reached `cutoff = 0.8513`, asserting `123/480` (`25.6%` coverage) at `111/123` (`90.2%` exact, `9.8%` selective risk) vs. `v2`'s `279/476` (`58.6%` exact, `41.4%` selective risk). `trust_expanded` reached `cutoff = 0.8521`, asserting `130/480` (`27.1%`) at `117/130` (`90.0%` exact, `10.0%` risk).

### Unseen speakers — `ascend_validation` (`n = 1,130`: `262` `en`, `655` `zh`, `213` `mixed`)

| Policy | Asserted (`cov`) | Exact (`prec` / `risk`) | Wrong Asserted | Errors Flagged | EN Calibrated Match (`tp / fp`) | EN Descriptive Match (`tp / fp`) |
|---|---:|---:|---:|---:|---:|---:|
| `v2` (baseline) | 1,100 (`97.3%`) | 750 (`68.2%` / `31.8%`) | 350 | 30 / 380 | 200 / 85 | 200 / 85 |
| `expanded_only` | 1,100 (`97.3%`) | 760 (`69.1%` / `30.9%`) | 340 | 30 / 370 | 200 / 77 | 200 / 77 |
| `trust_5s` *(failed closed)* | 0 (`0.0%`) | — | 0 | 380 / 380 | 196 / 78 | 200 / 81 |
| `trust_multiscale` *(primary)* | **346 (`30.6%`)** | **314 (`90.8%` / `9.2%`)** | **32** | **348 / 380 (`91.6%`)** | **198 / 70** | **200 / 70** |
| `trust_expanded` | 327 (`28.9%`) | 297 (`90.8%` / `9.2%`) | 30 | 340 / 370 (`91.9%`) | 190 / 66 | 200 / 70 |

- **`trust_multiscale` held the `90%` precision target on unseen speakers**, cutting selective risk from `31.8%` (`v2`) to `9.2%` and catching **`318/350` (`90.9%`)** of `v2`'s wrong assertions (while also flagging `436` `v2`-correct turns; `44.4%` overall flag precision, `318/754 = 42.2%` newly-added flag precision). Even ranked at equal coverage (`top-346` of `v2`-asserted), `trust_multiscale` had `32/346` wrong vs. `37/346` for `trust_5s`.
- **Group breakdown (`trust_multiscale`):** `en` `40/40` exact (`100%`), `zh` `272/275` exact (`98.9%`), `mixed` flagged `182/213` (`85.4%`)—though **`29/31` (`93.5%`)** of the remaining asserted `mixed` turns were still incomplete single-language tags (sub-1s conversational switches that `25 Hz` window pooling still misses). `expanded_only` lifted `mixed` exact proposals from `13/213` to `25/213`; `trust_expanded` scored `6/33` exact on asserted `mixed`.
- **Strict-English routing (`trust_multiscale`):** Directly gating via `assert_language` dropped `en_false_pass` from `85 → 6` (while reducing `en_true_pass` `200 → 40`). At matched English recall (`200` true passes, descriptive cutoff), `trust_multiscale` reduced false English-only passes by **`17.6%` (`85 → 70`)** (`198` true / `70` false at the frozen calibration cutoff `0.3035`).

### Out-of-domain transfer — `fleurs_transfer` (`n = 252`)
- **Nested short-window expansion (`expanded_only` vs. `v2`):** Raised exact proposals from `169/237` (`71.3%`, `68` wrong) to `195/237` (`82.3%`, `42` wrong), lifting `mixed_1s` from `0/48 → 16/48` and `mixed_3s` from `32/48 → 48/48`, at the cost of `2` fewer `mono` exacts (`67 → 65`) and `3` fewer `mixed_6s` exacts (`48 → 45`).
- **Learned trust gate (`trust_multiscale` / `trust_expanded`):** Achieved **`0` wrong assertions** (`11/11 = 100%` exact on `trust_multiscale`, `18/18 = 100%` on `trust_expanded`), flagged `48/48` `mixed_1s` and `12/12` unseen-language clips, and reduced matched-recall English false passes from `8` (`v2`) → `3` (`16/16` true passes; `14` true / `2` false at calibration cutoff)—**but collapsed to `4.4%` (`11/252`) overall coverage**, asserting **`0/68`** on clean `8 s` monolingual FLEURS clips (`max score = 0.794 < 0.851`) and **`0/24`** on `24 s` sparse speech.
- **Root cause (duration confounding):** In the ASCEND training shards, single-language turns average `~2.6 s` (median `~2.1 s`) while mixed turns average `~4.75 s`; the share of mixed turns rises from `5%` (under 1.5 s) to `23%` (1.5–3 s), `37%` (3–5 s) and `56%` (over 5 s). Longer turns therefore disproportionately contain code-switching, which is what makes clip length a shortcut for "this one is wrong" (`wrong = 1`). Including `log_windows` across scales ([`experimental_heads.json`](experimental_heads.json) weights: `+0.718` on `2 s` `log_windows`, `+0.297` on `5 s` `log_windows`) taught the error head to penalize longer clips regardless of posterior stability.
- **Next step before shipping any trust head:** Drop raw duration / `log_windows` features so scoring relies strictly on scale-invariant disagreement, rival peaks, margin, and entropy, and fit/calibrate across mixed clip-length regimes (conversational + sustained speech + sparse beds).

## Reproduce or try locally

Apple Silicon, pinned MLX model snapshot and the project `uv` environment as in the [previous release evaluation](../../docs/evals/PROBE_V2_RELEASE_EVAL.md). Originally run from the repo root (the scripts now live in `archive/trust_pilot/scripts/` and would need their `ROOT`-relative paths adjusted to run again):

```sh
uv run python scripts/experiment_probe_trust_v2.py --predict clip.wav
uv run python scripts/experiment_probe_trust_v2.py --cache /tmp/egemma2-trust-study --out /tmp/repro-trust
```

The first command uses the saved primary head; `proposed` is diagnostic, `asserted` is the actionable list. The second downloads the pinned [ASCEND](https://huggingface.co/datasets/CAiRE/ASCEND) train + validation shards (CC BY-SA 4.0), verifies their SHA-256, and streams prefixes of pinned [FLEURS](https://huggingface.co/datasets/google/fleurs) test archives (CC BY 4.0). Requires roughly 1.2 GB of temporary disk for ASCEND (`rm -rf /tmp/egemma2-trust-study /tmp/egemma2-ascend-test-*.parquet /tmp/egemma2-musdb18-*.zip` to clean temporary caches once finished). Reports contain aggregate metrics and IDs/predictions, no recordings, transcripts, or speaker IDs.

## Measuring complementarity to Gemini

There are no paired Gemini outputs in this study. The diagnostic target uses independent corpus labels, **not Gemini's errors**. To measure marginal value, collect Gemini's blind decisions on the same audio with a fixed model and prompt; report any unavailable responses separately. Map languages to the same taxonomy (e.g. unsupported spoken languages → `other_speech`), and supply one JSONL row per selected case with `case` and `detected_languages`. Exact case IDs are in `decisions.jsonl.gz`; do not give the reference labels or source language metadata to Gemini. This offline scorer never sends audio or calls an API:

```sh
uv run python scripts/score_probe_gemini_pairs.py gemini.jsonl --cohort ascend_validation --model MODEL_VERSION --prompt-id PROMPT_VERSION
```

It counts how often a flag coincides with an actual Gemini error, how often an assertion would **correct** Gemini, and how often overriding Gemini would **break an already-correct decision**. A high error rate for the probe by itself is not evidence of either effect.
