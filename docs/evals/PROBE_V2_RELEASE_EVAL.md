# Audio LID probe v2: frozen-weight release evaluation

**Supported by these tests:** language ID for sustained, single-language read speech in the 17 named languages. **Not supported:** reliable tags for brief spontaneous code-switches, a guarantee of English-only content, or reliable singing-versus-accompaniment discrimination. These are results for the probe **on the MLX 8-bit tower**, not standalone waveform classification by the `.npz`.

Artifact SHA-256 `f6998eb2e90f7e56dd54bba21bf523e6aab32f7c0171453675f6458ed45a6cc7`; tower `mlx-community/embeddinggemma-2-8bit` revision `7505ef2f8ddef45efef6d060865f27989b3c9cec`. Single-clip inference on Apple Silicon, default calibrated thresholds, no parameter selection or retraining. No Colab needed. `Exact` means the predicted **set** equals the reference set, not simply that its first label was correct. A strict false pass means `is_pure_english_speech` was true where the reference set was not exactly `{en}`.

## Controlled probes: when does the minority language disappear?

[Case-level FLEURS results and per-language metrics](audio_probe_v2_multilingual.json) · [runner](../../scripts/eval_probe_multilingual_v2.py)

| Condition | Exact tag set | Strict-English false passes / eligible negatives |
|---|---:|---:|
| Eight seconds of one named language, 4 clips per language | 68/68 | 0/64 |
| Eight seconds of one language + 1 s of another | 0/48 | 8/48 |
| Eight seconds + 3 s of another | 27/48 | 2/48 |
| Eight seconds + 6 s of another | 48/48 | 0/48 |
| 3.5 s of English or Portuguese over a 24 s synthetic instrumental bed | 24/24 | 0/12 |
| Unsupported languages (Hungarian, Romanian, Danish), expected only `other_speech` | 8/12 | 0/12 |

In the constructed switches, errors were omissions rather than extra tags. For the 8 English-dominant cases at each duration, **8/8**, **2/8**, and **0/8** passed the strict gate. Sparse results were 8/8 at each of −6, 0 and +6 dB SNR; this tests only two languages and a generated bed. Four bed-only controls returned no language tags.

**Design:** [FLEURS](https://huggingface.co/datasets/google/fleurs) (Conneau et al., CC BY 4.0), pinned official test archives. The runner skips the first 60 valid clips (the trainer's per-named-language test cap), then uses four eligible clips per language. Speech is center-cropped; temporal switch boundaries are known by construction, but a short crop need not consist solely of voiced speech. Six pairs: EN/PT, PT/ES, RU/UK, DE/NL, JA/KO, HI/EN; minority first and last, alternating dominant language across examples. These correlated, reused source clips are a diagnostic, not 144 independent bilingual speakers. Unsupported languages were outside the **probe training taxonomy and catch-all training list**, not necessarily unseen by the pretrained encoder.

## Natural conversation: Mandarin–English

[Case-level ASCEND results](audio_probe_v2_codeswitch.json) · [runner](../../scripts/eval_probe_external_v2.py)

Evaluated **all 1,315** utterances in the [ASCEND](https://huggingface.co/datasets/CAiRE/ASCEND) official test split (Lovenia et al., [paper](https://arxiv.org/abs/2112.06223), CC BY-SA 4.0). Used the corpus utterance labels `mixed`, `en`, `zh`, not predictions or automatic transcription, as reference. This is one language pair, two test speakers, four sessions; utterances are correlated. No transcript or audio is reproduced in the report.

| Reference | Exact tags | Strict-English gate true |
|---|---:|---:|
| Mixed EN + ZH | 17/373 | 50/373 (false passes) |
| English | 191/257 | 182/257 (true passes) |
| Mandarin | 397/685 | 27/685 (false passes) |

On mixed utterances English was tagged in **77/373** and Mandarin in **294/373**. Exact matches: 11/296 at ≤6 s and 6/77 above 6 s. As a sensitivity check, restricting to mixed transcripts with ≥4 Han characters and ≥3 distinct non-filler Latin-word tokens gave 9/88 exact, with 10/88 false strict passes. That heuristic is not a human alignment and cannot exclude every loanword. Neither the published single-label held-out accuracy nor clean concatenation accuracy describes this conversational task.

### Dominant language and `language_confident` (same 1,315 utterances)

The "exact tag set" metric above demands every language in a clip be named. If instead a few borrowed words should simply read as the dominant language, the question is whether `primary_language` is one of the reference languages (for `mixed`, either `en` or `zh`; so `mixed` is an easy target here and the informative rows are the single-language ones). `language_confident` was fixed at its documented rule (named language clears its calibrated threshold, music does not outweigh speech, ≥2 s of speech) **before** this table was computed; nothing was tuned on it. These utterances were already inspected during the release evaluation, so treat this as a diagnostic, not a held-out confirmation.

| Utterance length | n | Dominant language correct (all) | `language_confident` true | Correct when confident | Correct when unsure |
|---|---:|---:|---:|---:|---:|
| < 1.5 s | 547 | 45.7% | 0 (0%) | n/a | 45.7% |
| 1.5–2 s | 148 | 88.5% | 5 (3%) | 100% (5/5) | 88.1% |
| 2–3 s | 211 | 94.3% | 193 (92%) | 99.5% | 38.9% (7/18) |
| 3–5 s | 250 | 99.2% | 240 (96%) | 99.6% | 90.0% (9/10) |
| ≥ 5 s | 159 | 99.4% | 153 (96%) | 100% | 83.3% (5/6) |
| **All** | 1,315 | 75.0% | 591 (45%) | **99.7%** | 54.8% |

Under 1.5 s, which is 42% of this corpus (back-channels such as "yeah"), the flag is never set and the dominant language is right less than half the time, so the abstention is correct there; the 2 s minimum was chosen in advance, and 1.5–2 s clips are conservatively marked unsure even though 88% of them are right. For clips of 2 s or more the flag covers 92–96% with ~99.5% precision. The sub-2 s region is also where the probe saw no training clips (shortest crop 2.0 s), so how much of that gap is inherent and how much is a training-coverage hole is still untested. Detection outputs (detected languages, English gates) and the music labels were verified identical to the earlier saved reports for all 1,315 + 96 cases; only the music label is renamed.

## Music: same track, with and without its vocal stem

[Case-level MUSDB18 results](audio_probe_v2_music.json) · [runner](../../scripts/eval_probe_external_v2.py)

Used the official [`MUSDB18-7-STEMS.zip` sample](https://github.com/sigsep/sigsep-mus-db/releases/tag/v0.4.0) ([MUSDB18, Rafii et al.](https://sigsep.github.io/datasets/musdb.html)). Evaluated test tracks only. For the center 5 s of each sample we required vocal-stem RMS >0.01 in ≥6 of 10 half-second bins and accompaniment RMS >0.01; 48 tracks qualified. Compare original mix to matching accompaniment built from drums, bass, and other stems. Vocal-stem activity is stronger ground truth than a genre label, though not hand-verification of every excerpt; stem bleed is possible.

| Input | Expected label | Correct | Tagged as speech |
|---|---|---:|---:|
| Original vocal-active mix | `music` | 47/48 | 0/48 |
| Same passage, accompaniment only | `non_speech` | 0/48 | 0/48 |

All 48 accompaniments were called `music`. The model rejected spoken language on these examples but **did not distinguish the presence of vocals**. This is consistent with training from genre proxies; it does not by itself establish the causal feature. The class is stored as `music_vocals` in the frozen `.npz` taxonomy, but the API now exposes it only as generic `music` (`label`, `has_music`, `music_ratio`, `p_music`); this evaluation is why. MUSDB18 has its own research-use terms and track rights; no source audio is included or licensed here.

## Reproduce

Use the project's locked `uv` environment on Apple Silicon, `ffmpeg`, and the pinned model snapshot above in the local HF cache. Both external data files are verified against their SHA-256 before inference. The multilingual runner streams pinned FLEURS test archive prefixes; the external runner needs only the two files below. Reports include per-case predictions and denominators. Do not redistribute the recordings.

```sh
uv run python scripts/eval_probe_multilingual_v2.py
uv run curl -fL 'https://huggingface.co/datasets/CAiRE/ASCEND/resolve/737e9800ae31be9932ba8464c80366559bd28424/main/test-00000-of-00001.parquet' -o /tmp/ascend-test.parquet
uv run curl -fL 'https://github.com/sigsep/sigsep-mus-db/releases/download/v0.4.0/MUSDB18-7-STEMS.zip' -o /tmp/musdb18-7.zip
uv run python scripts/eval_probe_external_v2.py --ascend /tmp/ascend-test.parquet --musdb /tmp/musdb18-7.zip
```

## Before broad release claims

Use these as **regression/diagnostic** sets once viewed; reserve fresh speakers, language pairs, and tracks for confirmation after changes. Remaining work: (1) a stress test on minutes-long real recordings, chunked into silence-trimmed 30 s windows, plus an accuracy-vs-length curve below 2 s (the probe was never trained on clips shorter than 2 s); (2) natural-switch evaluation beyond Mandarin–English. A learned abstention head was tried and archived (see [archive/trust_pilot](../../archive/trust_pilot/README.md)); the shipped `language_confident` flag is a plain rule. Do not claim that a `0.65` threshold guarantees 98% precision on new domains. The [original training report](../audio_lid_report_v2.json) describes a different, single-label task.
