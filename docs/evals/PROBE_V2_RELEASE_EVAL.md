# Audio LID probe v2: frozen-weight release evaluation

**Supported by these tests:** telling the language of long stretches of read speech in one language, for the 17 named languages. **Not supported:** reliable tags for short, natural switches between languages; a guarantee that content is English-only; or reliably telling singing apart from the backing music. These results are for the probe **running on the MLX 8-bit tower**. They are not for the `.npz` classifying raw waveforms on its own.

Artifact SHA-256 `f6998eb2e90f7e56dd54bba21bf523e6aab32f7c0171453675f6458ed45a6cc7`; tower `mlx-community/embeddinggemma-2-8bit` revision `7505ef2f8ddef45efef6d060865f27989b3c9cec`. Each clip was run on its own on Apple Silicon, with the default calibrated thresholds. There was no parameter selection and no retraining. Colab was not needed. `Exact` means the predicted **set** of languages equals the reference set. It does not just mean the first label was right. A strict false pass means `is_pure_english_speech` was true when the reference set was not exactly `{en}`.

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

In the built language-switch clips, the errors were missed languages, not extra tags. For the 8 English-dominant cases at each length, **8/8**, **2/8**, and **0/8** passed the strict gate. The sparse-speech cases scored 8/8 at each of −6, 0 and +6 dB SNR. This tests only two languages and a generated background. Four controls with only the background returned no language tags.

**Design:** [FLEURS](https://huggingface.co/datasets/google/fleurs) (Conneau et al., CC BY 4.0), using the pinned official test archives. The runner skips the first 60 valid clips (the trainer's test cap for each named language). It then uses four eligible clips per language. Speech is cropped from the center. The switch points are known because the clips were built that way. But a short crop may not be all voiced speech. Six pairs: EN/PT, PT/ES, RU/UK, DE/NL, JA/KO, HI/EN. The minority language comes first and last, and the dominant language alternates across examples. These source clips are reused and related to each other. So this is a diagnostic, not 144 independent bilingual speakers. The unsupported languages were outside the **probe's training classes and the catch-all training list**. The pretrained encoder may still have heard them.

## Natural conversation: Mandarin–English

[Case-level ASCEND results](audio_probe_v2_codeswitch.json) · [runner](../../scripts/eval_probe_external_v2.py)

Evaluated **all 1,315** utterances in the [ASCEND](https://huggingface.co/datasets/CAiRE/ASCEND) official test split (Lovenia et al., [paper](https://arxiv.org/abs/2112.06223), CC BY-SA 4.0). The reference was the corpus's own utterance labels `mixed`, `en`, `zh`, not predictions or automatic transcripts. This is one language pair, two test speakers and four sessions, so the utterances are related to each other. The report does not reproduce any transcript or audio.

| Reference | Exact tags | Strict-English gate true |
|---|---:|---:|
| Mixed EN + ZH | 17/373 | 50/373 (false passes) |
| English | 191/257 | 182/257 (true passes) |
| Mandarin | 397/685 | 27/685 (false passes) |

On mixed utterances, English was tagged in **77/373** and Mandarin in **294/373**. Exact matches: 11/296 at ≤6 s and 6/77 above 6 s. As a sensitivity check, the test kept only mixed transcripts with ≥4 Han characters and ≥3 distinct non-filler Latin-word tokens. This gave 9/88 exact, with 10/88 false strict passes. That filter is a rough rule, not a human alignment, and it cannot rule out every loanword. Neither the published single-label held-out accuracy nor the accuracy on clean joined clips describes this conversational task.

### Dominant language and `language_confident` (same 1,315 utterances)

The "exact tag set" metric above requires every language in a clip to be named. But a few borrowed words might better count as just the dominant language. Then the question is whether `primary_language` is one of the reference languages. For `mixed`, that is either `en` or `zh`, so `mixed` is an easy target here. The single-language rows are the ones that tell you something. `language_confident` was fixed at its documented rule (named language clears its calibrated threshold, music does not outweigh speech, ≥2 s of speech) **before** this table was computed. Nothing was tuned on it. These utterances had already been looked at during the release evaluation. So treat this as a diagnostic, not a held-out confirmation.

| Utterance length | n | Dominant language correct (all) | `language_confident` true | Correct when confident | Correct when unsure |
|---|---:|---:|---:|---:|---:|
| < 1.5 s | 547 | 45.7% | 0 (0%) | n/a | 45.7% |
| 1.5–2 s | 148 | 88.5% | 5 (3%) | 100% (5/5) | 88.1% |
| 2–3 s | 211 | 94.3% | 193 (92%) | 99.5% | 38.9% (7/18) |
| 3–5 s | 250 | 99.2% | 240 (96%) | 99.6% | 90.0% (9/10) |
| ≥ 5 s | 159 | 99.4% | 153 (96%) | 100% | 83.3% (5/6) |
| **All** | 1,315 | 75.0% | 591 (45%) | **99.7%** | 54.8% |

Under 1.5 s, which is 42% of this corpus (short replies such as "yeah"), the flag is never set. The dominant language is right less than half the time there, so holding back is correct. The 2 s minimum was chosen in advance. Clips of 1.5–2 s are marked unsure to be safe, even though 88% of them are right. For clips of 2 s or more, the flag covers 92–96% of clips at ~99.5% precision. The probe also saw no training clips under 2 s (the shortest crop was 2.0 s). So it is still untested how much of that gap is built in and how much comes from missing training data. The detection outputs (detected languages, English gates) and the music labels were checked to be identical to the earlier saved reports for all 1,315 + 96 cases. Only the music label is renamed.

## Music: same track, with and without its vocal stem

[Case-level MUSDB18 results](audio_probe_v2_music.json) · [runner](../../scripts/eval_probe_external_v2.py)

Used the official [`MUSDB18-7-STEMS.zip` sample](https://github.com/sigsep/sigsep-mus-db/releases/tag/v0.4.0) ([MUSDB18, Rafii et al.](https://sigsep.github.io/datasets/musdb.html)). Only test tracks were evaluated. For the center 5 s of each sample, the test required vocal-stem RMS >0.01 in ≥6 of 10 half-second bins, and accompaniment RMS >0.01. 48 tracks met this. Each original mix is compared with the matching accompaniment, built from the drums, bass, and other stems. Vocal-stem activity is better ground truth than a genre label. But it is not a hand check of every excerpt, and sound from one stem may leak into another.

| Input | Expected label | Correct | Tagged as speech |
|---|---|---:|---:|
| Original vocal-active mix | `music` | 47/48 | 0/48 |
| Same passage, accompaniment only | `non_speech` | 0/48 | 0/48 |

All 48 accompaniments were called `music`. The model rejected spoken language on these examples, but it **did not tell whether vocals were present**. This fits with training on genre as a stand-in for vocals. On its own, it does not prove which feature the model relies on. The class is stored as `music_vocals` in the frozen `.npz` class list. But the API now shows it only as generic `music` (`label`, `has_music`, `music_ratio`, `p_music`), and this evaluation is why. MUSDB18 has its own research-use terms and track rights. No source audio is included or licensed here.

## Reproduce

Use the project's locked `uv` environment on Apple Silicon, `ffmpeg`, and the pinned model snapshot above in the local HF cache. Both external data files are checked against their SHA-256 before inference. The multilingual runner streams the start of the pinned FLEURS test archives. The external runner needs only the two files below. Reports include the predictions and denominators for each case. Do not redistribute the recordings.

```sh
uv run python scripts/eval_probe_multilingual_v2.py
uv run curl -fL 'https://huggingface.co/datasets/CAiRE/ASCEND/resolve/737e9800ae31be9932ba8464c80366559bd28424/main/test-00000-of-00001.parquet' -o /tmp/ascend-test.parquet
uv run curl -fL 'https://github.com/sigsep/sigsep-mus-db/releases/download/v0.4.0/MUSDB18-7-STEMS.zip' -o /tmp/musdb18-7.zip
uv run python scripts/eval_probe_external_v2.py --ascend /tmp/ascend-test.parquet --musdb /tmp/musdb18-7.zip
```

## Before broad release claims

Once you have looked at these sets, use them only as **regression/diagnostic** checks. Keep fresh speakers, language pairs, and tracks aside to confirm results after changes. Work still to do: (1) a stress test on real recordings that are minutes long, cut into silence-trimmed 30 s windows, plus an accuracy-vs-length curve below 2 s (the probe was never trained on clips shorter than 2 s); (2) tests of natural language switches beyond Mandarin–English. A learned abstention head was tried and archived (see [archive/trust_pilot](../../archive/trust_pilot/README.md)). The shipped `language_confident` flag is a plain rule. Do not claim that a `0.65` threshold guarantees 98% precision on new domains. The [original training report](../audio_lid_report_v2.json) describes a different, single-label task.
