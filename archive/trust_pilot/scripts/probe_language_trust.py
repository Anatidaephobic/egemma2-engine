"""Experimental exact-language-set error detector. Not used by the production engine."""
from __future__ import annotations

import numpy as np
import mlx.core as mx
from scipy.optimize import minimize
from scipy.special import expit

from egemma2.audio_probe import SILENCE_RMS_THRESHOLD, V2_CLASSES, valid_frame_lengths, waveform_rms

# First two variants keep the *same* proposed tags. The third may add a tag.
VARIANTS = {'trust_5s': (False, False), 'trust_multiscale': (True, False),
            'trust_expanded': (True, True)}
N_LANG = len(V2_CLASSES) - 2  # includes the unnameable other_speech class
SCALE_FEATURES = ('log_windows', 'mean_speech', 'active_ratio', 'max1_mean', 'max1_min',
                  'margin_mean', 'norm_entropy_mean', 'anchor_agreement', 'outside_peak',
                  'weakest_tag_peak', 'posterior_variation')


def windows(n, width):
    if n <= width:
        return [(0, n)]
    tail = n - width
    starts = list(range(0, tail + 1, width // 2))
    if starts[-1] != tail:
        starts.append(tail)
    return [(s, s+width) for s in starts]


def evidence(engine, probe, wave):
    """Original posteriors plus two temporal resolutions from one valid tower output."""
    def silent():
        p = np.zeros((1, len(V2_CLASSES)), dtype=np.float32)
        p[0, -1] = 1
        return [p, p, p], [[(0, 0)], [(0, 0)]], 0

    if waveform_rms(wave) <= SILENCE_RMS_THRESHOLD:
        return silent()
    inputs = engine._processor(audio=[wave], return_tensors='mlx')
    mel = mx.array(inputs['input_features'])
    mask = inputs.get('input_features_mask')
    invalid = ~mx.array(mask).astype(mx.bool_) if mask is not None else mx.zeros(mel.shape[:2], dtype=mx.bool_)
    enc, mask = engine._model.audio_tower(mel, invalid)
    n, = valid_frame_lengths(mask)
    if not n:
        return silent()
    h = enc[0, :n].astype(mx.float32)
    base = probe.window_probabilities(h)
    spans = [windows(n, 50), windows(n, 25)]
    # Many spans coincide on short utterances. Pool each distinct span once.
    unique = list(dict.fromkeys(spans[0] + spans[1]))
    stats = []
    for a, b in unique:
        chunk = h[a:b]
        stats.append(mx.concatenate([chunk.mean(0), mx.sqrt(chunk.var(0) + 1e-6)]))
    w, bias = probe._device_head
    short = mx.softmax(mx.stack(stats) @ w + bias, axis=-1)
    mx.eval(base, short)
    lookup = dict(zip(unique, np.asarray(short), strict=True))
    return [np.asarray(base), *(np.stack([lookup[s] for s in scale]) for scale in spans)], spans, n


def expand(base, ps, spans):
    """Never invent a language just because two windows disagree."""
    tags = list(base)
    for (a, b), p in zip(spans[0], ps[1], strict=True):
        if b-a < 50:  # identical truncated windows aren't independent support
            continue
        k = int(p.argmax())
        if k >= N_LANG-1 or p[k] < 0.75 or V2_CLASSES[k] in tags:
            continue
        if any(a <= x and y <= b and q.argmax() == k and q[k] >= 0.85
               for (x, y), q in zip(spans[1], ps[2], strict=True)):
            tags.append(V2_CLASSES[k])
    return tags


def eligible(tags):
    return bool(tags) and 'other_speech' not in tags


def features(ps, tags, primary, n):
    ids = [V2_CLASSES.index(c) for c in tags]
    anchor = V2_CLASSES.index(primary) if primary is not None else -1
    out = [np.log1p(n/25), len(tags)]
    for p in ps:
        speech = p[:, :N_LANG].sum(1)
        best = np.sort(p, axis=1)
        peaks = p[:, :N_LANG].max(0)
        rival = np.delete(peaks, ids)
        entropy = -(p * np.log(np.maximum(1e-10, p))).sum(1) / np.log(p.shape[1])
        out.extend([np.log1p(len(p)), speech.mean(), (speech >= 0.5).mean(), best[:,-1].mean(),
                    best[:,-1].min(), (best[:,-1]-best[:,-2]).mean(), entropy.mean(),
                    (p.argmax(1) == anchor).mean(), rival.max(initial=0), min(peaks[ids], default=0),
                    np.abs(np.diff(p, axis=0)).sum(1).mean()/2 if len(p)>1 else 0])
    return np.asarray(out, dtype=np.float64)


def proposals(engine, probe, wave):
    ps, spans, n = evidence(engine, probe, wave)
    r = probe.aggregate_windows(ps[0])
    base = list(r.detected_languages)
    augmented = expand(base, ps, spans)
    result = {}
    for name, (multi, extend) in VARIANTS.items():
        tags = augmented if extend else base
        result[name] = (tags, features(ps if multi else ps[:1], tags, r.primary_language, n))
    return dict(base=base, expanded=augmented, en_score=r.p_en_speech,
                pure_en=r.is_pure_english_speech, variants=result)


def fit_error(x, wrong):
    """Ridge logistic head; error=1 means proposed named set mismatches gold."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(wrong, dtype=float)
    if len(np.unique(y)) != 2:
        raise ValueError('Fit requires both correct and incorrect named proposals')
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-5] = 1
    z = (x - mean)/scale

    def objective(v):
        score = z @ v[:-1] + v[-1]
        resid = expit(score) - y
        # Fixed L2 penalty (summed loss); intercept is unpenalized.
        return (np.logaddexp(0, score).sum() - y @ score + 0.5*(v[:-1] @ v[:-1]),
                np.r_[z.T @ resid + v[:-1], resid.sum()])

    ans = minimize(objective, np.zeros(x.shape[1]+1), jac=True, method='L-BFGS-B', options={'maxiter':500})
    if not ans.success:
        raise RuntimeError(ans.message)
    return dict(mean=mean.tolist(), scale=scale.tolist(), coef=ans.x[:-1].tolist(), intercept=float(ans.x[-1]))


def trust_score(head, features):
    return float(expit(-((features - np.array(head['mean'])) / head['scale'] @ head['coef'] + head['intercept'])))


def precision_cutoff(scores, correct, *, target=0.90, min_support=50):
    """Maximize accepted cases at target calibration precision; include ties together."""
    order = np.argsort(-np.asarray(scores))
    s = np.asarray(scores)[order]
    if not len(s):
        return None
    n = np.arange(1, len(s)+1)
    ok = np.cumsum(np.asarray(correct)[order]) >= target*n
    choices = np.flatnonzero(ok & (n >= min_support) & np.r_[s[1:] != s[:-1], True])
    return float(s[choices[-1]]) if len(choices) else None


def english_match(positive_scores, wanted):
    """Rank only singleton-EN proposals. None cutoff means pass none; note feasibility."""
    scores = sorted(positive_scores, reverse=True)
    if wanted == 0:
        return {'cutoff':None, 'attainable':True, 'wanted':0, 'achieved':0}
    cutoff = scores[min(wanted, len(scores))-1] if scores else None
    achieved = sum(s >= cutoff for s in scores) if scores else 0
    return dict(cutoff=cutoff, attainable=achieved==wanted, wanted=wanted, achieved=achieved)


def decide(tags, score, cutoff):
    trusted = eligible(tags) and cutoff is not None and score >= cutoff
    return ('assert_language', list(tags)) if trusted else ('language_unreliable', [])
