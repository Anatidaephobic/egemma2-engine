"""Run the predeclared local language-trust pilot, or try its experimental router."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
import platform
import tarfile

import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
import requests
from scipy.io import wavfile

from egemma2.audio_probe import get_audio_probe, V2_PROBE_PATH
from egemma2.engine import EmbeddingEngine, load_audio_input, resolve_local_model_path
from eval_probe_multilingual_v2 import CONFIGS, MODEL, MODEL_REV, N, REV, SR, cases, crop, digest, rms
from probe_language_trust import (SCALE_FEATURES, VARIANTS, decide, eligible, english_match,
                                  fit_error, precision_cutoff, proposals, trust_score)

ASCEND_REV = '737e9800ae31be9932ba8464c80366559bd28424'
FILES = {'train-00000-of-00003': '3d66ba76f324e0711b779cfb01ee4e772a24a929e1d77a2063cde0506f75976f',
         'train-00001-of-00003': '569f84f771c3637ca8535bd35e10e62feed2c240833534711909a9c04f51e589',
         'train-00002-of-00003': 'aa76b7ef4a74ff111fd1d2573d0b69e6b6f901df6054618d8e5658a7a394523e',
         'validation-00000-of-00001':'3bdec53d2abfd3dd4f0d86a6df4e27e60f20660edc9b66055ae0ef8ec05cf7e2'}
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT/'docs/evals/trust_pilot'
PAIRS = [('en','es'), ('fr','it'), ('hi','ar'), ('pl','ru'), ('en','de'), ('ko','zh')]
PROBE_SHA = 'f6998eb2e90f7e56dd54bba21bf523e6aab32f7c0171453675f6458ed45a6cc7'


def save(path, item):
    path.write_text(json.dumps(item, indent=1, sort_keys=True, allow_nan=False) + '\n')


def fingerprint(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def get_shard(cache, key):
    name = key+'.parquet'
    target = cache/name
    if not target.exists():
        url = f'https://huggingface.co/datasets/CAiRE/ASCEND/resolve/{ASCEND_REV}/main/{name}'
        partial = target.with_suffix('.part')
        with requests.get(url, stream=True, timeout=(15,60)) as r, partial.open('wb') as f:
            r.raise_for_status()
            for b in r.iter_content(2**20): f.write(b)
        if fingerprint(partial) != FILES[key]: raise ValueError(f'SHA mismatch: {name}')
        partial.replace(target)
    elif fingerprint(target) != FILES[key]: raise ValueError(f'SHA mismatch: {name}')
    return target


def ordered(x):
    return digest(f'language-trust-v1:{x}'.encode())


def get_partition(cache):
    files = [get_shard(cache,k) for k in FILES]
    meta = defaultdict(list)
    held = set()
    for p in files:
        for row in pq.read_table(p, columns=['id','original_speaker_id','duration']).to_pylist():
            if not 0 < row['duration'] <= 30: continue
            if p.name.startswith('train'): meta[row['original_speaker_id']].append(row['id'])
            else: held.add(row['original_speaker_id'])
    assert not held & meta.keys()
    speakers = sorted(meta, key=ordered)
    cal = set(speakers[::4])
    part = {}
    for spk, ids in meta.items():
        group = 'cal' if spk in cal else 'fit'
        for i in sorted(ids,key=ordered)[:96 if group=='cal' else 80]:
            if i in part: raise ValueError('duplicate training ID')
            part[i] = group
    return files, part, {'fit':len(speakers)-len(cal), 'cal':len(cal), 'validation':len(held)}


def turns(files, part, split, seen):
    for p in files:
        if p.name.startswith('train') != (split in ('fit','cal')): continue
        for batch in pq.ParquetFile(p).iter_batches(batch_size=12,columns=['id','original_speaker_id','language','duration','audio']):
            for r in batch.to_pylist():
                if not 0 < r['duration'] <= 30 or (split in ('fit','cal') and part.get(r['id'])!=split): continue
                raw = r['audio']['bytes']
                h = digest(raw)
                if seen.setdefault(h,split) != split: raise ValueError('Waveform crosses partitions')
                sr, x = wavfile.read(io.BytesIO(raw))
                assert sr == SR and x.ndim == 1 and x.dtype == np.int16
                gold = {'en':['en'], 'zh':['zh'], 'mixed':['en','zh']}[r['language']]
                yield (f'{split}:{r["id"]}', r['language'], gold, x.astype(np.float32)/32768)


def fresh_bank():
    prev = json.loads((ROOT/'docs/evals/audio_probe_v2_multilingual.json').read_text())['sources']
    def fetch(item):
        lang, cfg = item
        last = prev[lang][-1]
        picked, found = [], False
        url = f'https://huggingface.co/datasets/google/fleurs/resolve/{REV}/data/{cfg}/audio/test.tar.gz'
        with requests.get(url,stream=True,timeout=(10,45)) as r:
            r.raise_for_status()
            with tarfile.open(fileobj=r.raw, mode='r|gz') as tar:
                for m in tar:
                    if not m.isfile() or not m.name.endswith('.wav'): continue
                    if m.name!=last['member'] and not found: continue
                    if m.size > 16*1024**2: raise ValueError(m.name)
                    with tar.extractfile(m) as f: raw = f.read()
                    h = digest(raw)
                    if not found:
                        assert h == last['sha256']
                        found = True
                        continue
                    sr, w = wavfile.read(io.BytesIO(raw))
                    assert sr==SR and w.ndim==1
                    if w.dtype.kind=='i': w=w.astype(np.float32)/float(-np.iinfo(w.dtype).min)
                    else: assert w.dtype.kind=='f'
                    w=w[:12*SR].astype(np.float32)
                    if len(w)<8*SR or not np.isfinite(w).all() or rms(w)<=0.003: continue
                    picked.append((w,dict(member=m.name,sha256=h,config=cfg)))
                    if len(picked)==N: break
        if len(picked)!=N: raise ValueError(f'Short FLEURS stream: {lang}')
        return lang,picked
    with ThreadPoolExecutor(3) as pool: bank=dict(pool.map(fetch,CONFIGS.items()))
    hashes=[s['sha256'] for clips in bank.values() for _,s in clips]
    assert len(hashes)==len(set(hashes)) and not set(hashes)&{s['sha256'] for clips in prev.values() for s in clips}
    return bank


def stress(bank):
    for group, name, gold, x in cases(bank):
        if not group.startswith('mixed_'): yield name,group,gold,x
    for i in range(N):
        for a,b in PAIRS:
            major,minor=(a,b) if i%2==0 else (b,a)
            for seconds in (1,3,6):
                x,y=crop(bank[major][i][0],8),crop(bank[minor][i][0],seconds)
                for first in (True,False):
                    yield (f'{major}{i}+{minor}{i}:{seconds}:minor_first={first}',f'mixed_{seconds}s',
                           [major,minor],np.concatenate([y,x] if first else [x,y]))


def extract(engine, probe, dataset):
    rows=[]
    for i,(name,group,gold,wave) in enumerate(dataset):
        row=proposals(engine,probe,wave)
        row.update(case=name,group=group,gold=gold,seconds=round(len(wave)/SR,4))
        if i<2:
            direct,=engine.classify_audio([wave])
            assert row['base']==direct.detected_languages and row['pure_en']==direct.is_pure_english_speech
            assert abs(row['en_score']-direct.p_en_speech)<2e-4
        rows.append(row)
        if i%16==0: mx.clear_cache()
        if (i+1)%250==0: print(f'  {i+1} clips', flush=True)
    return rows


def correctness(tags,gold):
    return eligible(tags) and set(tags)==set(gold)


def predict_row(row, heads):
    pred={}
    for name in ('v2','expanded_only',*VARIANTS):
        if name in heads:
            tags,x=row['variants'][name]
            score=trust_score(heads[name],x) if eligible(tags) else 0.0
            cutoff=heads[name]['assertion_cutoff']
        else:
            tags=row['expanded'] if name=='expanded_only' else row['base']
            score=row['en_score']  # used only for the matched EN comparison
            cutoff=0
        state,accepted=decide(tags,score,cutoff)
        pred[name]=dict(proposed=tags, asserted=accepted, state=state, score=score,
                        pure_en=bool(accepted==['en'] and row['pure_en']))
    return pred


def cutoff_data(rows, name, spec):
    scores=[r['decisions'][name]['score'] for r in rows if r['gold']==['en'] and r['decisions'][name]['proposed']==['en']]
    if spec is None:
        spec=english_match(scores,sum(r['native_pure_en'] and r['gold']==['en'] for r in rows))
    def passes(r):
        d=r['decisions'][name]
        return spec['cutoff'] is not None and d['proposed']==['en'] and d['score']>=spec['cutoff']
    pos=sum(r['gold']==['en'] for r in rows)
    return dict(operating_point=spec, positives=pos, negatives=len(rows)-pos,
                true_pass=sum(passes(r) and r['gold']==['en'] for r in rows),
                false_pass=sum(passes(r) and r['gold']!=['en'] for r in rows))


def score_rows(rows,heads):
    return [dict(case=r['case'],group=r['group'],gold=r['gold'],seconds=r['seconds'],native_pure_en=r['pure_en'],
                 decisions=predict_row(r,heads)) for r in rows]


def fit(rows, cal, provenance):
    heads={}
    for name in VARIANTS:
        sample=[(tags,x,r['gold']) for r in rows for tags,x in [r['variants'][name]] if eligible(tags)]
        head=fit_error([x for _,x,_ in sample],[not correctness(t,g) for t,_,g in sample])
        checks=[(trust_score(head,x),correctness(t,r['gold'])) for r in cal for t,x in [r['variants'][name]] if eligible(t)]
        cutoff=precision_cutoff(*zip(*checks,strict=True))
        head.update(assertion_cutoff=cutoff,fit_eligible=len(sample),fit_errors=sum(not correctness(t,g) for t,_,g in sample))
        heads[name]=head
    cal_rows=score_rows(cal,heads)
    names=list(cal_rows[0]['decisions'])
    match={n:cutoff_data(cal_rows,n,None)['operating_point'] for n in names}
    return dict(heads=heads, english_calibration=match, primary='trust_multiscale', provenance=provenance),cal_rows


def metrics(rows,name):
    m=Counter()
    for r in rows:
        d=r['decisions'][name]; g=r['gold']; ok=correctness(d['proposed'],g); trusted=d['state']=='assert_language'
        m.update(n=1, asserted=int(trusted), proposed_correct=int(ok), asserted_correct=int(trusted and ok),
                 asserted_wrong=int(trusted and not ok), flagged_wrong=int(not trusted and not ok),
                 flagged_correct=int(not trusted and ok), mono_en=int(g==['en']),
                 en_true_pass=int(d['pure_en'] and g==['en']), en_false_pass=int(d['pure_en'] and g!=['en']))
        if r['group'].startswith('mixed_'):
            m.update(minority_n=1, minority_proposed=int(g[1] in d['proposed']), minority_asserted=int(g[1] in d['asserted']))
    def ratio(a,b): return round(a/b,5) if b else None
    return dict(**m, coverage=ratio(m['asserted'],m['n']), selective_risk=ratio(m['asserted_wrong'],m['asserted']),
                error_capture=ratio(m['flagged_wrong'],m['n']-m['proposed_correct']),
                flag_precision=ratio(m['flagged_wrong'],m['n']-m['asserted']))


def summary(rows,model):
    return {name:dict(all_cases=metrics(rows,name),
                      by_group={g:metrics([r for r in rows if r['group']==g],name) for g in sorted({r['group'] for r in rows})},
                      english_calibrated_match=cutoff_data(rows,name,model['english_calibration'][name]),
                      english_descriptive_match=cutoff_data(rows,name,None)) for name in rows[0]['decisions']}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache',type=Path,default=Path('/tmp/egemma2-trust-study'))
    ap.add_argument('--out',type=Path,default=DEFAULT_OUT)
    ap.add_argument('--predict',type=Path,help='Apply the saved primary candidate, without refitting.')
    args=ap.parse_args()
    model_path=args.out/'experimental_heads.json'
    assert fingerprint(V2_PROBE_PATH)==PROBE_SHA
    snapshot=resolve_local_model_path(MODEL)
    if snapshot.name!=MODEL_REV: raise RuntimeError(f'Unexpected tower: {snapshot}')
    engine=EmbeddingEngine(model_id=str(snapshot),probe_path=V2_PROBE_PATH,mode='audio_only')
    probe=get_audio_probe(str(V2_PROBE_PATH))
    try:
        if args.predict:
            model=json.loads(model_path.read_text()); prov=model['provenance']
            assert (prov['probe_sha256'],prov['model_revision'],prov['evidence_script_sha256'])==(PROBE_SHA,MODEL_REV,fingerprint(Path(__file__).with_name('probe_language_trust.py')))
            d=predict_row(proposals(engine,probe,load_audio_input(args.predict)),model['heads'])[model['primary']]
            print(json.dumps(d,indent=2)); return
        args.out.mkdir(parents=True,exist_ok=True); args.cache.mkdir(parents=True,exist_ok=True)
        files,part,speakers=get_partition(args.cache)
        seen={}
        print('Fitting speakers...',flush=True)
        train=extract(engine,probe,turns(files,part,'fit',seen))
        print('Calibration speakers...',flush=True)
        cal=extract(engine,probe,turns(files,part,'cal',seen))
        provenance=dict(probe_sha256=PROBE_SHA,model=MODEL,model_revision=MODEL_REV,ascend_revision=ASCEND_REV,
                        ascend_files=FILES,split_speaker_counts=speakers,split_n={'fit':len(train),'cal':len(cal)},
                        scale_features=SCALE_FEATURES,variants=VARIANTS,
                        fit_manifest_sha256=digest('\n'.join(r['case'] for r in train).encode()),
                        cal_manifest_sha256=digest('\n'.join(r['case'] for r in cal).encode()),
                        runner_sha256=fingerprint(Path(__file__)),evidence_script_sha256=fingerprint(Path(__file__).with_name('probe_language_trust.py')),
                        versions={s:version(s) for s in ('mlx','mlx-vlm','numpy','scipy','pyarrow')},platform=platform.machine())
        model,cal_rows=fit(train,cal,provenance)
        save(model_path,model)  # freeze thresholds and heads before extracting evaluation evidence
        print('Frozen. New ASCEND validation speakers...',flush=True)
        blind=score_rows(extract(engine,probe,turns(files,part,'validation',seen)), model['heads'])
        print('New FLEURS transfer mixtures...',flush=True)
        bank=fresh_bank()
        transfer=score_rows(extract(engine,probe,stress(bank)),model['heads'])
        groups={'calibration':cal_rows,'ascend_validation':blind,'fleurs_transfer':transfer}
        report=dict(provenance=provenance,heads_sha256=fingerprint(model_path),fleurs_revision=REV,
                    fleurs_sources={l:[s for _,s in entries] for l,entries in bank.items()},
                    cohorts={g:summary(rs,model) for g,rs in groups.items()})
        path=args.out/'decisions.jsonl.gz'
        with gzip.GzipFile(filename=str(path),mode='wb',mtime=0) as f:
            for g, rows in groups.items():
                for row in rows: f.write((json.dumps(dict(cohort=g,**row),allow_nan=False)+'\n').encode())
        report['decisions_sha256']=fingerprint(path)
        save(args.out/'report.json',report)
        for g, rs in groups.items():
            print(g,len(rs),{n:(metrics(rs,n)['asserted'],metrics(rs,n)['asserted_wrong']) for n in rs[0]['decisions']},flush=True)
    finally: engine.unload()


if __name__=='__main__': main()
