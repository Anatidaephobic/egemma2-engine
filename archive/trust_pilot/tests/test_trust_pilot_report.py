"""Sanity checks on the archived local experiment (no network or tower inference)."""
import gzip
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parents[1]  # archive/trust_pilot
ROOT = HERE.parents[1]
OUT = HERE


def test_pilot_provenance_and_denominators():
    report=json.loads((OUT/'report.json').read_text())
    model=json.loads((OUT/'experimental_heads.json').read_text())
    prov=report['provenance']
    for path,h in [(OUT/'experimental_heads.json',report['heads_sha256']),
                   (OUT/'decisions.jsonl.gz',report['decisions_sha256']),
                   (ROOT/'src/egemma2/assets/audio_lid_probe_v2.npz',prov['probe_sha256']),
                   (HERE/'scripts/probe_language_trust.py',prov['evidence_script_sha256'])]:
        assert sha256(path.read_bytes()).hexdigest()==h
    assert prov==model['provenance']
    with gzip.open(OUT/'decisions.jsonl.gz','rt') as f: rows=[json.loads(line) for line in f]
    assert len({(r['cohort'],r['case']) for r in rows})==len(rows)
    for cohort,policies in report['cohorts'].items():
        rs=[r for r in rows if r['cohort']==cohort]
        for key,summary in policies.items():
            m=summary['all_cases']; accepted=[]; wrong=0
            for r in rs:
                d=r['decisions'][key]
                if d['state']=='assert_language':
                    assert d['asserted']==d['proposed'] and d['asserted'] and 'other_speech' not in d['asserted']
                    accepted.append(r); wrong+=set(d['asserted'])!=set(r['gold'])
                else:
                    assert d['state']=='language_unreliable' and not d['asserted'] and not d['pure_en']
            assert m['n']==len(rs) and m['asserted']==len(accepted) and m['asserted_wrong']==wrong
            assert m['n']==m['flagged_correct']+m['flagged_wrong']+m['asserted_correct']+wrong
            for column in ['english_calibrated_match','english_descriptive_match']:
                op=summary[column]; cutoff=op['operating_point']['cutoff']; passes=[]
                if cutoff is not None:
                    passes=[r for r in rs if r['decisions'][key]['proposed']==['en'] and r['decisions'][key]['score']>=cutoff]
                assert op['true_pass']==sum(r['gold']==['en'] for r in passes)
                assert op['false_pass']==len(passes)-op['true_pass']
                if column=='english_descriptive_match' and op['operating_point']['attainable']:
                    assert op['true_pass']==sum(r['gold']==['en'] and r['native_pure_en'] for r in rs)
