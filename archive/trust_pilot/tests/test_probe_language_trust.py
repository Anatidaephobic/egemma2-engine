"""Tests for experimental decisions, including fail-closed calibration edge cases."""
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
# archived scripts, plus the live scripts/ dir for eval_probe_multilingual_v2
sys.path.insert(0, str(HERE/'scripts'))
sys.path.insert(0, str(HERE.parents[1]/'scripts'))
from probe_language_trust import (decide, english_match, expand, features, fit_error,
                                  precision_cutoff, trust_score, windows)
from experiment_probe_trust_v2 import cutoff_data, metrics
from score_probe_gemini_pairs import paired


def test_tied_operating_points_and_infeasibility():
    # At .8 the tie group must be taken together, so 90% is not reached.
    assert precision_cutoff([0.95,0.8,0.8], [True,True,False],min_support=1) == 0.95
    assert precision_cutoff([0.95,0.8,0.8], [True,True,False],min_support=2) is None
    assert english_match([.7,.7,.3],1) == dict(cutoff=.7,attainable=False,wanted=1,achieved=2)
    assert not english_match([.7],2)['attainable']
    assert english_match([],0)['cutoff'] is None


def test_explicit_flag_does_not_assert_a_language():
    for tags, score, cut in [(['en'],.8,.9), (['en'],.99,None), ([],1,.5), (['en','other_speech'],1,.5)]:
        assert decide(tags, score, cut) == ('language_unreliable', [])
    assert decide(['es','pt'],.9,.9)==('assert_language',['es','pt'])


def test_error_fit_has_correct_sign_and_handles_constant_column():
    x=np.array([[0.,1],[0.,1],[1.,1],[1.,1]])
    m=fit_error(x,[False,False,True,True])
    assert 0 < trust_score(m,x[-1]) < .5 < trust_score(m,x[0]) < 1
    with pytest.raises(ValueError): fit_error(x,[True]*4)


def test_nesting_not_just_agreement_across_unrelated_times():
    assert windows(51,50)==[(0,50),(1,51)]
    p=np.zeros((1,20)); p[0,1]=1
    ps=[p,p,p]
    assert expand(['en'],ps,[[(0,50)],[(10,35)]])==['en','pt']
    assert expand(['en'],ps,[[(0,50)],[(50,75)]])==['en']
    assert expand(['en'],ps,[[(0,12)],[(0,12)]])==['en']
    assert np.isfinite(features(ps, [], None, 75)).all()


def test_rejection_counts_as_a_missed_minority_not_a_success():
    rows=[dict(group='mixed_1s', gold=['pt','en'], native_pure_en=False,
               decisions={'example':dict(state='language_unreliable',proposed=['pt','en'],asserted=[],score=.4,pure_en=False)}),
          dict(group='en',gold=['en'],native_pure_en=True,
               decisions={'example':dict(state='assert_language',proposed=['en'],asserted=['en'],score=.85,pure_en=True)})]
    m=metrics(rows,'example')
    assert m['n']==2 and m['asserted']==1 and m['flagged_correct']==1
    assert m['minority_n']==m['minority_proposed']==1 and m['minority_asserted']==0
    assert m['coverage']==.5 and m['selective_risk']==0 and m['error_capture'] is None
    assert cutoff_data(rows,'example',None)==dict(positives=1,negatives=1,true_pass=1,false_pass=0,
        operating_point=dict(cutoff=.85, attainable=True,wanted=1,achieved=1))


def test_paired_score_distinguishes_rescues_harms_and_flags():
    rows=[dict(case=str(i),gold=['zh'],decisions={'trust_multiscale':dict(state=state,asserted=labels)})
          for i,(state,labels) in enumerate([('assert_language',['zh']), ('assert_language',['de']),
                                             ('language_unreliable',[]),('language_unreliable',[])])]
    gm=[dict(case=str(i),detected_languages=[lang]) for i,lang in enumerate(['en','zh','en','zh'])]
    r=paired(rows,gm)
    assert r['gemini_exact_errors']==2==r['errors_if_use_asserted_probe_else_gemini']
    assert r['overrides_correcting_gemini']==r['overrides_breaking_correct_gemini']==1
    assert r['gemini_error_rate_when_flagged']==.5
    with pytest.raises(ValueError): paired(rows,gm[:-1])
    with pytest.raises(ValueError): paired(rows,gm+gm[:1])
