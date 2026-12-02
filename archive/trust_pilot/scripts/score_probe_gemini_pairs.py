"""Score an existing complete set of Gemini outputs against the trust pilot; never calls an API.

Each input JSONL row must be {"case": "...", "detected_languages": ["en", ...]}.
Use normalized codes in the probe taxonomy, [] for no language decision. Do not
map Gemini transport failures to []; fix the run or report it separately.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from egemma2.audio_probe import V2_CLASSES


def paired(probe_rows, gemini_rows, variant='trust_multiscale'):
    predicted = {}
    for row in gemini_rows:
        key, langs = row['case'], row['detected_languages']
        if key in predicted or not isinstance(langs, list) or not all(isinstance(s,str) for s in langs):
            raise ValueError('Duplicate case or invalid language set')
        if len(set(langs))!=len(langs) or not set(langs).issubset(V2_CLASSES[:-2]):
            raise ValueError('Normalize languages to the probe taxonomy before scoring')
        predicted[key] = set(langs)
    ids = {r['case'] for r in probe_rows}
    if not ids or len(ids)!=len(probe_rows) or ids!=predicted.keys():
        raise ValueError('Expected exactly one Gemini row for every case in the selected cohort')
    n=len(ids); gemini_errors=flags=flagged_gemini_errors=rescues=regressions=both_wrong_asserted=0
    for row in probe_rows:
        ref=set(row['gold']); gm=predicted[row['case']]; decision=row['decisions'][variant]
        err=gm!=ref; gemini_errors+=err
        if decision['state']=='language_unreliable':
            flags+=1; flagged_gemini_errors+=err
        else:
            right=set(decision['asserted'])==ref
            rescues+=err and right
            regressions+=not err and not right
            both_wrong_asserted+=err and not right
    def rate(a,b): return a/b if b else None
    return dict(n=n, gemini_exact_errors=gemini_errors, gemini_error_rate=rate(gemini_errors,n),
                probe_flagged=flags, flagged_gemini_errors=flagged_gemini_errors,
                gemini_error_rate_when_flagged=rate(flagged_gemini_errors,flags),
                fraction_of_gemini_errors_flagged=rate(flagged_gemini_errors,gemini_errors),
                overrides_correcting_gemini=rescues, overrides_breaking_correct_gemini=regressions,
                both_wrong_on_asserted=both_wrong_asserted,
                errors_if_use_asserted_probe_else_gemini=gemini_errors-rescues+regressions)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('gemini_jsonl',type=Path)
    ap.add_argument('--cohort',required=True,choices=['ascend_validation','fleurs_transfer'])
    ap.add_argument('--decisions',type=Path,default=Path('docs/evals/trust_pilot/decisions.jsonl.gz'))
    ap.add_argument('--model',required=True,help='Exact Gemini model/version used to produce the supplied rows')
    ap.add_argument('--prompt-id',required=True,help='Prompt version or digest; no transcript or API key required')
    args=ap.parse_args()
    with gzip.open(args.decisions,'rt') as f:
        rows=[r for line in f if (r:=json.loads(line))['cohort']==args.cohort]
    with args.gemini_jsonl.open() as f: result=paired(rows,(json.loads(l) for l in f if l.strip()))
    with args.gemini_jsonl.open('rb') as f: source_hash=hashlib.file_digest(f,'sha256').hexdigest()
    print(json.dumps(dict(model=args.model,prompt_id=args.prompt_id,cohort=args.cohort,
                          gemini_file_sha256=source_hash,metrics=result),indent=2))


if __name__=='__main__': main()
