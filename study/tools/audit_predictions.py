"""Verify authorized evaluator outputs without changing inputs or publishing text."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

METHODS=('original_direct','original_transfer','sharedfocus_direct','sharedfocus_transfer')
TRAIN=('naturalistic','constrained','mixed')
STYLES=('naturalistic','constrained')

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def distance(a,b):
    previous=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        current=[i]
        for j,y in enumerate(b,1):
            current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+(x!=y)))
        previous=current
    return previous[-1]

def counts(rows):
    totals=[0,0,0,0]
    for r in rows:
        ref,hyp=r['reference'].strip(),r['prediction'].strip()
        if not ref:raise ValueError('Empty reference: do not silently exclude recordings')
        totals=[x+y for x,y in zip(totals,[distance(ref,hyp),len(ref),distance(ref.split(),hyp.split()),len(ref.split())])]
    if not rows or not totals[1] or not totals[3]:raise ValueError('Undefined corpus rate')
    return totals

def read_predictions(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]

def repeats(text):
    """Diagnostic exact adjacent runs; not a hallucination classifier."""
    words=text.split();best=(0,0)
    for period in range(1,7):
        for start in range(len(words)-period*3+1):
            phrase=words[start:start+period];run=1
            while words[start+run*period:start+(run+1)*period]==phrase:run+=1
            if run>=3 and period*run>=8 and period*run>best[0]:best=(period*run,run)
    return best

def audit(raw,seed,primary=None):
    protocol=json.loads((raw/'frozen_protocol.json').read_text())
    if protocol.get('evaluation_seed',protocol['primary_seed'])!=seed or protocol['primary_seed']!=42:
        raise ValueError('Unexpected seed role')
    expected=json.loads((Path(__file__).resolve().parents[1]/'protocol.json').read_text())
    if protocol['decoding']!=expected['decoding'] or protocol['test_manifests']!=expected['frozen_test_manifests']:
        raise ValueError('Frozen test/decoding protocol differs')
    if seed==43 and primary is None:raise ValueError('Seed 43 requires --primary-dir reference comparison')
    source=primary if primary is not None else raw
    refs={s:[r['reference'] for r in read_predictions(source/f'original_direct_train-mixed_test-{s}_predictions.jsonl')] for s in STYLES}
    summary=json.loads((raw/'summary.json').read_text());balanced=json.loads((raw/'balanced_summary.json').read_text())
    names=[f'{m}_train-{t}_test-{s}' for m in METHODS for t in TRAIN for s in STYLES]
    if len(summary)!=24 or {r['evaluation'] for r in summary}!=set(names):raise ValueError('Expected 24 unique evaluations')
    byname={r['evaluation']:r for r in summary};result=[];flags=[]
    for name in names:
        style=name.rsplit('_test-',1)[1];rows=read_predictions(raw/f'{name}_predictions.jsonl')
        if len(rows)!=(398 if style=='naturalistic' else 210):raise ValueError('Recording count changed')
        if [r['row_index'] for r in rows]!=list(range(len(rows))):raise ValueError('Row indices changed')
        if [r['reference'] for r in rows]!=refs[style]:raise ValueError('Reference/order mismatch')
        ce,chars,we,words=counts(rows);cer,wer=ce/chars,we/words
        for record in [json.loads((raw/f'{name}_metrics.json').read_text()),byname[name]]:
            if abs(cer-record['cer'])>1e-12 or abs(wer-record['wer'])>1e-12 or record['num_examples']!=len(rows):
                raise ValueError(f'Metric mismatch: {name}')
        result.append(dict(seed=seed,evaluation=name,n=len(rows),cer=cer,wer=wer,character_edits=ce,reference_characters=chars,word_edits=we,reference_words=words))
        for row in rows:
            repeated_tokens,run=repeats(row['prediction']);literal=row['prediction'].count('that is')
            if repeated_tokens or literal>=3 or (style=='constrained' and row['row_index']==54):
                flags.append(dict(seed=seed,evaluation=name,row_index=row['row_index'],character_edits=distance(row['reference'].strip(),row['prediction'].strip()),prediction_characters=len(row['prediction'].strip()),literal_phrase_occurrences=literal,max_exact_repeated_tokens=repeated_tokens,adjacent_phrase_count=run))
    if len(balanced)!=12 or len({(r['strategy'],r['training_style']) for r in balanced})!=12:
        raise ValueError('Expected 12 unique style means')
    for m in METHODS:
        for t in TRAIN:
            b=next(r for r in balanced if (r['strategy'],r['training_style'])==(m,t))
            pair=[r for r in result if r['evaluation'].startswith(f'{m}_train-{t}_test-')]
            if any(abs(sum(r[k] for r in pair)/2-b['balanced_'+k])>1e-12 for k in ['cer','wer']):raise ValueError('Style mean mismatch')
    return result,flags

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir',type=Path,required=True);parser.add_argument('--seed',type=int,choices=[42,43],required=True)
    parser.add_argument('--primary-dir',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();raw=args.results_dir.resolve();out=args.output.resolve()
    if out==raw or out.is_relative_to(raw):raise ValueError('Write audits outside the official result directory')
    inputs=[p for p in raw.iterdir() if p.suffix in ['.json','.jsonl']]
    before={p.name:digest(p) for p in inputs}
    result,flags=audit(raw,args.seed,args.primary_dir)
    if before!={p.name:digest(p) for p in inputs}:raise RuntimeError('Official inputs changed')
    out.mkdir(parents=True,exist_ok=True)
    for name,records in [('metric_audit.csv',result),('repetition_counts.csv',flags)]:
        with (out/name).open('w',encoding='utf-8',newline='') as f:
            fields=list(records[0]) if records else ['seed','evaluation','row_index']
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
    (out/'audit_status.json').write_text(json.dumps(dict(status='PASS',seed=args.seed,evaluations=24,style_means=12,official_inputs_unchanged=True,source_sha256=before,limits='Metadata/prediction audit; not a remote weight rehash. Exact repetition flags are non-exhaustive and require inspection. No raw text is copied into reports.'),indent=2),encoding='utf-8')
    print('PASS: 24 CER/WER pairs, 12 style means, recording counts and reference order; official inputs unchanged.')

if __name__=='__main__':main()
