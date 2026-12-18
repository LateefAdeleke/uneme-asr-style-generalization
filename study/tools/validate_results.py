"""Validate public aggregate evidence without data, models, or ML dependencies."""
import csv,json,math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]

def read(name):
    with (ROOT/'study/results'/name).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))

def main():
    rows=read('test_metrics.csv');means=read('style_means.csv');audit=read('metric_audit.csv')
    assert len(rows)==48 and len(means)==24 and len(audit)==48
    keys=[(r['seed'],r['strategy'],r['training_style'],r['test_style']) for r in rows];assert len(set(keys))==48
    for r in rows:
        assert r['role']==('primary' if r['seed']=='42' else 'replication')
        assert int(r['n'])==(398 if r['test_style']=='naturalistic' else 210)
        assert all(math.isfinite(float(r[m])) and float(r[m])>=0 for m in ['cer','wer'])
        name=f"{r['strategy']}_train-{r['training_style']}_test-{r['test_style']}"
        check=next(a for a in audit if a['seed']==r['seed'] and a['evaluation']==name)
        assert abs(float(r['cer'])-float(check['character_edits'])/float(check['reference_characters']))<1e-12
        assert all(abs(float(r[m])-float(check[m]))<1e-12 for m in ['cer','wer'])
    for r in means:
        pair=[x for x in rows if (x['seed'],x['strategy'],x['training_style'])==(r['seed'],r['strategy'],r['training_style'])];assert len(pair)==2
        for metric in ['cer','wer']:assert abs(sum(float(x[metric]) for x in pair)/2-float(r[metric]))<1e-12
    for seed in ['42','43']:
        candidates=[r for r in means if r['seed']==seed]
        for metric in ['cer','wer']:
            best=min(candidates,key=lambda r:float(r[metric]));assert (best['strategy'],best['training_style'])==('sharedfocus_transfer','mixed')
    protocol=json.loads((ROOT/'study/protocol.json').read_text());assert protocol['primary_seed']==42 and protocol['replication_seed']==43
    for r in read('bootstrap_s42.csv'):assert float(r['ci95_lower_pp'])<=float(r['ci95_upper_pp'])
    print('PASS: 48 audited metrics, 24 style means, fixed seed roles and both-seed overall rankings.')

if __name__=='__main__':main()
