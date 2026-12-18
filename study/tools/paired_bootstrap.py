"""Reproduce the primary fixed-checkpoint paired recording-group bootstrap."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from audit_predictions import distance,read_predictions,digest

METHODS=('sharedfocus_transfer','original_direct','sharedfocus_direct')
STYLES=('naturalistic','constrained')

def draw_weights(strata,groups,size,rng):
    weights=np.zeros((size,groups),dtype=np.int64)
    for ids in strata.values():
        weights[:,ids]=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=size)
    return weights

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-dir',type=Path,required=True);p.add_argument('--manifests-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--replicates',type=int,default=20000);p.add_argument('--rng-seed',type=int,default=20261218)
    args=p.parse_args()
    if args.replicates<1:raise ValueError('Replicates must be positive')
    if args.output.resolve().is_relative_to(args.results_dir.resolve()) or args.output.resolve().is_relative_to(args.manifests_dir.resolve()):raise ValueError('Do not write into official input directories')
    recorded=json.loads((args.results_dir/'frozen_protocol.json').read_text())
    if recorded.get('evaluation_seed',recorded['primary_seed'])!=42:raise ValueError('Published bootstrap conditions on primary seed 42')
    manifests={};group_rows=defaultdict(list)
    for style in STYLES:
        path=args.manifests_dir/f'{style}_test.csv'
        if digest(path)!=recorded['test_manifests'][style]['sha256']:raise ValueError('Frozen manifest hash mismatch')
        with path.open(encoding='utf-8-sig',newline='') as f:manifests[style]=list(csv.DictReader(f))
        for i,r in enumerate(manifests[style]):group_rows[r['utterance_group_id']].append((style,i,r['session_id']))
    groups=sorted(group_rows);index={g:i for i,g in enumerate(groups)};strata=defaultdict(list)
    for g,rows in group_rows.items():
        if len({r[2] for r in rows})!=1:raise ValueError('Group spans sessions')
        strata[rows[0][2],tuple(sorted({r[0] for r in rows}))].append(index[g])
    errors=np.zeros((len(groups),2,3,2),dtype=np.int64);denoms=np.zeros((len(groups),2,2),dtype=np.int64)
    for si,style in enumerate(STYLES):
        reference=None
        for mi,method in enumerate(METHODS):
            name=f'{method}_train-mixed_test-{style}';rows=read_predictions(args.results_dir/f'{name}_predictions.jsonl')
            if len(rows)!=len(manifests[style]) or [r['row_index'] for r in rows]!=list(range(len(rows))):raise ValueError('Prediction order/count changed')
            refs=[r['reference'] for r in rows]
            if reference is not None and refs!=reference:raise ValueError('References differ across models')
            reference=refs
            for row,meta in zip(rows,manifests[style]):
                ref,hyp=row['reference'].strip(),row['prediction'].strip();gi=index[meta['utterance_group_id']]
                errors[gi,si,mi]+=[distance(ref,hyp),distance(ref.split(),hyp.split())]
                if mi==0:denoms[gi,si]+=[len(ref),len(ref.split())]
            metric=json.loads((args.results_dir/f'{name}_metrics.json').read_text());rate=errors[:,si,mi].sum(axis=0)/denoms[:,si].sum(axis=0)
            if not np.allclose(rate,[metric['cer'],metric['wer']],atol=1e-12,rtol=0):raise ValueError('Official rate mismatch')
    rng=np.random.default_rng(args.rng_seed);draws=np.empty((args.replicates,3,3,2))
    for start in range(0,args.replicates,500):
        n=min(500,args.replicates-start);weights=draw_weights(strata,len(groups),n,rng)
        e=(weights@errors.reshape(len(groups),-1)).reshape(n,2,3,2)
        d=(weights@denoms.reshape(len(groups),-1)).reshape(n,2,2);rates=e/d[:,:,None,:]
        draws[start:start+n,:2]=rates;draws[start:start+n,2]=rates.mean(axis=1)
    point=errors.sum(axis=0)/denoms.sum(axis=0)[:,None,:];point=np.concatenate([point,point.mean(axis=0,keepdims=True)])
    result=[]
    for mi,comparator in enumerate(METHODS[1:],1):
        for si,evaluation in enumerate(STYLES+('equal_weight_style_mean',)):
            for metric_i,metric in enumerate(['CER','WER']):
                delta=100*(draws[:,si,0,metric_i]-draws[:,si,mi,metric_i]);lo,hi=np.quantile(delta,[.025,.975],method='linear')
                result.append(dict(candidate=METHODS[0],comparator=comparator,evaluation=evaluation,metric=metric,candidate_percent=float(100*point[si,0,metric_i]),comparator_percent=float(100*point[si,mi,metric_i]),delta_pp=float(100*(point[si,0,metric_i]-point[si,mi,metric_i])),ci95_lower_pp=float(lo),ci95_upper_pp=float(hi),bootstrap_fraction_delta_below_zero=float(np.mean(delta<0))))
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'bootstrap_results.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
    (args.output/'protocol.json').write_text(json.dumps(dict(replicates=args.replicates,rng_seed=args.rng_seed,numpy_version=np.__version__,groups=len(groups),strata=len(strata),scope='Pointwise percentile intervals, fixed primary checkpoints and observed sessions; no multiplicity correction or training-seed inference'),indent=2),encoding='utf-8')
    print('Saved 12 pointwise paired-bootstrap intervals; no official scores changed.')

if __name__=='__main__':main()
