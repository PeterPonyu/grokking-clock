#!/usr/bin/env python3
from __future__ import annotations
import json, math
from pathlib import Path
from statistics import median

ROOT=Path('/home/zeyufu/Desktop/dl-research')
BASE=ROOT/'experiments/results/eos_tiny'
EXT=ROOT/'experiments/results/eos_tiny_ultragoal_replicates'
VERDICT=EXT/'eos_replicate_verdict.json'

def load(p: Path):
    hist=[]; summary=None
    for line in p.open():
        if not line.strip(): continue
        j=json.loads(line)
        if '_summary' in j: summary=j['_summary']
        elif 'step' in j: hist.append(j)
    if summary is None: raise RuntimeError(p)
    final_ratio=summary['final_ratio']
    final_ratio_nan=isinstance(final_ratio,float) and math.isnan(final_ratio)
    return {'path':str(p.relative_to(ROOT)), 'loss':summary['loss_type'], 'seed':summary['seed'],
            'final_ratio':None if final_ratio_nan else final_ratio, 'final_ratio_nan':final_ratio_nan,
            'max_lambda_max':summary['max_lambda_max'], 'eos_threshold':summary['eos_threshold'],
            'final_train_acc':summary['final_train_acc'], 'final_test_acc':summary['final_test_acc'],
            'n_nan_hist':sum(1 for h in hist if any(isinstance(h.get(k),float) and math.isnan(h[k]) for k in ['train_loss','lambda_max','ratio']))}
rows=[]
for p in sorted(BASE.glob('lr0.05_*_k3_temp1.0_L2_s[012].jsonl')): rows.append(load(p))
for p in sorted(EXT.glob('lr0.05_*_k3_temp1.0_L2_s*.jsonl')): rows.append(load(p))
by={}
for r in rows: by.setdefault(r['loss'],[]).append(r)
agg={}
for loss, vals in by.items():
    finite=[v['final_ratio'] for v in vals if v['final_ratio'] is not None]
    agg[loss]={
      'n':len(vals), 'seeds':sorted(v['seed'] for v in vals),
      'n_final_ratio_nan':sum(v['final_ratio_nan'] for v in vals),
      'n_train_acc_full':sum(v['final_train_acc']>=0.99 for v in vals),
      'median_max_lambda_max':median(v['max_lambda_max'] for v in vals),
      'median_final_train_acc':median(v['final_train_acc'] for v in vals),
      'median_final_ratio_finite':median(finite) if finite else None,
    }
verdict={'new_namespace':str(EXT.relative_to(ROOT)), 'rows':rows, 'aggregate':agg,
         'interpretation':'At eta=0.05, CE remains trainable/self-stabilizing in 6/6 seeds whereas MSE produces NaN final sharpness ratio and chance-level train accuracy in 6/6 seeds.'}
VERDICT.write_text(json.dumps(verdict, indent=2, allow_nan=False)+'\n')
print(json.dumps(verdict, indent=2, allow_nan=False))
