#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

ROOT=Path('/home/zeyufu/Desktop/dl-research')
EXP=ROOT/'experiments/eos_tiny'
OUT=ROOT/'experiments/results/eos_tiny_ultragoal_replicates'
if str(EXP) in sys.path: sys.path.remove(str(EXP))
sys.path.insert(0, str(EXP))
from train import Config, run  # noqa: E402

def done(path: Path) -> bool:
    if not path.exists(): return False
    last=''
    for line in path.open():
        if line.strip(): last=line
    try: return '_summary' in json.loads(last)
    except Exception: return False

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--loss', choices=['ce','mse'], required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--lr', type=float, default=0.05)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--eval-every', type=int, default=50)
    args=ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path=OUT/f"lr{args.lr}_{args.loss}_k3_temp1.0_L2_s{args.seed}.jsonl"
    if done(path):
        print(json.dumps({'status':'skip','path':str(path),'loss':args.loss,'seed':args.seed}), flush=True); return 0
    if path.exists(): path.unlink()
    cfg=Config(lr=args.lr, loss_type=args.loss, k=3, attn_temp=1.0, n_layers=2,
               seed=args.seed, steps=args.steps, eval_every=args.eval_every)
    s,_=run(cfg, out_path=str(path))
    print(json.dumps({'status':'done','path':str(path),'loss':args.loss,'seed':args.seed,
                      'final_ratio':s['final_ratio'],'max_lambda_max':s['max_lambda_max'],
                      'eos_threshold':s['eos_threshold'],'final_train_acc':s['final_train_acc'],
                      'final_test_acc':s['final_test_acc'],'elapsed_sec':s['elapsed_sec']}, default=str), flush=True)
    return 0
if __name__=='__main__': raise SystemExit(main())
