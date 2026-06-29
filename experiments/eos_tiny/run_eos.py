"""Grid runner for the Edge-of-Stability study (003-K2).  NOT auto-executed.

Central axis: the learning rate eta (logspace sweep) — EoS predicts sharpness
clamps at 2/eta, so eta is the knob that moves the ceiling. Secondary axes:
attention temperature (does softmax's quadratic QK drive sharpening?) and depth.
Always >=3 seeds.

Usage:
    python run_eos.py --dry-run        # print the planned cells, launch nothing
    python run_eos.py                  # actually run the grid (real files)

Writes one <name>.jsonl per run (full sharpness history) plus
summaries.json / summaries.csv. Resumable: skips runs already carrying a
_summary line.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import time

from train import Config, run


def already_done(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    last = None
    with open(path) as fh:
        for line in fh:
            last = line
    if last:
        try:
            obj = json.loads(last)
            if "_summary" in obj:
                return obj["_summary"]
        except json.JSONDecodeError:
            return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="../../experiments/results/eos_tiny")
    # eta sweep (central axis): logspace from 2e-3 to 5e-2, 5 points.
    ap.add_argument("--lrs", nargs="+", type=float,
                    default=[0.002, 0.005, 0.012, 0.025, 0.05])
    ap.add_argument("--losses", nargs="+", default=["ce"],
                    choices=["ce", "mse"], help="P1 (mse clamp) vs P3 (ce dip)")
    ap.add_argument("--ks", nargs="+", type=int, default=[3],
                    help="parity order = difficulty axis (1 easy, 3 hard)")
    ap.add_argument("--attn_temps", nargs="+", type=float, default=[1.0])
    ap.add_argument("--n_layers", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--dry-run", action="store_true",
                    help="print the planned cells and exit without launching")
    args = ap.parse_args()

    grid = list(itertools.product(
        args.lrs, args.losses, args.ks, args.attn_temps, args.n_layers, args.seeds))

    if args.dry_run:
        print(f"[eos grid] DRY RUN: {len(grid)} cells -> {args.out_dir}")
        print(f"[eos grid] axes: lrs={args.lrs} losses={args.losses} ks={args.ks} "
              f"attn_temps={args.attn_temps} n_layers={args.n_layers} "
              f"seeds={args.seeds} steps={args.steps} eval_every={args.eval_every}")
        for i, (lr, loss, k, temp, nl, seed) in enumerate(grid):
            name = f"lr{lr}_{loss}_k{k}_temp{temp}_L{nl}_s{seed}"
            print(f"  [{i+1}/{len(grid)}] {name}: lr(eta)={lr} 2/eta={2.0/lr:.1f} "
                  f"loss={loss} k={k} attn_temp={temp} n_layers={nl} seed={seed}")
        print("[eos grid] dry-run complete; nothing launched.")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    summaries = []
    print(f"[eos grid] {len(grid)} runs -> {args.out_dir}")
    for i, (lr, loss, k, temp, nl, seed) in enumerate(grid):
        name = f"lr{lr}_{loss}_k{k}_temp{temp}_L{nl}_s{seed}"
        path = os.path.join(args.out_dir, name + ".jsonl")
        done = already_done(path)
        if done is not None:
            print(f"[{i+1}/{len(grid)}] skip {name} (done)")
            summaries.append(done)
            continue
        cfg = Config(lr=lr, loss_type=loss, k=k, attn_temp=temp, n_layers=nl,
                     seed=seed, steps=args.steps, eval_every=args.eval_every)
        t0 = time.time()
        summ, _ = run(cfg, out_path=path)
        dt = time.time() - t0
        summaries.append(summ)
        print(f"[{i+1}/{len(grid)}] {name}: final_ratio={summ['final_ratio']:.3f} "
              f"max_lam={summ['max_lambda_max']:.1f} 2/eta={summ['eos_threshold']:.1f} "
              f"test_acc={summ['final_test_acc']:.3f} ({dt:.0f}s)", flush=True)

    with open(os.path.join(args.out_dir, "summaries.json"), "w") as fh:
        json.dump(summaries, fh, indent=2)
    if summaries:
        keys = list(summaries[0].keys())
        with open(os.path.join(args.out_dir, "summaries.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for s in summaries:
                w.writerow(s)
    print("[eos grid] done. wrote summaries.json / summaries.csv")


if __name__ == "__main__":
    main()
