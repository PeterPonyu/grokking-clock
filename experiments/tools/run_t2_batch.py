#!/usr/bin/env python3
"""T2 anchor batch (2026-07-01): cheap external-validity cells for B and C.

(a) B slope hardening: two intermediate weight decays (0.03, 0.3) at fp32 and
    bf16, AdamW+softmax, 3 seeds -> upgrades the delay-lambda slopes from
    3 nonzero points (ordering-grade) to 5. New dir: grok_numerics_wdfine/.
(b) C anchors: degree-5 staircase (does the pattern extend one degree up?) and
    a pure degree-5 parity control (Barak-style single monomial), 3 optimizers
    x 5 seeds, same L=16 testbed. Names: <opt>_staircase5_s<seed>,
    <opt>_pure5_s<seed> in results/degree_staircase/.

Usage: --which {wdfine|stair5|all} [--dry-run]
Resume-aware (skips *_summary-complete logs).
"""
import argparse
import json
import os
import sys
import time

_THIS = os.path.dirname(os.path.abspath(__file__))
_EXP = os.path.dirname(_THIS)
ROOT = os.path.dirname(_EXP)


def already_done(path):
    if not os.path.exists(path):
        return False
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        if size == 0:
            return False
        fh.seek(max(0, size - 4096))
        return '"_summary"' in fh.read().decode("utf-8", errors="replace")


def run_wdfine(dry):
    sys.path.insert(0, os.path.join(_EXP, "grok_numerics"))
    import train_numerics as TN
    out_dir = os.path.join(_EXP, "results", "grok_numerics_wdfine")
    os.makedirs(out_dir, exist_ok=True)
    cells = [(dt, wd, s) for dt in ("fp32", "bf16")
             for wd in (0.03, 0.3) for s in (0, 1, 2)]
    for i, (dt, wd, s) in enumerate(cells):
        wdtag = f"wd{wd:g}".replace(".", "p")
        name = f"{dt}_softmax_adamw_{wdtag}_s{s}"
        path = os.path.join(out_dir, name + ".jsonl")
        if dry:
            print(name)
            continue
        if already_done(path):
            print(f"[wdfine {i+1}/{len(cells)}] skip {name}", flush=True)
            continue
        cfg = TN.Config(optimizer="adamw", dtype=dt, head="softmax",
                        weight_decay=wd, seed=s, probes=False)
        t0 = time.time()
        summ, _ = TN.run(cfg, out_path=path)
        print(f"[wdfine {i+1}/{len(cells)}] {name}: "
              f"mem={summ['memorize_step']} grok={summ['grok_step']} "
              f"wn={summ['final_wn_total']:.2f} ({time.time()-t0:.0f}s)",
              flush=True)


def run_stair5(dry):
    # purge module cache from the wdfine phase: grok_numerics/grokking own
    # modules named data/model/train/probes that shadow the staircase ones.
    for m in ("data", "model", "train", "probes", "train_staircase",
              "train_numerics", "heads"):
        sys.modules.pop(m, None)
    sys.path[:] = [q for q in sys.path
                   if "grok_numerics" not in q and "grokking" not in q]
    sys.path.insert(0, os.path.join(_EXP, "degree_staircase"))
    if _EXP not in sys.path:
        sys.path.append(_EXP)
    from train_staircase import Config, run
    out_dir = os.path.join(_EXP, "results", "degree_staircase")
    os.makedirs(out_dir, exist_ok=True)
    profiles = {
        "staircase5": dict(profile="staircase", D=5, L=16),
        "pure5":      dict(profile="pure", pure_degree=5, D=5, L=16),
    }
    cells = [(o, p, s) for o in ("muon", "adamw", "sgdm")
             for p in profiles for s in range(5)]
    for i, (opt, pname, s) in enumerate(cells):
        name = f"{opt}_{pname}_s{s}"
        path = os.path.join(out_dir, name + ".jsonl")
        if dry:
            print(name)
            continue
        if already_done(path):
            print(f"[stair5 {i+1}/{len(cells)}] skip {name}", flush=True)
            continue
        cfg = Config(optimizer=opt, seed=s, steps=4000, eval_every=50,
                     **profiles[pname])
        t0 = time.time()
        summ, _ = run(cfg, out_path=path)
        fit = summ.get("final_fit_corr")
        fit_s = f"{fit:.3f}" if isinstance(fit, (int, float)) else str(fit)
        print(f"[stair5 {i+1}/{len(cells)}] {name}: fit={fit_s} "
              f"({time.time()-t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["wdfine", "stair5", "all"],
                    default="all")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.which in ("wdfine", "all"):
        run_wdfine(args.dry_run)
    if args.which in ("stair5", "all"):
        run_stair5(args.dry_run)


if __name__ == "__main__":
    main()
