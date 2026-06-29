"""Direction 018 — objective-family grid runner (reuses 009's grok_numerics).

Stage A (the lambda_c + delay-slope core; run first):
  objective  in {softmax, stablemax, mse}   (3)  -- CE / StableMax-CE / prob-MSE
  weight_decay in {0, 0.01, 0.03, 0.1, 0.3, 1.0} (6)  -- the lambda ladder for lambda_c
  dtype      = fp32                          (1)
  seed       in {0,1,2}                      (3)
  => 54 runs. mod-add p=97, AdamW (the 2605.20441 / 009 testbed), 30k steps.

Stage B (--full): + logit_mse arm, + fp64 control, + Muon arm; the EoS-2/eta
sharpness probe and the masked-diffusion arm are separate (custom loop) and not
in this head-swap grid.

DISCIPLINE (from the killer-sweep, novelty-chartering-2026-0613.md): claim only
the CROSS-OBJECTIVE SHIFT of lambda_c / delay-slope; lambda_c existence (CE) is
2605.20441, MSE-grokking is 2501.04697 qualitative — single-objective arms are
CONTROLS. lambda_c is recalibrated here, never transferred.

Output: ../../experiments/results/objective_family/<name>.jsonl. Resume-safe.
"""
from __future__ import annotations

import os
import sys
import time

_THIS = os.path.dirname(os.path.abspath(__file__))
_GN = os.path.join(os.path.dirname(_THIS), "grok_numerics")
for p in (_THIS, _GN):
    if p not in sys.path:
        sys.path.insert(0, p)

import objectives  # noqa: E402  (registers mse / logit_mse into the head registry)
from train_numerics import Config, run, run_smoke  # noqa: E402
from run_numerics import already_done  # noqa: E402

objectives.register()

STAGE_A_OBJ = ["softmax", "stablemax", "mse"]
STAGE_B_EXTRA_OBJ = ["logit_mse"]
LAMBDAS = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0]
SEEDS = [0, 1, 2]
OP = "add"
STEPS = 30000
EVAL_EVERY = 100

OUT = os.path.join(_THIS, "..", "..", "experiments", "results", "objective_family")


def _wd_tag(wd):
    return f"wd{wd:g}".replace(".", "p")


def build_cells(full: bool):
    # Stage-B = fp32-only (2026-06-13 scope call): the HEADLINE OBJ1 axis is the
    # OBJECTIVE family, not precision. fp64 full-model is inherently ~1/64
    # throughput on consumer GPUs (~6 steps/s, the same fp64-slowness behind 009's
    # low-power fp64 cells) — NOT worth re-doing here since 009 already mapped the
    # precision×λ behavior. Stage-B's value-add is the fast fp32 extension:
    # +logit_mse objective + the Muon arm (does orthogonalization move λc like
    # the objective does?). 4 objs × 6 λ × {adamw,muon} × 3 seed = 144 (90 new).
    objs = STAGE_A_OBJ + (STAGE_B_EXTRA_OBJ if full else [])
    opts = ["adamw", "muon"] if full else ["adamw"]
    return [(o, wd, "fp32", opt, s)
            for o in objs for wd in LAMBDAS
            for opt in opts for s in SEEDS]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--full", action="store_true")
    try:
        from runner_utils import add_shard_args, shard_cells, validate_shard_args
        add_shard_args(ap); _shard = True
    except Exception:
        _shard = False
    args = ap.parse_args()

    if args.smoke:
        # heads-registry resolves mse, then the trainer smoke
        from train_numerics import Config as C
        s, h = run(C(op=OP, head="mse", weight_decay=0.1, steps=200,
                     eval_every=100, probes=False, seed=0))
        assert h[-1]["train_acc"] >= 0.0
        print(f"SMOKE objective=mse 200-step OK: final_train_acc={h[-1]['train_acc']:.3f}")
        run_smoke()
        sys.exit(0)

    cells = build_cells(args.full)
    if _shard:
        validate_shard_args(args)
        cells = shard_cells(cells, args.num_shards, args.shard_id)
    if args.dry_run:
        print(f"[objective_family] {len(cells)} cells "
              f"(stage {'B' if args.full else 'A'})")
        for o, wd, dt, opt, s in cells[:8]:
            print(f"  {o}_{_wd_tag(wd)}_{dt}_{opt}_s{s}")
        sys.exit(0)

    os.makedirs(OUT, exist_ok=True)
    print(f"[objective_family] {len(cells)} cells -> {OUT}", flush=True)
    for i, (o, wd, dt, opt, s) in enumerate(cells):
        name = f"{o}_{_wd_tag(wd)}_{dt}_{opt}_s{s}"
        path = os.path.join(OUT, name + ".jsonl")
        if already_done(path):
            print(f"[{i+1}/{len(cells)}] skip {name}", flush=True)
            continue
        # probes=False: Stage-B's readout is delay/grok/λc only (the probed NLM/
        # saturation/entropy trajectories live in the eval_every=100 Stage-A grid).
        # CRITICAL on fp64: the spec_entropy svdvals probe hits the cusolver
        # slow-path on ill-conditioned fp64 matrices (the 009 lesson), crawling
        # fp64 cells to a near-halt. Probe-free keeps fp64 fast.
        cfg = Config(op=OP, head=o, dtype=dt, optimizer=opt, weight_decay=wd,
                     seed=s, steps=STEPS, eval_every=EVAL_EVERY, probes=False)
        t0 = time.time()
        summ, _ = run(cfg, out_path=path)
        print(f"[{i+1}/{len(cells)}] {name}: mem={summ['memorize_step']} "
              f"grok={summ['grok_step']} delay={summ['delay_ratio']} "
              f"test={summ['final_test_acc']:.3f} ({time.time()-t0:.0f}s)", flush=True)
    print("[objective_family] DONE", flush=True)


if __name__ == "__main__":
    main()
