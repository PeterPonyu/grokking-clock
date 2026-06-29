"""Direction 009 — fine-eval arm for floor-censored cells (001 Result 7 protocol).

STAGE 1 verdicts (figures-009/numerics_verdicts.json) flagged every muon cell
and every adamw wd=1 cell as floor-limited at eval_every=100 (delay <= 400).
Per the direction doc: re-run any cell with delay < 500 at eval_every=5.
This decides P3's quantitative readout (is repaired-AdamW delay ratio ~ Muon's,
or still >> Muon?) which eval_every=100 cannot resolve.

Grid: {fp32, fp64} x {softmax, stablemax} x {muon: wd {0,1}; adamw: wd 1}
      x 3 seeds = 36 runs, all fast (every member grokked <= 2300 steps in
      STAGE 1 or is a known deterministic NaN failure, which re-documents).
Output: ../../experiments/results/grok_numerics_fine/<name>.jsonl
(own slug per namespace convention). Resume-safe: skips _summary-tailed files.
"""
from __future__ import annotations

import os
import sys
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
_EXPERIMENTS_DIR = os.path.dirname(_THIS_DIR)
if _EXPERIMENTS_DIR not in sys.path:
    sys.path.append(_EXPERIMENTS_DIR)

from train_numerics import Config, run  # noqa: E402
from run_numerics import _cell_name, already_done, OP  # noqa: E402

STEPS = 10000        # every target cell grokked well under this in STAGE 1
EVAL_EVERY = 5       # the 001 Result 7 fine protocol
SEEDS = [0, 1, 2]

OUT = os.path.join(_THIS_DIR, "..", "..", "experiments", "results",
                   "grok_numerics_fine")


def build_cells():
    cells = []
    for dtype in ("fp32", "fp64"):
        for head in ("softmax", "stablemax"):
            for wd in (0.0, 1.0):
                for seed in SEEDS:
                    cells.append((dtype, head, "muon", wd, seed))
            for seed in SEEDS:
                cells.append((dtype, head, "adamw", 1.0, seed))
    return cells


def main():
    cells = build_cells()
    os.makedirs(OUT, exist_ok=True)
    print(f"[grok_numerics_fine] {len(cells)} cells -> {OUT}", flush=True)
    for i, (dtype, head, opt, wd, seed) in enumerate(cells):
        name = _cell_name(dtype, head, opt, wd, seed)
        path = os.path.join(OUT, name + ".jsonl")
        if already_done(path):
            print(f"[{i+1}/{len(cells)}] skip {name}", flush=True)
            continue
        # probes=False: this arm's readout is the delay pair ONLY (probe
        # trajectories live in the eval_every=100 grid). Probe-free evals are
        # ~20x cheaper and avoid the cusolver slow path on the bistable
        # stablemax x muon cells (one divergent run burned 2.5h at 0.24 steps/s).
        cfg = Config(op=OP, dtype=dtype, head=head, optimizer=opt,
                     weight_decay=wd, seed=seed, steps=STEPS,
                     eval_every=EVAL_EVERY, probes=False)
        t0 = time.time()
        s, _ = run(cfg, out_path=path)
        print(f"[{i+1}/{len(cells)}] {name}: mem={s['memorize_step']} "
              f"grok={s['grok_step']} delay={s['delay_ratio']} "
              f"test_acc={s['final_test_acc']:.3f} ({time.time()-t0:.0f}s)",
              flush=True)
    print("[grok_numerics_fine] DONE", flush=True)


if __name__ == "__main__":
    main()
