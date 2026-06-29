"""Direction 009 — staged numerics-vs-geometry grid runner (NOT executed yet).

Adjudicates whether the grokking delay is NUMERICAL (Softmax Collapse,
2501.04697) or GEOMETRIC (norm-clock, 2603.13331) by sweeping the numerics axis
(dtype x loss-head) against optimizer and weight decay on the 001 mod-add testbed.

STAGE 1 — core adjudication (default; the minimal factorial that decides it)
    dtype       in {fp32, fp64}        (2)   — does higher precision move grokking?
    head        in {softmax, stablemax} (2)  — does the Softmax-Collapse fix move it?
    optimizer   in {adamw, muon}       (2)   — geometric control (Muon = norm clock)
    weight_decay in {0.0, 1.0}         (2)   — the norm-clock driver (lambda)
    seed        in {0, 1, 2}           (3)   — repo >=3-seed discipline
  => 2*2*2*2*3 = 48 cells.
  NOTE ON COUNT: the direction spec estimated "~36 cells (... x 2-3 seeds)". We
  use 3 seeds (the root-README >=3-seed rule wins over the estimate), giving 48.
  Drop to --seeds 2 for 32 cells if GPU time is tight.

STAGE 2 — full factorial expansion (behind --full)
    dtype       in {fp32, fp64, bf16}              (3)
    head        in {softmax, stablemax, sparsemax} (3)
    optimizer   in {adamw, muon}                   (2)
    weight_decay in {0.0, 0.01, 0.1, 1.0}          (4)
    seed        in {0, 1, 2}                        (3)
  => 3*3*2*4*3 = 216 cells (STAGE 1's 48 are a strict subset and are resumed,
     not re-run). bf16 + sparsemax are the precision/saturation extremes that
     sharpen the numerical-vs-geometric contrast.

Output: ../../experiments/results/grok_numerics/<name>.jsonl  (per the namespace
convention: this runner writes ONLY its own slug). Resume-aware: a cell whose
.jsonl already ends with a _summary line is skipped.

Flags
-----
--smoke   : delegate to the trainer smoke (no files, <60s) and exit 0.
--dry-run : print BOTH stages' planned cells and exit 0 (launches NOTHING).
--full    : select STAGE 2 (the full factorial) instead of STAGE 1.
--seeds N : number of seeds (default 3).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
_EXPERIMENTS_DIR = os.path.dirname(_THIS_DIR)
if _EXPERIMENTS_DIR not in sys.path:
    sys.path.append(_EXPERIMENTS_DIR)

from train_numerics import Config, run, run_smoke  # noqa: E402
from runner_utils import (  # noqa: E402
    add_shard_args,
    shard_cells,
    shard_suffix,
    validate_shard_args,
)


# STAGE 1 — core adjudication
S1_DTYPES = ["fp32", "fp64"]
S1_HEADS = ["softmax", "stablemax"]
S1_OPTIMIZERS = ["adamw", "muon"]
S1_WD = [0.0, 1.0]

# STAGE 2 — full factorial
S2_DTYPES = ["fp32", "fp64", "bf16"]
S2_HEADS = ["softmax", "stablemax", "sparsemax"]
S2_OPTIMIZERS = ["adamw", "muon"]
S2_WD = [0.0, 0.01, 0.1, 1.0]

OP = "add"                 # mod-add p=97 (the 001 testbed)
STEPS = 30000
EVAL_EVERY = 100

OUT = os.path.join(_THIS_DIR, "..", "..", "experiments", "results", "grok_numerics")


def _wd_tag(wd: float) -> str:
    return f"wd{wd:g}".replace(".", "p")


def _cell_name(dtype, head, opt, wd, seed) -> str:
    return f"{dtype}_{head}_{opt}_{_wd_tag(wd)}_s{seed}"


def _build_cells(stage: int, seeds: list[int]):
    if stage == 1:
        dts, hds, opts, wds = S1_DTYPES, S1_HEADS, S1_OPTIMIZERS, S1_WD
    else:
        dts, hds, opts, wds = S2_DTYPES, S2_HEADS, S2_OPTIMIZERS, S2_WD
    return [
        (dtype, head, opt, wd, seed)
        for dtype in dts
        for head in hds
        for opt in opts
        for wd in wds
        for seed in seeds
    ]


def already_done(path: str) -> bool:
    """True iff the jsonl exists and ends with a _summary line."""
    if not os.path.exists(path):
        return False
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        if size == 0:
            return False
        fh.seek(max(0, size - 4096))
        tail = fh.read().decode("utf-8", errors="replace")
    return '"_summary"' in tail


def _print_stage(label: str, cells):
    print(f"[grok_numerics] {label}: {len(cells)} cells planned")
    for i, (dtype, head, opt, wd, seed) in enumerate(cells):
        name = _cell_name(dtype, head, opt, wd, seed)
        print(f"  [{i+1:03d}/{len(cells)}] {name}  steps={STEPS}")


def main():
    ap = argparse.ArgumentParser(description="staged numerics-vs-geometry grid")
    ap.add_argument("--smoke", action="store_true",
                    help="Run trainer smoke and exit (no files written)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print BOTH stages' planned cells and exit (no training)")
    ap.add_argument("--full", action="store_true",
                    help="Run STAGE 2 (full factorial) instead of STAGE 1")
    ap.add_argument("--seeds", type=int, default=3,
                    help="Number of seeds (default 3 per repo >=3-seed rule)")
    add_shard_args(ap)
    args = ap.parse_args()
    validate_shard_args(args)

    if args.smoke:
        run_smoke()
        sys.exit(0)

    seeds = list(range(args.seeds))

    if args.dry_run:
        s1 = _build_cells(1, seeds)
        s2 = _build_cells(2, seeds)
        s1_shard = shard_cells(s1, args.num_shards, args.shard_id)
        s2_shard = shard_cells(s2, args.num_shards, args.shard_id)
        suffix1 = shard_suffix(args.num_shards, args.shard_id,
                               len(s1), len(s1_shard))
        suffix2 = shard_suffix(args.num_shards, args.shard_id,
                               len(s2), len(s2_shard))
        _print_stage("STAGE 1 (core adjudication, default)" + suffix1, s1_shard)
        print()
        _print_stage("STAGE 2 (full factorial, --full)" + suffix2, s2_shard)
        print(f"\n[grok_numerics] STAGE 1 = {len(s1)} cells | "
              f"STAGE 2 = {len(s2)} cells (STAGE 1 is a resumed subset) | "
              f"seeds={seeds}")
        sys.exit(0)

    # --- real training path (only when neither smoke nor dry-run is set) ---
    stage = 2 if args.full else 1
    all_cells = _build_cells(stage, seeds)
    cells = shard_cells(all_cells, args.num_shards, args.shard_id)
    os.makedirs(OUT, exist_ok=True)
    print(f"[grok_numerics] STAGE {stage}: {len(cells)} cells -> {OUT}"
          + shard_suffix(args.num_shards, args.shard_id,
                         len(all_cells), len(cells)),
          flush=True)

    for i, (dtype, head, opt, wd, seed) in enumerate(cells):
        name = _cell_name(dtype, head, opt, wd, seed)
        path = os.path.join(OUT, name + ".jsonl")
        if already_done(path):
            print(f"[{i+1}/{len(cells)}] skip {name}", flush=True)
            continue
        cfg = Config(
            op=OP, dtype=dtype, head=head, optimizer=opt,
            weight_decay=wd, seed=seed, steps=STEPS, eval_every=EVAL_EVERY,
        )
        t0 = time.time()
        s, _ = run(cfg, out_path=path)
        print(
            f"[{i+1}/{len(cells)}] {name}: "
            f"mem={s['memorize_step']} grok={s['grok_step']} "
            f"delay={s['delay_ratio']} test_acc={s['final_test_acc']:.3f} "
            f"({time.time()-t0:.0f}s)",
            flush=True,
        )

    print(f"[grok_numerics] STAGE {stage} DONE", flush=True)


if __name__ == "__main__":
    main()
