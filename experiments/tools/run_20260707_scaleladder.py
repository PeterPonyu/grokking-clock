"""Scale-hardening ladder — objective-clock lambda_c vs SCALE (AutoDL round, 2026-07-07).

Extends the single b3 scale-up (findings-018: at p=251/d=256 the AdamW prob-MSE
finite lambda_c ceases to reproduce -- prob-MSE groks at lambda=0) into a full
SCALE LADDER, to turn that one-point observation into a scale-DEPENDENCE finding:
does lambda_c(prob-MSE, AdamW) move monotonically toward 0 as (p, d_model) grow,
and does Muon stay objective-invariant at every scale?

Grid (fp32, mod-add):
  scale (p, d_model) in the LADDER below
  objective in {softmax, mse}      (CE vs prob-MSE -- the pair that carried 018)
  optimizer in {adamw, muon}
  lambda    in {0, 0.03, 0.1}      (3 points to bracket lambda_c per scale)
  seed      in {0, 1, 2}
  => len(LADDER) x 2 x 2 x 3 x 3 cells.

Reuses gapB_common (train_numerics/objectives), so every cell is resume-aware
(skips a completed _summary marker). Point results at an AutoDL-local dir via
  GAPB_RESULTS_ROOT=<dir>   (default: results/ieee_gap_20260705/B).

CLI (via gapB_common.dispatch):
  --list | --smoke | --idx N | --all
"""
from __future__ import annotations

import gapB_common as C
from gapB_common import Config

ARM = "scaleladder_obj"

# (p, d_model) rungs, small -> large. IMPORTANT: mod-add trains FULL-BATCH over p^2
# examples, so peak GPU memory scales ~ p^2 * d. Measured on a 24GB card:
# (251,256)~2.7GB, (337,512)~10GB, (401,512)~22GB, (601,768) OOMs. The ladder below
# is capped to fit ONE cell in <=~10GB on 24GB (so WPG=1 is safe; WPG=2 also fits).
# Keeps (97,128) & (251,256) identical to the earlier run so completed cells are reused.
# A larger (601,768)/(809,1024) top rung needs an A100 80GB (full-batch) or minibatching.
LADDER = [
    (97,  128),   # S0  original small scale (findings-009/018 anchor)
    (251, 256),   # S1  the b3 scale-up point (~2.7GB)
    (337, 384),   # S2  (~7GB)
    (337, 512),   # S3  (~10GB) — widest that fits full-batch on 24GB with margin
]
OBJS = ["softmax", "mse"]
OPTS = ["adamw", "muon"]
LAMBDAS = [0.0, 0.03, 0.1]
SEEDS = [0, 1, 2]
STEPS = 30000
EVAL_EVERY = 100


def _cfg(p, d, obj, opt, wd, seed):
    return Config(p=p, op="add", train_frac=0.4, d_model=d, n_heads=4,
                  n_layers=2, dtype="fp32", head=obj, optimizer=opt,
                  lr=1e-3, muon_lr=0.02, weight_decay=wd, seed=seed,
                  steps=STEPS, eval_every=EVAL_EVERY, probes=False, device="cuda")


def build_cells():
    cells = []
    for (p, d) in LADDER:
        for obj in OBJS:
            for opt in OPTS:
                for wd in LAMBDAS:
                    for s in SEEDS:
                        name = f"p{p}_d{d}_{obj}_{opt}_{C.wd_tag(wd)}_s{s}"
                        meta = {"p": p, "d_model": d, "objective": obj,
                                "optimizer": opt, "lambda": wd, "seed": s}
                        cells.append((name, _cfg(p, d, obj, opt, wd, s), meta))
    return cells


def describe(name, cfg, meta):
    return (f"p={meta['p']} d={meta['d_model']} obj={meta['objective']} "
            f"opt={meta['optimizer']} lambda={meta['lambda']:g} s={meta['seed']}")


def smoke_cfg():
    return _cfg(97, 128, "mse", "adamw", 0.03, 0)


if __name__ == "__main__":
    C.dispatch(ARM, build_cells(), smoke_cfg, describe)
