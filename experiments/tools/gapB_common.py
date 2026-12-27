"""Shared plumbing for the supplementary runners (2026-07-05).

Every run_20260705_gapB_*.py runner imports this. It does NOT modify the
grok_numerics / objective_family harnesses — it only puts them on sys.path,
reuses `train_numerics.Config` + `train_numerics.run` + `run_numerics.already_done`,
and registers the objective heads (mse / logit_mse).

Contract points honored here (LESSONS-AND-ERRATA §6c, teammate brief):
  * One shell command == one cell (`--idx N`), resumable via the per-run
    `_summary` completion marker that `train_numerics.run` writes as its LAST
    line. `already_done()` gates the skip on that marker, so a half-written
    (crashed) file is never treated as done.
  * Divergent cells are CENSORED DATA, not failures: after a cell finishes we
    append a `{"_gapB": {...}}` sidecar line carrying a `status` field
    (converged | diverged | degenerate) derived from the final losses, so the
    analyzer can partition them without recomputation. The `_summary` marker
    still sits in the file tail, so `already_done` is unaffected.

Results layout:  results/ieee_gap_20260705/B/<arm>/<name>.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

# --- put the harness dirs on sys.path (grok_numerics FIRST so its local
#     modules — data/model/muon/heads — win over anything else) -------------
_THIS = os.path.dirname(os.path.abspath(__file__))
_EXPTS = os.path.dirname(_THIS)                       # experiments/
_GN = os.path.join(_EXPTS, "grok_numerics")
_OF = os.path.join(_EXPTS, "objective_family")
for _p in (_GN, _OF):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

from train_numerics import Config, run  # noqa: E402  (trainer of grok_numerics, reused as-is)
import train_numerics as _tn            # noqa: E402  (to register the fp16 dtype)
from run_numerics import already_done   # noqa: E402  (the _summary marker check)

# register the regression objective heads (mse / logit_mse) into the grok_numerics registry
import objectives  # noqa: E402
objectives.register()

# fp16 is not in the harness DTYPES map (fp32/fp64/bf16 only); add it WITHOUT
# editing the harness file. Config(dtype="fp16") then resolves via run().
_tn.DTYPES.setdefault("fp16", torch.float16)

RESULTS_ROOT = os.path.abspath(os.environ.get(
    "GAPB_RESULTS_ROOT",
    os.path.join(_EXPTS, "..", "results", "ieee_gap_20260705", "B")))


def wd_tag(wd: float) -> str:
    return f"wd{wd:g}".replace(".", "p").replace("-", "m")


def lr_tag(lr: float) -> str:
    return f"lr{lr:g}".replace(".", "p").replace("-", "m")


def arm_dir(arm: str) -> str:
    d = os.path.join(RESULTS_ROOT, arm)
    os.makedirs(d, exist_ok=True)
    return d


def _finite(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def status_from_history(history: list) -> tuple[str, dict]:
    """Classify a finished run as censored data.

    converged  : final losses finite AND test acc reached the grok threshold-ish
    degenerate : final losses finite but never learned (test acc ~ chance) — this
                 is a legitimate 'no-grok' cell, kept but flagged
    diverged   : any NaN/inf in the final train or test loss (fp16 overflow, blow-up)
    """
    if not history:
        return "empty", {}
    last = history[-1]
    ftl, ftel = last.get("train_loss"), last.get("test_loss")
    fta, ftea = last.get("train_acc"), last.get("test_acc")
    fin = {"final_train_loss": ftl, "final_test_loss": ftel,
           "final_train_acc": fta, "final_test_acc": ftea}
    if not (_finite(ftl) and _finite(ftel)):
        return "diverged", fin
    if _finite(ftea) and ftea >= 0.90:
        return "converged", fin
    # finite but did not generalize
    return "degenerate", fin


def run_cell(cfg: Config, arm: str, name: str, meta: dict) -> dict:
    """Run one cell to `arm/<name>.jsonl`, skip if the _summary marker exists,
    append the `_gapB` status sidecar. Returns a small dict for the console line.
    """
    path = os.path.join(arm_dir(arm), name + ".jsonl")
    if already_done(path):
        return {"name": name, "skipped": True, "path": path}
    t0 = time.time()
    summ, hist = run(cfg, out_path=path)
    status, fin = status_from_history(hist)
    sidecar = {"_gapB": {"arm": arm, "cell": name, "status": status,
                         "elapsed_sec": round(time.time() - t0, 1),
                         **fin, **meta}}
    # append AFTER run() has written+closed the _summary marker; keeps _summary
    # in the file tail so already_done() still fires on resume.
    with open(path, "a") as fh:
        fh.write(json.dumps(sidecar) + "\n")
    return {"name": name, "skipped": False, "path": path, "status": status,
            "grok_step": summ.get("grok_step"),
            "final_test_acc": summ.get("final_test_acc"),
            "final_wn_total": summ.get("final_wn_total"),
            "elapsed_sec": round(time.time() - t0, 1)}


def dispatch(arm: str, cells: list, smoke_cfg_fn, describe_fn):
    """Standard CLI for a runner.

    cells        : list of (name, Config, meta) tuples, deterministic order.
    smoke_cfg_fn : () -> Config   (a short cfg for the --smoke check)
    describe_fn  : (name, cfg, meta) -> str  (one-line human description)
    """
    ap = argparse.ArgumentParser(description=f"paper-B gap runner: {arm}")
    ap.add_argument("--list", action="store_true", help="print idx<TAB>name and exit")
    ap.add_argument("--smoke", action="store_true", help="short 1-cell GPU smoke, no files")
    ap.add_argument("--idx", type=int, default=None, help="run the Nth cell (0-based)")
    ap.add_argument("--all", action="store_true", help="run every cell serially")
    ap.add_argument("--smoke-steps", type=int, default=300)
    args = ap.parse_args()

    if args.list:
        for i, (name, cfg, meta) in enumerate(cells):
            print(f"{i}\t{name}\t{describe_fn(name, cfg, meta)}")
        print(f"# {len(cells)} cells, arm={arm}", file=sys.stderr)
        return

    if args.smoke:
        cfg = smoke_cfg_fn()
        cfg.steps = args.smoke_steps
        cfg.eval_every = max(50, args.smoke_steps // 3)
        cfg.probes = False
        t0 = time.time()
        summ, hist = run(cfg, out_path=None)
        status, _ = status_from_history(hist)
        dt = time.time() - t0
        s_per_step = dt / max(1, cfg.steps)
        print(f"SMOKE {arm} OK: dtype={cfg.dtype} head={cfg.head} opt={cfg.optimizer} "
              f"wd={cfg.weight_decay} lr={cfg.lr} muon_lr={cfg.muon_lr} p={cfg.p} "
              f"d={cfg.d_model} steps={cfg.steps} -> status={status} "
              f"final_test_acc={summ.get('final_test_acc'):.3f} "
              f"final_wn={summ.get('final_wn_total'):.3f} "
              f"{dt:.1f}s ({s_per_step*1000:.1f} ms/step)")
        return

    if args.idx is not None:
        if not (0 <= args.idx < len(cells)):
            raise SystemExit(f"--idx {args.idx} out of range 0..{len(cells)-1}")
        name, cfg, meta = cells[args.idx]
        r = run_cell(cfg, arm, name, meta)
        if r.get("skipped"):
            print(f"[skip] {name} (marker present)")
        else:
            print(f"[done] {name}: status={r['status']} grok={r['grok_step']} "
                  f"test={r['final_test_acc']:.3f} wn={r['final_wn_total']:.3f} "
                  f"{r['elapsed_sec']:.0f}s")
        return

    if args.all:
        for i, (name, cfg, meta) in enumerate(cells):
            r = run_cell(cfg, arm, name, meta)
            tag = "skip" if r.get("skipped") else r.get("status")
            extra = "" if r.get("skipped") else (
                f" grok={r['grok_step']} test={r['final_test_acc']:.3f} "
                f"{r['elapsed_sec']:.0f}s")
            print(f"[{i+1}/{len(cells)}] {name}: {tag}{extra}", flush=True)
        print(f"DONE {arm}: {len(cells)} cells", flush=True)
        return

    ap.error("nothing to do: pass one of --list / --smoke / --idx N / --all")
