"""B scale-robustness — does the precision/weight-decay story survive larger scale?

Re-runs the headline precision x weight-decay cells at LARGER scale (modulus
p=251 vs 97, d_model=256 vs 128) to check that (i) the fp32 delay-lambda slope is
still ~negative, and (ii) bf16 still silently disables weight decay (final weight
norm lambda-invariant => slope ~0). AdamW, softmax head.

Writes results/grok_numerics_scaleup/{dtype}_wd{wd}_s{seed}.jsonl
Usage: python run_numerics_scaleup.py [--smoke]
"""
from __future__ import annotations
import argparse, os, sys, time

_THIS = os.path.dirname(os.path.abspath(__file__))
if _THIS not in sys.path:
    sys.path.insert(0, _THIS)
from train_numerics import Config, run  # noqa: E402

OUT = os.path.abspath(os.path.join(_THIS, "..", "results", "grok_numerics_scaleup"))
WDS = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0]
DTYPES = ["fp32", "bf16"]
SEEDS = [0, 1, 2]


def cfg_for(dtype, wd, seed, steps):
    return Config(p=251, op="add", train_frac=0.4, d_model=256, n_heads=4,
                  n_layers=2, dtype=dtype, head="softmax", optimizer="adamw",
                  lr=1e-3, weight_decay=wd, steps=steps, eval_every=100,
                  seed=seed, device="cuda")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    a = ap.parse_args()
    if a.smoke:
        s, _ = run(cfg_for("bf16", 1.0, 0, 200), out_path=None)
        print(f"SMOKE B-scaleup OK p=251 d=256: grok_step={s.get('grok_step')} "
              f"final_wn={s.get('final_wn_total')}")
        return
    os.makedirs(OUT, exist_ok=True)
    cells = [(d, wd, s) for d in DTYPES for wd in WDS for s in a.seeds]
    print(f"B scale-up: {len(cells)} cells (p=251,d=256) -> {OUT}", flush=True)
    for i, (d, wd, s) in enumerate(cells):
        wdtok = f"{wd:g}".replace(".", "p")
        out = os.path.join(OUT, f"{d}_wd{wdtok}_s{s}.jsonl")
        t = time.time()
        summ, _ = run(cfg_for(d, wd, s, a.steps), out_path=out)
        print(f"[{i+1}/{len(cells)}] {d} wd{wd} s{s}: grok={summ.get('grok_step')} "
              f"wn={summ.get('final_wn_total'):.2f} acc={summ.get('final_test_acc'):.3f} "
              f"({time.time()-t:.0f}s)", flush=True)
    print("DONE B scale-up")


if __name__ == "__main__":
    main()
