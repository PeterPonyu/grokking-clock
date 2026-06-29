"""Direction 018 / Bundle-B optional — the EoS-2/eta sharpness arm (chartered).

The 018 charter's in-scope quantities are the cross-objective SHIFT of {lambda_c,
delay-slope, EoS-2/eta}. Stage-A/B closed lambda_c + delay. This arm adds the EoS
piece: it tracks the loss-Hessian sharpness lambda_max(grad^2 L) over training and
asks whether the sharpness signature SHIFTS across training objectives (softmax-CE /
prob-MSE / StableMax-CE) with grokking held fixed.

WHY THIS IS WELL-POSED HERE. The 018 testbed (grok_numerics) trains FULL-BATCH
(train_numerics.run: logits = model(Xtr) on the whole train split), so lambda_max is
the exact full-loss sharpness the Edge-of-Stability law is about (no minibatch
noise). The instrument is eos_tiny.hessian.top_eigenvalue (HVP power iteration,
self-tested to rel_err<1e-3 on an analytic quadratic).

HONEST SCOPE on "2/eta": the classical EoS bound sharpness -> 2/eta is a plain-GD
result (Cohen 2021). Under AdamW the adaptive-EoS threshold differs by a
preconditioner-dependent constant (Cohen 2022), so we do NOT assert a hard 2/eta
law under AdamW. The PRIMARY readout is the CROSS-OBJECTIVE sharpness shift (the
chartered quantity); 2/lr is plotted only as the GD reference line. We hold grokking
fixed by running at lambda=0.1 (above prob-MSE's lambda_c~=0.03 from 018) so all
three objectives grok and the comparison is sharpness-at-fixed-outcome.

Non-invasive: reuses grok_numerics builders (build_model/build_optimizer/make_head/
make_modular_dataset/train_test_split) VERBATIM and mirrors run()'s exact full-batch
step loop; the only addition is a read-only sharpness probe at eval steps. objectives
is imported to register mse/logit_mse into the head registry.

Output: ../../experiments/results/objective_eos/<name>.jsonl  (own namespace).

  python run_eos_sharpness.py --smoke
  python run_eos_sharpness.py --dry-run
  python run_eos_sharpness.py [--optimizers adamw,muon] [--objectives softmax,mse,stablemax]
                              [--lam 0.1] [--seeds 2] [--steps 15000] [--probe-every 500]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

_THIS = os.path.dirname(os.path.abspath(__file__))
_EXP = os.path.dirname(_THIS)
_GN = os.path.join(_EXP, "grok_numerics")
for p in (_THIS, _GN, _EXP):
    if p not in sys.path:
        sys.path.insert(0, p)

import objectives  # noqa: E402  (registers mse / logit_mse)
from train_numerics import (  # noqa: E402
    Config, build_model, build_optimizer, make_modular_dataset,
    train_test_split, evaluate, DTYPES)
from heads import make_head  # noqa: E402

# Load eos_tiny's self-tested HVP probe by file path. We deliberately do NOT put
# eos_tiny/ on sys.path: it has its own model.py (TinyTransformer) that would shadow
# grokking's model.py (GrokTransformer) which train_numerics imports. hessian.py only
# needs torch, so importlib-loading it in isolation is safe.
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location(
    "eos_hessian", os.path.join(_EXP, "eos_tiny", "hessian.py"))
assert _spec and _spec.loader, "could not locate eos_tiny/hessian.py"
_hess = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_hess)
_top_eigenvalue = _hess.top_eigenvalue


def sharpness(model, loss_fn, data):
    """lambda_max via HVP power iteration, forcing the MATH SDPA backend.

    GrokTransformer uses fused scaled_dot_product_attention; its flash/efficient
    backends have no double-backward, which the Hessian-vector product needs. The
    MATH backend is the differentiable reference impl (same forward values, slower),
    so we wrap ONLY the probe in it — training keeps the fast backend untouched.
    """
    try:
        from torch.nn.attention import sdpa_kernel, SDPBackend
        with sdpa_kernel([SDPBackend.MATH]):
            return _top_eigenvalue(model, loss_fn, data, iters=20, seed=0)
    except Exception:
        with torch.backends.cuda.sdp_kernel(
                enable_math=True, enable_flash=False, enable_mem_efficient=False):
            return _top_eigenvalue(model, loss_fn, data, iters=20, seed=0)

objectives.register()

OUT = os.path.join(_THIS, "..", "..", "experiments", "results", "objective_eos")


def _name(opt, obj, lam, seed):
    return f"{obj}_wd{lam:g}_{opt}_s{seed}".replace(".", "p")


def run_one(opt, obj, lam, seed, steps, probe_every, out_path):
    """Mirror train_numerics.run's full-batch loop + a read-only sharpness probe."""
    cfg = Config(op="add", head=obj, dtype="fp32", optimizer=opt,
                 weight_decay=lam, seed=seed, steps=steps, eval_every=probe_every,
                 probes=False)
    torch.manual_seed(cfg.seed)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    dtype = DTYPES[cfg.dtype]
    X, Y = make_modular_dataset(cfg.p, cfg.op, device=device)
    vocab_size = cfg.p + 1
    (Xtr, Ytr), (Xte, Yte) = train_test_split(X, Y, cfg.train_frac, seed=cfg.seed)
    model = build_model(cfg, vocab_size, device, dtype)
    optimizers = build_optimizer(model, cfg)
    head = make_head(cfg.head)
    # 2/eta reference: the GD-EoS line. For AdamW eta=lr; for Muon hidden mats it is
    # muon_lr but orthogonalized updates make 2/eta heuristic -> reported, not claimed.
    eta_ref = cfg.muon_lr if opt == "muon" else cfg.lr
    two_over_eta = 2.0 / eta_ref

    def loss_fn(m, data):
        Xb, Yb = data
        return head(m(Xb), Yb)

    f = open(out_path, "w") if out_path else None
    if f:
        f.write(json.dumps({"_meta": {**{k: getattr(cfg, k) for k in
                ("op", "head", "optimizer", "weight_decay", "seed", "lr", "muon_lr",
                 "d_model", "n_layers")}, "two_over_eta_ref": two_over_eta}}) + "\n")
    memorize_step = grok_step = None
    hist = []
    for step in range(cfg.steps + 1):
        if step % cfg.eval_every == 0:
            tr_loss, tr_acc = evaluate(model, Xtr, Ytr, head)
            te_loss, te_acc = evaluate(model, Xte, Yte, head)
            sharp = sharpness(model, loss_fn, (Xtr, Ytr))
            if memorize_step is None and tr_acc >= cfg.memorize_thresh:
                memorize_step = step
            if grok_step is None and te_acc >= cfg.grok_thresh:
                grok_step = step
            rec = {"step": step, "train_acc": tr_acc, "test_acc": te_acc,
                   "train_loss": tr_loss, "test_loss": te_loss,
                   "sharpness": float(sharp), "ratio_to_2_over_eta": float(sharp / two_over_eta)}
            hist.append(rec)
            if f:
                f.write(json.dumps(rec) + "\n"); f.flush()
            if grok_step is not None and te_acc >= 0.999 and step - grok_step >= 500:
                break
        model.train()
        loss = head(model(Xtr), Ytr)
        for opt_ in optimizers:
            opt_.zero_grad(set_to_none=True)
        loss.backward()
        for opt_ in optimizers:
            opt_.step()

    sharp_at_grok = next((r["sharpness"] for r in hist
                          if grok_step is not None and r["step"] >= grok_step), None)
    summary = {"_summary": True, "optimizer": opt, "head": obj, "weight_decay": lam,
               "seed": seed, "memorize_step": memorize_step, "grok_step": grok_step,
               "final_test_acc": hist[-1]["test_acc"], "two_over_eta_ref": two_over_eta,
               "sharpness_final": hist[-1]["sharpness"],
               "sharpness_at_grok": sharp_at_grok,
               "sharpness_max": max(r["sharpness"] for r in hist)}
    if f:
        f.write(json.dumps(summary) + "\n"); f.close()
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--optimizers", default="adamw,muon")
    ap.add_argument("--objectives", default="softmax,mse,stablemax")
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--probe-every", type=int, default=500)
    args = ap.parse_args()

    if args.smoke:
        s = run_one("adamw", "mse", 0.1, 0, steps=200, probe_every=100, out_path=None)
        assert s["sharpness_final"] > 0 and "sharpness_max" in s
        print(f"SMOKE eos_sharpness adamw/mse 200-step: sharp_final={s['sharpness_final']:.2f} "
              f"2/eta={s['two_over_eta_ref']:.1f} OK")
        print("RUN_EOS_SHARPNESS SMOKE PASS")
        return

    opts = [o.strip() for o in args.optimizers.split(",") if o.strip()]
    objs = [o.strip() for o in args.objectives.split(",") if o.strip()]
    cells = [(opt, obj, s) for opt in opts for obj in objs for s in range(args.seeds)]
    if args.dry_run:
        print(f"[objective_eos] {len(cells)} cells (lam={args.lam}, steps={args.steps})")
        for opt, obj, s in cells:
            print("  ", _name(opt, obj, args.lam, s))
        return

    os.makedirs(OUT, exist_ok=True)
    print(f"[objective_eos] {len(cells)} cells -> {OUT}", flush=True)
    for i, (opt, obj, s) in enumerate(cells):
        name = _name(opt, obj, args.lam, s)
        path = os.path.join(OUT, name + ".jsonl")
        if os.path.exists(path):
            with open(path) as fh:
                if any('"_summary"' in ln for ln in fh):
                    print(f"[{i+1}/{len(cells)}] skip {name}", flush=True)
                    continue
        t0 = time.time()
        summ = run_one(opt, obj, args.lam, s, args.steps, args.probe_every, path)
        print(f"[{i+1}/{len(cells)}] {name}: grok={summ['grok_step']} "
              f"sharp@grok={summ['sharpness_at_grok']} sharp_max={summ['sharpness_max']:.1f} "
              f"2/eta={summ['two_over_eta_ref']:.1f} test={summ['final_test_acc']:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)
    print("[objective_eos] DONE", flush=True)


if __name__ == "__main__":
    main()
