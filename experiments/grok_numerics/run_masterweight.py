#!/usr/bin/env python3
"""B practicality arm: bf16 compute + fp32 MASTER WEIGHTS.

The paper's bf16 result (decoupled weight decay rounded away, final ||w||
lambda-invariant, delay-lambda slope 0.00) is a property of the PURE-bf16 /
no-master-weight update path. Real mixed-precision training keeps fp32 master
weights, where the decay update (~eta*lambda*w, well above the fp32 ulp) is
representable. Prediction (Proposition 1 direction): master weights restore
the fp32 behaviour -- final ||w|| decreasing in lambda and a delay-lambda
response -- so the artifact is confined to the no-master path.

Implementation: fp32 master model owns the optimizer (AdamW, decoupled decay
in fp32); a bf16 compute model does forward/backward each step; grads are
copied master-ward in fp32; after opt.step() master params are re-cast into
the compute model. Same testbed, lambda ladder {0, 0.01, 0.1, 1}, 3 seeds.

Modes: --smoke (300 steps, no writes) | --pilot (1 seed x 4 lambdas)
       | --full (3 seeds x 4 lambdas; skips completed)
"""
import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "grok_numerics"))

import train_numerics as TN  # noqa: E402
from train_numerics import (Config, build_model, build_optimizer, evaluate,  # noqa: E402
                            weight_norms)
from heads import make_head  # noqa: E402

OUT = ROOT / "experiments" / "results" / "grok_numerics_masterweight"
LAMBDAS = [0.0, 0.01, 0.1, 1.0]


def wd_tag(wd):
    return {0.0: "wd0", 0.01: "wd0p01", 0.1: "wd0p1", 1.0: "wd1"}[wd]


def run_master(cfg: Config, out_path=None):
    """train_numerics.run() with an fp32 master + bf16 compute split."""
    torch.manual_seed(cfg.seed)
    device = cfg.device if torch.cuda.is_available() else "cpu"

    X, Y = TN.make_modular_dataset(cfg.p, cfg.op, device=device)
    vocab = cfg.p + 1
    (Xtr, Ytr), (Xte, Yte) = TN.train_test_split(X, Y, cfg.train_frac,
                                                 seed=cfg.seed)

    # fp32 master owns the optimizer; bf16 compute model does fwd/bwd.
    master = build_model(cfg, vocab, device, torch.float32)
    compute = build_model(cfg, vocab, device, torch.bfloat16)
    with torch.no_grad():
        for pc, pm in zip(compute.parameters(), master.parameters()):
            pc.copy_(pm.to(torch.bfloat16))
    optimizers = build_optimizer(master, cfg)
    head = make_head(cfg.head)

    history, memorize_step, grok_step = [], None, None
    t0 = time.time()
    f = open(out_path, "w") if out_path else None
    if f:
        meta = {**asdict(cfg), "dtype": "bf16_master_fp32"}
        f.write(json.dumps({"_meta": meta}) + "\n")

    for step in range(cfg.steps + 1):
        if step % cfg.eval_every == 0:
            tr_loss, tr_acc = evaluate(compute, Xtr, Ytr, head)
            te_loss, te_acc = evaluate(compute, Xte, Yte, head)
            wn_total, wn_hidden, wn_embed = weight_norms(master)
            if memorize_step is None and tr_acc >= cfg.memorize_thresh:
                memorize_step = step
            if grok_step is None and te_acc >= cfg.grok_thresh:
                grok_step = step
            rec = {"step": step, "train_loss": tr_loss, "train_acc": tr_acc,
                   "test_loss": te_loss, "test_acc": te_acc,
                   "wn_total": wn_total, "wn_hidden": wn_hidden,
                   "wn_embed": wn_embed}
            history.append(rec)
            if f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            if grok_step is not None and te_acc >= 0.999 and \
                    step - grok_step >= 500:
                break

        compute.train()
        logits = compute(Xtr)
        loss = head(logits, Ytr)
        for o in optimizers:
            o.zero_grad(set_to_none=True)
        for p in compute.parameters():
            p.grad = None
        loss.backward()
        with torch.no_grad():
            for pc, pm in zip(compute.parameters(), master.parameters()):
                pm.grad = (pc.grad.to(torch.float32)
                           if pc.grad is not None else None)
        for o in optimizers:
            o.step()
        with torch.no_grad():
            for pc, pm in zip(compute.parameters(), master.parameters()):
                pc.copy_(pm.to(torch.bfloat16))

    delay = (grok_step / memorize_step) if (memorize_step and grok_step) else None
    summary = {**asdict(cfg), "dtype": "bf16_master_fp32",
               "memorize_step": memorize_step, "grok_step": grok_step,
               "delay_ratio": delay,
               "final_train_acc": history[-1]["train_acc"],
               "final_test_acc": history[-1]["test_acc"],
               "final_wn_total": history[-1]["wn_total"],
               "final_wn_hidden": history[-1]["wn_hidden"],
               "elapsed_sec": time.time() - t0,
               "stopped_step": history[-1]["step"]}
    if f:
        f.write(json.dumps({"_summary": summary}) + "\n")
        f.close()
    return summary, history


def cells(seeds):
    return [(wd, s) for wd in LAMBDAS for s in seeds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        cfg = Config(optimizer="adamw", dtype="bf16", head="softmax",
                     weight_decay=1.0, seed=0, steps=300, eval_every=100,
                     probes=False)
        summary, history = run_master(cfg, out_path=None)
        wns = [round(r["wn_total"], 4) for r in history]
        assert all(torch.isfinite(torch.tensor(r["train_loss"])).item()
                   for r in history), "non-finite loss"
        moved = abs(wns[-1] - wns[0]) > 1e-3
        print(f"wn_total trajectory: {wns}")
        print("SMOKE " + ("PASS: finite loss; master-weight norm responds "
                          "to wd=1.0 within 300 steps"
                          if moved else
                          "FAIL: weight norm did not move under wd=1.0 -- "
                          "master path not wired"))
        return

    OUT.mkdir(parents=True, exist_ok=True)
    todo = cells([0]) if args.pilot else cells([0, 1, 2]) if args.full else []
    if not todo:
        ap.print_help()
        return
    for wd, seed in todo:
        out = OUT / f"bf16master_softmax_adamw_{wd_tag(wd)}_s{seed}.jsonl"
        if out.exists():
            last = None
            for line in out.read_text().splitlines():
                if line.strip():
                    last = json.loads(line)
            if isinstance(last, dict) and "_summary" in last:
                print(f"skip {out.name}")
                continue
        cfg = Config(optimizer="adamw", dtype="bf16", head="softmax",
                     weight_decay=wd, seed=seed, probes=False)
        summary, _ = run_master(cfg, out_path=str(out))
        print(f"{out.name}: mem={summary['memorize_step']} "
              f"grok={summary['grok_step']} "
              f"wn={summary['final_wn_total']:.2f} "
              f"({summary['elapsed_sec']/60:.1f} min)")


if __name__ == "__main__":
    main()
