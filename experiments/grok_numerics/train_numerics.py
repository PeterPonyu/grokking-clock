"""Numerics-vs-geometry grokking trainer.

One run = one (op, optimizer, weight_decay, dtype, head, init_scale, seed)
configuration on the modular-addition grokking testbed (mod-add p=97, the same tiny
~420k-param GrokTransformer, FULL-BATCH). It factorially manipulates the
NUMERICS axis — dtype in {fp32, fp64, bf16} x head in {softmax, stablemax,
sparsemax} — to adjudicate whether the grokking delay is NUMERICAL (Softmax
Collapse, Prieto et al. 2501.04697) or GEOMETRIC (norm-separation delay law,
2603.13331).

Reuses the grokking infra by import WITHOUT modifying it (spec-mandated pattern,
see degree_staircase/train_staircase.py:29-39): this dir is placed at the FRONT
of sys.path (so local modules win), the grokking dir is APPENDED to the back (we
only pull model/data/muon from there).

dtype scope (documented choice): FULL-MODEL. `--dtype` casts the whole model AND
the loss computation to the chosen dtype (model.to(dtype); data kept long for the
embedding lookup). This is the clean choice — it makes "numerical precision" a
single global knob rather than a loss-path-only patch — at the cost of a ~2-4x
slowdown for fp64 (no tensor cores) on the GPU. bf16 keeps the model in bf16
throughout (so both forward and backward feel the low-precision rounding that the
Softmax-Collapse account predicts should WORSEN grokking delay).

Per-eval jsonl logs: train/test acc+loss, memorize/grok steps, the norm-clock
variables (total/hidden/embed weight norms), and all 5 probes (grad_nlm_cosine,
logit_norm, softmax_saturation_rate, gradient_collapse_events, spectral_entropy).

Flags
-----
--smoke : print the labeled smoke lines, run <=1 step, write NO files, exit 0.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, asdict

# --- import the grokking infra without modifying it (spec-mandated pattern) ---
# Local dir MUST win for any name that collides with grokking (e.g. `data`), so
# put it at the FRONT of sys.path and the grokking dir at the BACK (we pull only
# model/data/muon from there).
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR in sys.path:
    sys.path.remove(_THIS_DIR)
sys.path.insert(0, _THIS_DIR)
_GROKKING_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "grokking"))
if _GROKKING_DIR not in sys.path:
    sys.path.append(_GROKKING_DIR)

import torch

from model import GrokTransformer                       # noqa: E402  (grokking infra)
from data import make_modular_dataset, train_test_split  # noqa: E402  (grokking infra)
from muon import Muon, split_params_for_muon            # noqa: E402  (grokking infra)

from heads import make_head, HEAD_NAMES                 # noqa: E402  (local)
from probes import (                                    # noqa: E402  (local)
    grad_nlm_cosine, logit_norm, softmax_saturation_rate,
    gradient_collapse_events, spectral_entropy,
)


DTYPES = {"fp32": torch.float32, "fp64": torch.float64, "bf16": torch.bfloat16}


@dataclass
class Config:
    # task / data (modular-addition testbed)
    p: int = 97
    op: str = "add"                  # "add" | "sub" | "mul"
    train_frac: float = 0.4
    # model
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    mlp_ratio: int = 4
    init_scale: float = 1.0          # Omnigrok-style init multiplier
    # NUMERICS axis
    dtype: str = "fp32"              # "fp32" | "fp64" | "bf16"  (FULL-MODEL cast)
    head: str = "softmax"            # "softmax" | "stablemax" | "sparsemax"
    # optimization
    optimizer: str = "adamw"         # "adamw" | "muon"
    lr: float = 1e-3                 # AdamW lr (and AdamW side of muon hybrid)
    muon_lr: float = 0.02            # Muon lr for hidden matrices
    weight_decay: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.98
    steps: int = 30000
    eval_every: int = 100
    seed: int = 0
    device: str = "cuda"
    memorize_thresh: float = 0.99
    grok_thresh: float = 0.95
    # probe switch: the fine-eval arm reads ONLY delay (mem/grok steps); probes
    # there both waste 20x eval overhead and risk perturbing knife-edge cells
    # (fp32 stablemax x muon is run-to-run bistable). Grid arms keep True.
    probes: bool = True


def build_model(cfg: Config, vocab_size: int, device: str, dtype: torch.dtype):
    model = GrokTransformer(
        vocab_size=vocab_size, seq_len=3, d_model=cfg.d_model,
        n_heads=cfg.n_heads, n_layers=cfg.n_layers, mlp_ratio=cfg.mlp_ratio,
        init_scale=cfg.init_scale,
    ).to(device)
    # FULL-MODEL dtype cast (documented choice). Embedding inputs stay long.
    model = model.to(dtype)
    return model


def build_optimizer(model, cfg: Config):
    """adamw or the muon/adamw hybrid split (same as grokking's train.py)."""
    if cfg.optimizer == "adamw":
        return [torch.optim.AdamW(
            model.parameters(), lr=cfg.lr,
            betas=(cfg.beta1, cfg.beta2), weight_decay=cfg.weight_decay)]
    elif cfg.optimizer == "muon":
        muon_p, adamw_p = split_params_for_muon(model)
        opt_muon = Muon(muon_p, lr=cfg.muon_lr, momentum=0.95, nesterov=True,
                        ns_steps=5, weight_decay=cfg.weight_decay)
        opt_adamw = torch.optim.AdamW(
            adamw_p, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2),
            weight_decay=cfg.weight_decay)
        return [opt_muon, opt_adamw]
    else:
        raise ValueError(cfg.optimizer)


@torch.no_grad()
def evaluate(model, X, Y, head):
    logits = model(X)
    loss = float(head(logits, Y))
    acc = float((logits.argmax(-1) == Y).float().mean())
    return loss, acc


@torch.no_grad()
def weight_norms(model):
    """Return (total_l2, hidden_l2, embed_l2) — the norm-clock variables."""
    total_sq = hidden_sq = embed_sq = 0.0
    for name, p in model.named_parameters():
        s = p.detach().float().pow(2).sum().item()
        total_sq += s
        if p.ndim == 2 and "emb" not in name and "unembed" not in name:
            hidden_sq += s
        if "emb" in name or "unembed" in name:
            embed_sq += s
    return total_sq ** 0.5, hidden_sq ** 0.5, embed_sq ** 0.5


def eval_probes(model, X, Y, head, mats, params_all):
    """All 5 probes at eval time. grad_nlm_cosine runs its own backward and
    restores the training grad; the rest are no-grad.
    """
    with torch.no_grad():
        logits = model(X)
        ln = logit_norm(logits)
        sat = softmax_saturation_rate(logits)
        spec = spectral_entropy(mats)
    # gradient_collapse_events needs a fresh task-grad snapshot; compute it from a
    # throwaway backward and restore (grad_nlm_cosine already does save/restore,
    # so we fold the collapse count into a single extra-backward pass).
    saved = [p.grad for p in params_all]
    try:
        model.zero_grad(set_to_none=True)
        loss = head(model(X), Y)
        loss.backward()
        n_collapse = gradient_collapse_events(mats)
    finally:
        for p, g in zip(params_all, saved):
            p.grad = g
    cos = grad_nlm_cosine(model, X, Y, head, params=mats)
    return {
        "grad_nlm_cos": cos,
        "logit_norm": ln,
        "sat_rate": sat,
        "grad_collapse_events": n_collapse,
        "spec_entropy": spec,
    }


def run(cfg: Config, out_path: str | None = None):
    torch.manual_seed(cfg.seed)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    dtype = DTYPES[cfg.dtype]

    X, Y = make_modular_dataset(cfg.p, cfg.op, device=device)
    vocab_size = cfg.p + 1
    (Xtr, Ytr), (Xte, Yte) = train_test_split(X, Y, cfg.train_frac, seed=cfg.seed)

    model = build_model(cfg, vocab_size, device, dtype)
    optimizers = build_optimizer(model, cfg)
    head = make_head(cfg.head)
    mats, _ = split_params_for_muon(model)
    params_all = list(model.parameters())

    history = []
    memorize_step = grok_step = None
    t0 = time.time()

    f = open(out_path, "w") if out_path else None
    if f:
        f.write(json.dumps({"_meta": asdict(cfg)}) + "\n")

    for step in range(cfg.steps + 1):
        if step % cfg.eval_every == 0:
            tr_loss, tr_acc = evaluate(model, Xtr, Ytr, head)
            te_loss, te_acc = evaluate(model, Xte, Yte, head)
            wn_total, wn_hidden, wn_embed = weight_norms(model)
            if memorize_step is None and tr_acc >= cfg.memorize_thresh:
                memorize_step = step
            if grok_step is None and te_acc >= cfg.grok_thresh:
                grok_step = step
            rec = {
                "step": step,
                "train_loss": tr_loss, "train_acc": tr_acc,
                "test_loss": te_loss, "test_acc": te_acc,
                "wn_total": wn_total, "wn_hidden": wn_hidden, "wn_embed": wn_embed,
            }
            if cfg.probes:
                rec.update(eval_probes(model, Xtr, Ytr, head, mats, params_all))
            history.append(rec)
            if f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            if grok_step is not None and te_acc >= 0.999 and step - grok_step >= 500:
                break

        # full-batch gradient step
        model.train()
        logits = model(Xtr)
        loss = head(logits, Ytr)
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        loss.backward()
        for opt in optimizers:
            opt.step()

    elapsed = time.time() - t0
    delay_ratio = (grok_step / memorize_step) if (memorize_step and grok_step) else None
    summary = {
        **asdict(cfg),
        "memorize_step": memorize_step,
        "grok_step": grok_step,
        "delay_ratio": delay_ratio,
        "final_train_acc": history[-1]["train_acc"],
        "final_test_acc": history[-1]["test_acc"],
        "final_wn_total": history[-1]["wn_total"],
        "final_wn_hidden": history[-1]["wn_hidden"],
        "final_logit_norm": history[-1].get("logit_norm"),
        "final_sat_rate": history[-1].get("sat_rate"),
        "final_spec_entropy": history[-1].get("spec_entropy"),
        "n_params": sum(p.numel() for p in model.parameters()),
        "elapsed_sec": elapsed,
        "stopped_step": history[-1]["step"],
    }
    if f:
        f.write(json.dumps({"_summary": summary}) + "\n")
        f.close()
    return summary, history


# ---------------------------------------------------------------------------
# Smoke: labeled lines, <=1 training step, NO files, exit 0, <60s.
# ---------------------------------------------------------------------------
def run_smoke():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    cfg = Config(optimizer="muon", dtype="fp32", head="softmax", seed=0)
    dtype = DTYPES[cfg.dtype]

    # 1. dataset shape (mod-add p=97)
    X, Y = make_modular_dataset(cfg.p, cfg.op, device=device)
    vocab_size = cfg.p + 1
    (Xtr, Ytr), _ = train_test_split(X, Y, cfg.train_frac, seed=0)
    print(f"SMOKE DATASET SHAPE: X={tuple(X.shape)}, Y={tuple(Y.shape)}, "
          f"vocab={vocab_size}, p={cfg.p} (mod-add)")

    # 2. param count
    model = build_model(cfg, vocab_size, device, dtype)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"SMOKE PARAM COUNT: {n_params}")

    # 3. forward + loss (standard softmax head)
    head = make_head("softmax")
    logits = model(Xtr)
    loss = head(logits, Ytr)
    print(f"SMOKE FORWARD LOSS: {loss.detach().item():.6f}")

    # 4. one optimizer step (muon/adamw hybrid)
    optimizers = build_optimizer(model, cfg)
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)
    loss.backward()
    for opt in optimizers:
        opt.step()
    print("SMOKE OPTIMIZER STEP: OK")

    # 5. bonus: all heads + all probes exercised end-to-end on the untrained model
    mats, _ = split_params_for_muon(model)
    with torch.no_grad():
        stable_loss = float(make_head("stablemax")(model(Xtr), Ytr))
        _ = float(make_head("sparsemax")(model(Xtr), Ytr))  # exercise sparsemax too
        sat = softmax_saturation_rate(model(Xtr))
        spec = spectral_entropy(mats)
    cos = grad_nlm_cosine(model, Xtr, Ytr, head, params=mats)  # own backward
    print(f"SMOKE NUMERICS PROBE: stablemax_loss={stable_loss:.4f} "
          f"grad_nlm_cos={cos:.4f} sat_rate={sat:.4f} spec_entropy={spec:.4f}")


def parse_args() -> tuple[Config, bool]:
    ap = argparse.ArgumentParser(description="numerics-vs-geometry grokking trainer")
    ap.add_argument("--smoke", action="store_true",
                    help="Run smoke checks and exit (no files written)")
    defaults = asdict(Config())
    for k, v in defaults.items():
        ap.add_argument(f"--{k}", type=type(v) if v is not None else str, default=v)
    a = vars(ap.parse_args())
    smoke = a.pop("smoke")
    cfg = Config(**a)
    if cfg.dtype not in DTYPES:
        raise SystemExit(f"--dtype must be one of {list(DTYPES)}")
    if cfg.head not in HEAD_NAMES:
        raise SystemExit(f"--head must be one of {HEAD_NAMES}")
    return cfg, smoke


if __name__ == "__main__":
    cfg, smoke = parse_args()
    if smoke:
        run_smoke()
        sys.exit(0)
    summary, _ = run(cfg, out_path=None)
    print(json.dumps(summary, indent=2))
