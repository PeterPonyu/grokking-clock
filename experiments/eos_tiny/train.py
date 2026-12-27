"""Full-batch GD trainer that tracks the Edge-of-Stability sharpness law (003-K2).

One run = one (lr/eta, attn_temp, n_layers, seed, ...) configuration. We train a
tiny softmax transformer with plain full-batch SGD (no momentum by default) and,
every `eval_every` steps, measure:
  - train/test loss + acc
  - lambda_max of the loss Hessian (sharpness) via hessian.top_eigenvalue
  - the EoS threshold 2/eta
  - the ratio lambda_max * eta / 2  (== 1 at the edge of stability)

The K2 prediction: sharpness rises (progressive sharpening) and clamps near
2/eta (ratio ~ 1), even with softmax attention.

Metrics are appended as JSON lines to an output file (real runs only); a summary
dict is returned. Mirrors the grokking train.py Config/argparse pattern.

`--smoke` runs the minimal end-to-end contract (NO files written, <60s):
  SMOKE DATASET SHAPE / PARAM COUNT / FORWARD LOSS / OPTIMIZER STEP / HESSIAN LAMBDA_MAX
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, asdict

import torch
import torch.nn.functional as F

from data import make_sparse_parity_dataset, train_test_split
from hessian import top_eigenvalue
from model import TinyTransformer


@dataclass
class Config:
    # data
    n_samples: int = 512
    seq_len: int = 16
    vocab_size: int = 8
    k: int = 3
    train_frac: float = 0.8
    # model
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 1
    mlp_ratio: int = 4
    attn_temp: float = 1.0          # K2 axis #2: QK temperature
    init_scale: float = 1.0
    # optim  (plain full-batch SGD, no momentum by default)
    lr: float = 0.02                # eta = the central EoS axis
    momentum: float = 0.0
    weight_decay: float = 0.0
    # loss (P1 MSE clamp vs P3 CE departure)
    loss_type: str = "ce"           # "ce" | "mse" (0.5*SSE on logits vs one-hot)
    # schedule
    steps: int = 3000
    eval_every: int = 50
    hvp_iters: int = 20             # power-iteration steps per sharpness measure
    seed: int = 0
    device: str = "cuda"


def make_loss(loss_type: str, n_classes: int):
    """Return loss(logits, Y). Train step, evaluate, and the HVP closure must all
    use the SAME function — the 2/eta clamp is only meaningful for the Hessian of
    the loss actually being descended."""
    if loss_type == "ce":
        return lambda logits, Y: F.cross_entropy(logits, Y)
    if loss_type == "mse":
        def mse(logits, Y):
            onehot = F.one_hot(Y, n_classes).float()
            return 0.5 * ((logits - onehot) ** 2).sum(dim=1).mean()
        return mse
    raise ValueError(f"unknown loss_type {loss_type!r}")


@torch.no_grad()
def evaluate(model, X, Y, loss_fn):
    logits = model(X)
    loss = loss_fn(logits, Y).item()
    acc = (logits.argmax(-1) == Y).float().mean().item()
    return loss, acc


def attn_entropy_mean(model) -> float | None:
    """Mean of the per-block softmax-entropy probes from the most recent forward."""
    vals = [blk.last_attn_entropy for blk in model.blocks
            if getattr(blk, "last_attn_entropy", None) is not None]
    return float(sum(v.item() for v in vals) / len(vals)) if vals else None


def build_dataset(cfg: Config, device: str):
    X, Y, meta = make_sparse_parity_dataset(
        n_samples=cfg.n_samples, seq_len=cfg.seq_len, vocab_size=cfg.vocab_size,
        k=cfg.k, seed=cfg.seed, device=device,
    )
    return X, Y, meta


def build_model(cfg: Config, meta: dict, device: str):
    return TinyTransformer(
        vocab_size=meta["vocab_size"], seq_len=meta["seq_len"],
        n_classes=meta["n_classes"], d_model=cfg.d_model, n_heads=cfg.n_heads,
        n_layers=cfg.n_layers, mlp_ratio=cfg.mlp_ratio, attn_temp=cfg.attn_temp,
        init_scale=cfg.init_scale,
    ).to(device)


def run(cfg: Config, out_path: str | None = None):
    torch.manual_seed(cfg.seed)
    device = cfg.device if torch.cuda.is_available() else "cpu"

    X, Y, meta = build_dataset(cfg, device)
    (Xtr, Ytr), (Xte, Yte) = train_test_split(X, Y, cfg.train_frac, seed=cfg.seed)
    model = build_model(cfg, meta, device)

    loss_fn = make_loss(cfg.loss_type, meta["n_classes"])

    def hvp_loss(m, data):
        Xb, Yb = data
        return loss_fn(m(Xb), Yb)

    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr,
                          momentum=cfg.momentum, weight_decay=cfg.weight_decay)

    threshold = 2.0 / cfg.lr   # the EoS / progressive-sharpening ceiling
    history = []
    t0 = time.time()

    f = open(out_path, "w") if out_path else None
    if f:
        f.write(json.dumps({"_meta": {**asdict(cfg), "dataset_meta": meta}}) + "\n")

    for step in range(cfg.steps + 1):
        if step % cfg.eval_every == 0:
            tr_loss, tr_acc = evaluate(model, Xtr, Ytr, loss_fn)
            ent = attn_entropy_mean(model)   # from the train-set forward just done
            te_loss, te_acc = evaluate(model, Xte, Yte, loss_fn)
            lam = top_eigenvalue(model, hvp_loss, (Xtr, Ytr),
                                 iters=cfg.hvp_iters, seed=cfg.seed)
            rec = {
                "step": step,
                "train_loss": tr_loss, "train_acc": tr_acc,
                "test_loss": te_loss, "test_acc": te_acc,
                "lambda_max": lam,
                "eos_threshold": threshold,
                "ratio": lam * cfg.lr / 2.0,   # == lam / (2/eta); ~1 at the edge
                "attn_entropy": ent,
            }
            history.append(rec)
            if f:
                f.write(json.dumps(rec) + "\n")
                f.flush()

        # full-batch gradient step
        model.train()
        logits = model(Xtr)
        loss = loss_fn(logits, Ytr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    elapsed = time.time() - t0
    summary = {
        **asdict(cfg),
        "dataset_meta": meta,
        "final_train_acc": history[-1]["train_acc"],
        "final_test_acc": history[-1]["test_acc"],
        "final_lambda_max": history[-1]["lambda_max"],
        "final_ratio": history[-1]["ratio"],
        "max_lambda_max": max(h["lambda_max"] for h in history),
        "eos_threshold": threshold,
        "n_params": sum(p.numel() for p in model.parameters()),
        "elapsed_sec": elapsed,
    }
    if f:
        f.write(json.dumps({"_summary": summary}) + "\n")
        f.close()
    return summary, history


def smoke(cfg: Config):
    """Minimal end-to-end probe. NO files written, max 1 training step, no eval loop.

    Prints the exact labeled contract lines and exits.
    """
    torch.manual_seed(cfg.seed)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    # Keep the smoke batch tiny to stay memory-safe alongside a busy GPU.
    cfg.n_samples = min(cfg.n_samples, 64)

    X, Y, meta = build_dataset(cfg, device)
    print(f"SMOKE DATASET SHAPE: X {tuple(X.shape)}, y {tuple(Y.shape)}")

    model = build_model(cfg, meta, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"SMOKE PARAM COUNT: {n_params}")

    loss_fn = make_loss(cfg.loss_type, meta["n_classes"])
    logits = model(X)
    loss = loss_fn(logits, Y)
    print(f"SMOKE FORWARD LOSS ({cfg.loss_type}): {loss.item()}")
    print(f"SMOKE ATTN ENTROPY: {attn_entropy_mean(model)}")

    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr,
                          momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    print("SMOKE OPTIMIZER STEP: OK")

    # Prove the HVP probe works end-to-end with a few power iterations.
    lam = top_eigenvalue(model, lambda m, d: loss_fn(m(d[0]), d[1]), (X, Y),
                         iters=5, seed=cfg.seed)
    print(f"SMOKE HESSIAN LAMBDA_MAX: {lam}")


def parse_args() -> tuple[Config, bool]:
    ap = argparse.ArgumentParser()
    for key, val in asdict(Config()).items():
        ap.add_argument(f"--{key}", type=type(val) if val is not None else str,
                        default=val)
    ap.add_argument("--smoke", action="store_true",
                    help="run the minimal end-to-end contract (no files written)")
    a = vars(ap.parse_args())
    is_smoke = a.pop("smoke")
    return Config(**a), is_smoke


if __name__ == "__main__":
    cfg, is_smoke = parse_args()
    if is_smoke:
        smoke(cfg)
    else:
        summary, _ = run(cfg, out_path=None)
        print(json.dumps(summary, indent=2))
