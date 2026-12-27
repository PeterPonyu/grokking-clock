"""Objective-family losses (the OBJECTIVE axis).

Extends the loss-head registry (`grok_numerics/heads.py`, which provides the
classification heads softmax-CE / StableMax-CE / sparsemax) with REGRESSION-style
objectives so the SAME trainer (`grok_numerics/train_numerics.run`) can swap the
training objective behind `cfg.head`:

  - mse        : probability-space MSE.  mean_n || softmax(logits) - onehot ||^2
  - logit_mse  : logit-space MSE.        mean_n || logits - onehot ||^2
                 (the "MSE grokking" setup of 2501.04697's qualitative contrast)

Both expose the numerics head interface  head(logits, target_idx) -> scalar loss  and
head.probs(logits) -> [N,C]; the trainer's accuracy is argmax(logits)==target for
EVERY head (verified in train_numerics.evaluate), so regression objectives plug in
without touching the trainer. Registering here mutates heads.LossHead._REGISTRY so
that grok_numerics.make_head("mse"/"logit_mse") resolves — import this module
before constructing the head.

masked-diffusion (MD): NOT a pure head swap — it needs input-token corruption in
the data path (2601.22450 masks input bits at a sampled rate), so it lives in a
custom run loop (Stage-B), not this registry. Stub `md_note()` documents that.

Run `python objectives.py` for the self-test (finite + non-degenerate gradient,
valid argmax, onehot construction from class indices).
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

# import the heads of grok_numerics to reuse softmax/stablemax and the registry
_GN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "grok_numerics")
if _GN not in sys.path:
    sys.path.insert(0, _GN)
import heads as _heads  # noqa: E402


def _onehot(target: torch.Tensor, n_classes: int, dtype) -> torch.Tensor:
    return F.one_hot(target, num_classes=n_classes).to(dtype)


# ---------------------------------------------------------------------------
# probability-space MSE
# ---------------------------------------------------------------------------
def mse_probs(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits, dim=-1)


def mse_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = torch.softmax(logits, dim=-1)
    oh = _onehot(target, logits.shape[-1], p.dtype)
    return ((p - oh) ** 2).sum(dim=-1).mean()


# ---------------------------------------------------------------------------
# logit-space MSE (regress logits toward the one-hot vertex)
# ---------------------------------------------------------------------------
def logit_mse_probs(logits: torch.Tensor) -> torch.Tensor:
    # for reporting only; argmax(logits) is the prediction
    return torch.softmax(logits, dim=-1)


def logit_mse_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    oh = _onehot(target, logits.shape[-1], logits.dtype)
    return ((logits - oh) ** 2).sum(dim=-1).mean()


def md_note() -> str:
    return ("masked-diffusion objective requires input-token corruption in the "
            "data path (Stage-B custom run loop); not a head-registry swap.")


# ---------------------------------------------------------------------------
# register into the grok_numerics registry so grok_numerics.make_head picks these up
# ---------------------------------------------------------------------------
def register():
    _heads.LossHead._REGISTRY.setdefault("mse", (mse_loss, mse_probs))
    _heads.LossHead._REGISTRY.setdefault("logit_mse", (logit_mse_loss, logit_mse_probs))
    # keep HEAD_NAMES in sync if referenced elsewhere
    try:
        _heads.HEAD_NAMES = list(_heads.LossHead._REGISTRY.keys())
    except Exception:
        pass


register()


# ---------------------------------------------------------------------------
def _self_test() -> int:
    torch.manual_seed(0)
    N, C = 16, 97
    target = torch.randint(0, C, (N,))
    logits = torch.randn(N, C, requires_grad=True)
    ok = True
    for name in ("mse", "logit_mse"):
        head = _heads.make_head(name)
        loss = head(logits, target)
        g, = torch.autograd.grad(loss, logits, retain_graph=True)
        finite = bool(torch.isfinite(loss) and torch.isfinite(g).all())
        nondegen = float(g.abs().mean()) > 1e-8
        p = head.probs(logits.detach())
        valid = bool((p >= -1e-6).all() and torch.allclose(p.sum(-1), torch.ones(N), atol=1e-4))
        print(f"  {name:10s} loss={float(loss):.4f} |grad|={float(g.abs().mean()):.3e} "
              f"finite={finite} nondegen={nondegen} simplex={valid}")
        ok = ok and finite and nondegen and valid
    # registry resolves through grok_numerics
    for name in ("softmax", "stablemax", "mse", "logit_mse"):
        try:
            _heads.make_head(name)
        except Exception as e:
            ok = False
            print(f"    FAIL: make_head({name!r}) -> {e}")
    print("OBJECTIVES SELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_self_test())
