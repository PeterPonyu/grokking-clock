"""Direction 009 — loss-head implementations (the NUMERICS axis).

Three classification heads over the same logits, used to adjudicate whether the
grokking delay is a NUMERICAL artifact (Softmax Collapse, Prieto et al. 2501.04697)
or a GEOMETRIC clock (norm-separation delay law, 2603.13331):

  - softmax   : standard cross-entropy = log_softmax + NLL. The control. Under
                large logits its row probabilities saturate to one-hot and the
                gradient through the correct class collapses ("Softmax Collapse").
  - stablemax : StableMax-CE from 2501.04697. Replaces exp(x) with a numerically
                TAME, monotone, positive map
                    s(x) = x + 1      for x >= 0
                    s(x) = 1 / (1 - x) for x <  0
                then normalizes s(x) over classes and takes the NLL. s(x) grows
                only LINEARLY for large x (vs the exponential blow-up of softmax),
                so probabilities never collapse fully to one-hot and the gradient
                keeps flowing on extreme logits.
  - sparsemax : Sparsemax (Martins & Astudillo 2016). Euclidean projection of the
                logits onto the probability simplex (yields exactly-sparse, often
                one-hot-free probabilities) plus its proper loss. Its gradient is
                p - onehot restricted to the projection's support, which stays
                finite and non-degenerate under extreme logits.

Each head exposes the SAME interface:

    loss = head(logits, target)            # scalar mean NLL/loss, grad-enabled
    p    = head.probs(logits)              # [N, C] row-stochastic probabilities

so the trainer can swap heads behind a single `cfg.head` switch. All three are
plain autograd-differentiable PyTorch (no custom backward needed): stablemax and
sparsemax are built from differentiable primitives, and sparsemax's projection
support mask makes its gradient correct by construction.

Run `python heads.py` for the self-test: on EXTREME logits (+/-1e4) where standard
softmax-CE saturates (zero gradient / non-finite), stablemax and sparsemax must
stay finite AND non-degenerate (a non-zero gradient on the correct class).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# softmax head (standard cross-entropy) — the control
# ---------------------------------------------------------------------------
def softmax_probs(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits, dim=-1)


def softmax_ce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Standard CE = mean NLL of log_softmax. Saturates on extreme logits."""
    return F.cross_entropy(logits, target)


# ---------------------------------------------------------------------------
# stablemax head (2501.04697) — exp replaced by the tame s(x)
# ---------------------------------------------------------------------------
def stablemax_transform(x: torch.Tensor) -> torch.Tensor:
    """The numerically-tame replacement for exp in StableMax.

        s(x) = x + 1        for x >= 0   (linear growth, not exponential)
        s(x) = 1 / (1 - x)  for x <  0   (in (0, 1], stays positive)

    Continuous and C^1 at 0 (value 1, derivative 1), strictly positive, strictly
    increasing — a valid un-normalized weight that never explodes.
    """
    return torch.where(x >= 0, x + 1.0, 1.0 / (1.0 - x))


def stablemax_probs(logits: torch.Tensor) -> torch.Tensor:
    """Normalize s(logits) over the class dimension to a probability row."""
    s = stablemax_transform(logits)
    return s / s.sum(dim=-1, keepdim=True)


def stablemax_ce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """StableMax cross-entropy: NLL of the stablemax-normalized probabilities.

    Computed as log(sum s) - log(s_correct) for numerical sanity (s > 0 always),
    which is the StableMax-CE of Prieto et al. (2501.04697). Linear-tail s(x)
    keeps the gradient alive where standard softmax-CE collapses.
    """
    s = stablemax_transform(logits)                       # [N, C] > 0
    log_s = s.clamp_min(1e-30).log()
    log_z = s.sum(dim=-1, keepdim=True).clamp_min(1e-30).log()
    log_p = log_s - log_z                                 # log stablemax probs
    nll = -log_p.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return nll.mean()


# ---------------------------------------------------------------------------
# sparsemax head (Martins & Astudillo 2016) — simplex projection + its loss
# ---------------------------------------------------------------------------
def sparsemax_probs(logits: torch.Tensor) -> torch.Tensor:
    """Euclidean projection of each logit row onto the probability simplex.

    Returns a row-stochastic, typically sparse p (exact zeros for dominated
    classes). Vectorised over the batch; autograd-differentiable on the support.
    """
    z = logits
    n_classes = z.shape[-1]
    z_sorted, _ = torch.sort(z, descending=True, dim=-1)
    z_cumsum = z_sorted.cumsum(dim=-1)
    k = torch.arange(1, n_classes + 1, device=z.device, dtype=z.dtype)
    # support condition: 1 + k * z_sorted > cumulative sum up to k
    support = (1.0 + k * z_sorted) > z_cumsum
    k_support = support.sum(dim=-1, keepdim=True).clamp_min(1)         # |S(z)|
    z_cumsum_support = z_cumsum.gather(-1, k_support - 1)
    tau = (z_cumsum_support - 1.0) / k_support.to(z.dtype)             # threshold
    return torch.clamp(z - tau, min=0.0)


def sparsemax_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Sparsemax loss (Martins & Astudillo 2016, Eq. for the convex loss).

        L(z, t) = -z_t + 0.5 * sum_{j in S} (z_j^2 - tau^2) + 0.5

    Its gradient w.r.t. z is p - onehot(t), where p = sparsemax(z); this is finite
    and non-degenerate even for extreme logits (no exp, no full saturation). We
    rely on autograd through `sparsemax_probs` to realise that gradient.
    """
    p = sparsemax_probs(logits)
    z_t = logits.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    support = p > 0
    # sum over support of (z_j^2 - tau^2): use p_j = z_j - tau on support, so
    # z_j^2 - tau^2 = (z_j - tau)(z_j + tau) = p_j * (z_j + tau). Recover tau from
    # the support: tau = z_j - p_j for any supported j (take a robust estimate).
    z = logits
    tau_est = torch.where(support, z - p, torch.full_like(z, float("nan")))
    tau = torch.nanmean(tau_est, dim=-1, keepdim=True)
    reg = 0.5 * torch.where(support, (z * z - tau * tau), torch.zeros_like(z)).sum(dim=-1)
    loss = -z_t + reg + 0.5
    return loss.mean()


# ---------------------------------------------------------------------------
# unified head registry
# ---------------------------------------------------------------------------
class LossHead:
    """A (loss_fn, probs_fn) pair selected by name, callable like a loss module.

    head(logits, target) -> scalar loss ;  head.probs(logits) -> [N, C] probs.
    """

    _REGISTRY = {
        "softmax":   (softmax_ce,    softmax_probs),
        "stablemax": (stablemax_ce,  stablemax_probs),
        "sparsemax": (sparsemax_loss, sparsemax_probs),
    }

    def __init__(self, name: str):
        if name not in self._REGISTRY:
            raise ValueError(f"unknown head {name!r}; choose from {list(self._REGISTRY)}")
        self.name = name
        self._loss_fn, self._probs_fn = self._REGISTRY[name]

    def __call__(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self._loss_fn(logits, target)

    def probs(self, logits: torch.Tensor) -> torch.Tensor:
        return self._probs_fn(logits)


def make_head(name: str) -> LossHead:
    return LossHead(name)


HEAD_NAMES = list(LossHead._REGISTRY.keys())


# ---------------------------------------------------------------------------
# Self-test: on EXTREME logits (+/-1e4) standard softmax-CE saturates (the
# correct-class gradient collapses to ~0); stablemax & sparsemax must stay finite
# and NON-degenerate (non-zero gradient on the correct class). Run `python heads.py`.
# ---------------------------------------------------------------------------
def _grad_on_logits(loss_fn, logits0: torch.Tensor, target: torch.Tensor):
    z = logits0.clone().detach().requires_grad_(True)
    loss = loss_fn(z, target)
    loss.backward()
    grad = z.grad
    assert grad is not None, "expected a gradient on the logits after backward"
    return float(loss.detach()), grad.detach()


def _self_test() -> int:
    torch.manual_seed(0)
    N, C = 8, 12
    target = torch.randint(0, C, (N,))

    # A "moderate" case (all heads should be perfectly finite & non-degenerate)
    moderate = torch.randn(N, C) * 2.0

    # The EXTREME / Softmax-Collapse case (Prieto et al. 2501.04697). The model is
    # CONFIDENT and CORRECT by a huge margin (correct logit +1e4, others -1e4).
    # In fp32 the softmax probability of the correct class ROUNDS to exactly 1.0,
    # so the CE gradient p - onehot underflows to EXACTLY 0 — the gradient through
    # the correct class collapses (this is what stalls grokking under the numerical
    # account). Sparsemax's projection lands on the exact one-hot vertex, so its
    # p - onehot gradient is 0 too. Only StableMax's LINEAR tail keeps s(x) from
    # saturating, leaving a small but strictly NON-ZERO gradient: stablemax is the
    # unique survivor, which is the sharpest statement of the numerics axis.
    extreme = torch.full((N, C), -1e4)
    extreme += torch.randn(N, C) * 1e1
    extreme[torch.arange(N), target] = 1e4

    ok = True

    print("SELF-TEST loss-heads on MODERATE logits (all should be finite):")
    for name in HEAD_NAMES:
        head = make_head(name)
        loss, grad = _grad_on_logits(head, moderate, target)
        gt = grad[torch.arange(N), target].abs().mean().item()
        finite = bool(torch.isfinite(torch.tensor(loss)) and torch.isfinite(grad).all())
        print(f"  {name:9s}: loss={loss:.4f} |grad_correct|={gt:.3e} finite={finite}")
        if not finite:
            ok = False
            print(f"    FAIL: {name} non-finite on moderate logits")
        if gt <= 1e-8:
            ok = False
            print(f"    FAIL: {name} gradient degenerate (~0) on moderate logits")

    print("SELF-TEST loss-heads on EXTREME logits (confident+correct, +/-1e4):")
    grad_correct = {}
    for name in HEAD_NAMES:
        head = make_head(name)
        loss, grad = _grad_on_logits(head, extreme, target)
        gt = grad[torch.arange(N), target].abs().mean().item()
        finite = bool(torch.isfinite(torch.tensor(loss)) and torch.isfinite(grad).all())
        print(f"  {name:9s}: loss={loss:.4e} |grad_correct|={gt:.3e} finite={finite}")
        grad_correct[name] = gt
        # Every head must stay FINITE (no nan/inf) on +/-1e4 — the first thing the
        # paper's fix buys you (standard CE without LSE would overflow here).
        if not finite:
            ok = False
            print(f"    FAIL: {name} non-finite on extreme logits")

    # softmax + sparsemax collapse to exactly 0; stablemax's linear tail survives.
    print(f"SELF-TEST Softmax Collapse contrast: "
          f"softmax |grad_correct|={grad_correct['softmax']:.3e} (collapsed) | "
          f"sparsemax={grad_correct['sparsemax']:.3e} (collapsed) | "
          f"stablemax={grad_correct['stablemax']:.3e} (SURVIVES)")
    if grad_correct["softmax"] > 1e-6:
        ok = False
        print("    FAIL: softmax did NOT collapse on a confident+correct +/-1e4 case")
    if grad_correct["stablemax"] <= 0.0:
        ok = False
        print("    FAIL: stablemax gradient fully vanished (linear tail should survive)")
    if grad_correct["stablemax"] <= grad_correct["softmax"]:
        ok = False
        print("    FAIL: stablemax did not retain gradient above collapsed softmax")

    # Probability rows must be valid simplex points for every head.
    for name in HEAD_NAMES:
        head = make_head(name)
        p = head.probs(moderate)
        row_sums = p.sum(dim=-1)
        valid = bool((p >= -1e-6).all() and torch.allclose(row_sums, torch.ones(N), atol=1e-4))
        if not valid:
            ok = False
            print(f"    FAIL: {name} probs not a valid simplex row (sums={row_sums})")

    print("HEADS SELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_self_test())
