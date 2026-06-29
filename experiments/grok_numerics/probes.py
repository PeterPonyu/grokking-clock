"""Direction 009 — eval-time probes adjudicating numerics vs geometry.

Five probes read at eval time, designed to separate the Softmax-Collapse
(numerical) account of grokking delay from the norm-clock (geometric) account:

  grad_nlm_cosine     : cosine between the CURRENT task gradient and the Naive
                        Loss Minimization (NLM) direction of Prieto et al.
                        (2501.04697). NLM = "just scale the logits up" — the
                        gradient of the pure logit-scaling surrogate
                        L_nlm = -mean(logit_correct). A high cosine means the
                        optimizer is mostly inflating logit magnitude (the
                        numerical-collapse pathway) rather than rotating features.
                        Needs ONE extra backward (documented; eval-only).
  logit_norm          : mean L2 norm of the logit rows. The scalar the NLM
                        direction inflates; the "numerical clock" reading.
  softmax_saturation_rate : fraction of rows whose max softmax prob (computed in
                        fp32) exceeds 1 - 1e-7 — i.e. rows already at the collapse
                        threshold where the CE gradient underflows.
  gradient_collapse_events : count of parameters whose grad L2 norm sits below a
                        numerical floor (1e-12) — explicit gradient-collapse tally.
  spectral_entropy    : Shannon entropy of the normalized singular-value spectrum
                        of the hidden (Muon-governed) matrices, averaged over them
                        (2604.13123's third signature). Reuses the SVD pattern from
                        grokking's MechProbe. High entropy = spread spectrum;
                        collapsing entropy = spectrum concentrating (the geometric
                        signature that competes with the numerical one).

All probes are @torch.no_grad() EXCEPT grad_nlm_cosine, which needs its own
backward to read the live gradient (it saves/restores existing .grad so it does
not disturb the training loop). Run `python probes.py` for the self-test on
planted cases with known answers.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# grad_nlm_cosine — the ONE probe that runs its own backward (eval-only)
# ---------------------------------------------------------------------------
def nlm_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Naive Loss Minimization surrogate: pure logit-scaling objective.

    L_nlm = -mean(logit at the correct class). Its gradient points in the
    direction that simply INFLATES the correct-class logit (and hence the logit
    norm) without changing the decision boundary — the numerical pathway that
    StableMax is designed to defeat. Used only to define the NLM DIRECTION; we
    never optimise it.
    """
    return -logits.gather(-1, target.unsqueeze(-1)).squeeze(-1).mean()


def _flat_param_grad(params) -> torch.Tensor:
    return torch.cat([
        (p.grad.detach().reshape(-1) if p.grad is not None
         else torch.zeros(p.numel(), device=p.device))
        for p in params
    ]).float()


def grad_nlm_cosine(model, X, Y, loss_head, params=None) -> float:
    """Cosine(current task gradient, NLM-direction gradient) over `params`.

    Runs TWO extra backward passes (task loss + NLM surrogate) at eval time and
    saves/restores any pre-existing .grad so the training loop is undisturbed.
    `loss_head` is a callable (logits, target) -> scalar (e.g. heads.make_head).
    `params` defaults to all params with grad; pass a subset (e.g. the Muon 2-D
    matrices) to read the geometry of the hidden subspace specifically.
    """
    if params is None:
        params = [p for p in model.parameters() if p.requires_grad]

    # We call model.zero_grad() model-wide below, so save/restore EVERY param's
    # grad (not just the cosine subset) to leave the training loop undisturbed.
    all_params = list(model.parameters())
    saved = [p.grad for p in all_params]
    try:
        # task gradient
        model.zero_grad(set_to_none=True)
        logits = model(X)
        loss = loss_head(logits, Y)
        loss.backward()
        g_task = _flat_param_grad(params)

        # NLM-direction gradient
        model.zero_grad(set_to_none=True)
        logits = model(X)
        loss_nlm = nlm_loss(logits, Y)
        loss_nlm.backward()
        g_nlm = _flat_param_grad(params)
    finally:
        # restore exactly what the training loop had
        for p, g in zip(all_params, saved):
            p.grad = g

    denom = g_task.norm() * g_nlm.norm()
    if denom < 1e-20:
        return 0.0
    return float(torch.dot(g_task, g_nlm) / denom)


# ---------------------------------------------------------------------------
# logit_norm
# ---------------------------------------------------------------------------
@torch.no_grad()
def logit_norm(logits: torch.Tensor) -> float:
    """Mean L2 norm of the logit rows (the scalar NLM inflates)."""
    return float(logits.float().norm(dim=-1).mean())


# ---------------------------------------------------------------------------
# softmax_saturation_rate
# ---------------------------------------------------------------------------
@torch.no_grad()
def softmax_saturation_rate(logits: torch.Tensor, thresh: float = 1.0 - 1e-7) -> float:
    """Fraction of rows whose MAX softmax prob (in fp32) exceeds `thresh`.

    Computed explicitly in fp32 (per the spec) so the reading is independent of
    the run's working dtype: these are the rows where the CE gradient is at /
    past the collapse threshold.
    """
    p = torch.softmax(logits.float(), dim=-1)
    pmax = p.max(dim=-1).values
    return float((pmax > thresh).float().mean())


# ---------------------------------------------------------------------------
# gradient_collapse_events
# ---------------------------------------------------------------------------
@torch.no_grad()
def gradient_collapse_events(params, floor: float = 1e-12) -> int:
    """Count parameters whose gradient L2 norm is below the numerical floor.

    Reads existing .grad (call right after loss.backward()). A parameter with a
    sub-floor grad norm is effectively receiving no learning signal — an explicit
    gradient-collapse event under the numerical account.
    """
    n = 0
    for p in params:
        if p.grad is None:
            n += 1
            continue
        if float(p.grad.detach().float().norm()) < floor:
            n += 1
    return n


# ---------------------------------------------------------------------------
# spectral_entropy — reuses grokking MechProbe's SVD pattern
# ---------------------------------------------------------------------------
@torch.no_grad()
def spectral_entropy(matrices) -> float:
    """Mean Shannon entropy (nats) of the normalized singular-value spectra.

    For each 2-D matrix: p_i = sigma_i / sum(sigma); H = -sum p_i log p_i.
    Averaged over the supplied matrices. Reuses the SVD pattern from grokking's
    MechProbe (`torch.linalg.svdvals`). A flat spectrum -> high entropy (toward
    log(min(m,n))); a spectrum concentrating on a few directions -> low entropy
    (2604.13123's third signature).
    """
    ents = []
    for W in matrices:
        Wf = W.detach().float()
        if not torch.isfinite(Wf).all():
            # entropy of a non-finite spectrum is meaningless; returning nan
            # also avoids cusolver's very slow non-convergence fallback path
            ents.append(float("nan"))
            continue
        s = torch.linalg.svdvals(Wf)
        ps = s / (s.sum() + 1e-12)
        ent = float(-(ps * (ps + 1e-12).log()).sum())
        ents.append(ent)
    return sum(ents) / len(ents) if ents else 0.0


# ---------------------------------------------------------------------------
# Self-test on PLANTED cases with known answers. Run `python probes.py`.
# ---------------------------------------------------------------------------
def _self_test() -> int:
    torch.manual_seed(0)
    ok = True

    # --- softmax_saturation_rate: planted saturated vs non-saturated rows ---
    N, C = 10, 8
    logits = torch.randn(N, C) * 0.5            # mild -> not saturated
    # plant the first 3 rows as saturated (one class at +50 -> prob ~1)
    logits[:3] = -50.0
    logits[:3, 0] = 50.0
    sat = softmax_saturation_rate(logits)
    print(f"SELF-TEST saturation_rate: {sat:.3f} (expect ~0.300, 3/10 planted)")
    if abs(sat - 0.3) > 1e-6:
        ok = False
        print("    FAIL: saturation rate != 3/10")

    # --- logit_norm: planted exact value ---
    z = torch.zeros(4, 3)
    z[:, 0] = 3.0
    z[:, 1] = 4.0                                # each row norm = 5.0
    ln = logit_norm(z)
    print(f"SELF-TEST logit_norm: {ln:.4f} (expect 5.0000)")
    if abs(ln - 5.0) > 1e-5:
        ok = False
        print("    FAIL: logit_norm != 5.0")

    # --- spectral_entropy: identity (flat spectrum) vs rank-1 (zero entropy) ---
    eye = torch.eye(6)                           # all sigma = 1 -> H = log(6)
    ent_flat = spectral_entropy([eye])
    print(f"SELF-TEST spectral_entropy flat (I_6): {ent_flat:.4f} "
          f"(expect log 6 = {math.log(6):.4f})")
    if abs(ent_flat - math.log(6)) > 1e-4:
        ok = False
        print("    FAIL: flat spectral entropy != log(6)")
    rank1 = torch.outer(torch.randn(6), torch.randn(6))   # one nonzero sigma
    ent_rank1 = spectral_entropy([rank1])
    print(f"SELF-TEST spectral_entropy rank-1: {ent_rank1:.4f} (expect ~0.0)")
    if ent_rank1 > 1e-4:
        ok = False
        print("    FAIL: rank-1 spectral entropy not ~0")

    # --- gradient_collapse_events: planted below/above floor ---
    p_alive = torch.nn.Parameter(torch.randn(5))
    p_dead = torch.nn.Parameter(torch.randn(5))
    p_none = torch.nn.Parameter(torch.randn(5))
    p_alive.grad = torch.ones(5)                 # norm ~2.24 -> alive
    p_dead.grad = torch.full((5,), 1e-15)        # norm ~2.2e-15 -> collapsed
    # p_none.grad stays None -> collapsed
    n_collapse = gradient_collapse_events([p_alive, p_dead, p_none])
    print(f"SELF-TEST gradient_collapse_events: {n_collapse} (expect 2)")
    if n_collapse != 2:
        ok = False
        print("    FAIL: collapse event count != 2")

    # --- grad_nlm_cosine: a model whose ONLY free param is an output scale must
    #     give cosine ~1 (task grad is collinear with the NLM logit-scaling dir);
    #     a generic model gives |cos| < 1. We assert both bounds and finiteness.
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from heads import make_head

    # A pure-scaling model: logits = scale * fixed_template. The task gradient and
    # the NLM gradient differ only by a positive row-dependent factor, so their
    # cosine in the single scale-parameter space is exactly +/-1.
    class ScaleModel(torch.nn.Module):
        def __init__(self, template: torch.Tensor):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.0))
            self.template: torch.Tensor = template   # fixed logit template

        def forward(self, X):
            return self.scale * self.template

    Ntoy, Ctoy = 16, 5
    template = torch.randn(Ntoy, Ctoy)
    Ytoy = template.argmax(dim=-1)               # already-correct ordering
    scale_model = ScaleModel(template)
    cos_scale = grad_nlm_cosine(scale_model, None, Ytoy, make_head("softmax"))
    print(f"SELF-TEST grad_nlm_cosine (pure-scale model): {cos_scale:+.4f} "
          f"(expect ~+1.0)")
    if abs(abs(cos_scale) - 1.0) > 1e-3:
        ok = False
        print("    FAIL: pure-scale model NLM cosine not ~+/-1")

    # A real tiny transformer: cosine must be finite and in [-1, 1], and the probe
    # must NOT clobber a pre-existing training grad.
    sys.path.append(os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "grokking")))
    from model import GrokTransformer          # noqa: E402 (grokking infra)
    from muon import split_params_for_muon     # noqa: E402 (grokking infra)

    m = GrokTransformer(vocab_size=20, seq_len=3, d_model=32, n_heads=4,
                        n_layers=2, mlp_ratio=4)
    Xtok = torch.randint(0, 20, (12, 3))
    Ytok = torch.randint(0, 20, (12,))
    # plant a sentinel training grad to confirm restoration
    logits = m(Xtok)
    F.cross_entropy(logits, Ytok).backward()
    sentinel = {id(p): (p.grad.clone() if p.grad is not None else None)
                for p in m.parameters()}
    mats, _ = split_params_for_muon(m)
    cos_real = grad_nlm_cosine(m, Xtok, Ytok, make_head("softmax"), params=mats)
    print(f"SELF-TEST grad_nlm_cosine (transformer, hidden mats): {cos_real:+.4f} "
          f"(expect finite, in [-1, 1])")
    if not (math.isfinite(cos_real) and -1.0001 <= cos_real <= 1.0001):
        ok = False
        print("    FAIL: transformer NLM cosine not finite/in-range")
    def _grad_matches(saved_g, cur_g) -> bool:
        if saved_g is None or cur_g is None:
            return saved_g is None and cur_g is None
        return bool(torch.equal(cur_g, saved_g))

    restored = all(
        _grad_matches(sentinel[id(p)], p.grad) for p in m.parameters()
    )
    if not restored:
        ok = False
        print("    FAIL: grad_nlm_cosine did not restore the training grad")
    else:
        print("SELF-TEST grad restoration: OK (training grad untouched)")

    print("PROBE SELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_self_test())
