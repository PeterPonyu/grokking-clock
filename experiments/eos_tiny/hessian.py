"""Top Hessian eigenvalue (sharpness) via Hessian-vector-product power iteration.

This is the load-bearing instrument of the Edge-of-Stability study (003-K2):
we track lambda_max(∇²L) over training and ask whether it rises to ~2/eta and
hovers there (the minimalist linear-net law), even though the model has softmax
attention.

Math
----
Let L(theta) be the (full-batch) loss, g = ∇L the gradient, and v a vector in
parameter space. The Hessian-vector product is

    H v = ∇_theta ( g · v )

computed by differentiating the *graph of g* (so the first backward uses
create_graph=True). Power iteration on H estimates its top eigenvalue:

    v <- H v ;  v <- v / ||v|| ;  lambda <- v^T H v  (Rayleigh quotient)

For a symmetric H (Hessians are symmetric), this converges to the eigenvalue of
largest magnitude. Near a minimum of a well-behaved loss H is PSD, so the
largest-magnitude eigenvalue equals lambda_max — exactly the EoS sharpness.

Determinism: given a fixed seed for the initial probe vector and a fixed model
state, the iteration is deterministic.
"""
from __future__ import annotations

import torch


def _flat_grad(loss, params, create_graph: bool):
    """∇loss wrt params, flattened to a single vector (keeps graph if asked)."""
    grads = torch.autograd.grad(loss, params, create_graph=create_graph)
    return torch.cat([g.reshape(-1) for g in grads])


def hvp(loss, params, vec, flat_grad=None):
    """Hessian-vector product H @ vec, returned flattened.

    `loss` must have been produced with a graph over `params`. If the flattened
    first-order gradient is already available (create_graph=True), pass it as
    `flat_grad` to avoid recomputing it each power-iteration step.
    """
    if flat_grad is None:
        flat_grad = _flat_grad(loss, params, create_graph=True)
    dot = torch.dot(flat_grad, vec)
    hv = torch.autograd.grad(dot, params, retain_graph=True)
    return torch.cat([h.reshape(-1) for h in hv])


@torch.enable_grad()
def top_eigenvalue(model, loss_fn, data, iters: int = 20, seed: int = 0,
                   tol: float = 1e-6):
    """Estimate lambda_max of the full-loss Hessian via HVP power iteration.

    Args:
        model:    nn.Module whose parameters define theta.
        loss_fn:  callable(model, data) -> scalar loss tensor (with grad graph).
        data:     opaque payload forwarded to loss_fn (e.g. (X, Y)).
        iters:    number of power-iteration steps.
        seed:     seed for the random initial probe vector (-> determinism).
        tol:      early-stop when the Rayleigh quotient stops changing.

    Returns:
        float lambda_max estimate.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    device = params[0].device
    dtype = params[0].dtype

    loss = loss_fn(model, data)
    flat_grad = _flat_grad(loss, params, create_graph=True)
    n = flat_grad.numel()

    g = torch.Generator(device="cpu").manual_seed(seed)
    v = torch.randn(n, generator=g).to(device=device, dtype=dtype)
    v = v / (v.norm() + 1e-12)

    eig = 0.0
    for _ in range(iters):
        hv = hvp(loss, params, v, flat_grad=flat_grad)
        new_eig = float(torch.dot(v, hv))          # Rayleigh quotient v^T H v
        nrm = hv.norm()
        if nrm < 1e-12:
            eig = new_eig
            break
        v = hv / nrm
        if abs(new_eig - eig) < tol * (abs(new_eig) + 1e-12):
            eig = new_eig
            break
        eig = new_eig
    return eig


# --------------------------------------------------------------------------- #
# Self-test: on a quadratic toy y = W x least-squares, the loss Hessian is known
# analytically, so the power-iteration estimate must match its top eigenvalue.
# --------------------------------------------------------------------------- #
def _self_test():
    import torch.nn as nn

    torch.manual_seed(0)
    d_in, d_out, n = 6, 1, 40

    # Least-squares loss  L(w) = (1/n) * ||X w - t||^2  (mean over samples).
    # Gradient  = (2/n) X^T (X w - t),  Hessian = (2/n) X^T X  (constant).
    X = torch.randn(n, d_in)
    t = torch.randn(n, d_out)
    H_analytic = (2.0 / n) * (X.t() @ X)            # [d_in, d_in], = Hessian wrt w
    lam_analytic = float(torch.linalg.eigvalsh(H_analytic).max())

    # Wrap as a 1-parameter "model": a Linear with no bias, params = w.
    lin = nn.Linear(d_in, d_out, bias=False)

    def loss_fn(model, data):
        Xd, td = data
        pred = model(Xd)
        return ((pred - td) ** 2).mean()

    lam_est = top_eigenvalue(lin, loss_fn, (X, t), iters=200, seed=1)

    rel_err = abs(lam_est - lam_analytic) / (abs(lam_analytic) + 1e-12)
    print(f"HESSIAN SELF-TEST  analytic={lam_analytic:.6f}  "
          f"power_iter={lam_est:.6f}  rel_err={rel_err:.2e}")
    ok = rel_err < 1e-3
    print("HESSIAN SELF-TEST:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _self_test() else 1)
