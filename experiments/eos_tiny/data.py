"""Synthetic sequence-classification dataset for the Edge-of-Stability study (003-K2).

We want a *small, fixed* dataset suitable for full-batch gradient descent on a
tiny softmax transformer, so that the loss Hessian top-eigenvalue (sharpness)
can be tracked exactly as theory prescribes (full-batch GD, no SGD noise).

Design (kept deliberately simple per K2):
  - A length-T token sequence is drawn from a small vocabulary.
  - The binary label is a *parity over a fixed sparse subset of positions*
    (sparse-parity): y = XOR of the parities of k chosen token values.
    Sparse parity is a clean, fully controllable nonlinear task with no closed
    Fourier solution baked into the architecture; it forces the model to learn a
    genuine multi-position interaction, which is what makes the sharpness
    trajectory interesting.
  - Everything is generated in-memory, deterministic given seed, well under 10MB.

The task is multi-class-capable but defaults to binary (n_classes=2) so the
study can run plain full-batch GD with a clean cross-entropy landscape.
"""
from __future__ import annotations

import torch


def make_sparse_parity_dataset(
    n_samples: int = 512,
    seq_len: int = 16,
    vocab_size: int = 8,
    k: int = 3,
    seed: int = 0,
    device: str = "cpu",
):
    """Synthetic sparse-parity sequence-classification task.

    Each example is a length-`seq_len` sequence of tokens in [0, vocab_size).
    The label is the parity (XOR) of the *low bit* of the tokens sitting at a
    fixed random subset of `k` positions:

        y = (sum_{i in S} (x_i mod 2)) mod 2

    `S` is a fixed seeded subset of positions, shared across all samples, so the
    rule is a genuine k-way interaction over positions. Deterministic given seed.

    Returns:
        X: LongTensor [n_samples, seq_len] tokens in [0, vocab_size)
        Y: LongTensor [n_samples]          labels in {0, 1}
        meta: dict with vocab_size, seq_len, n_classes, parity_positions
    """
    if k > seq_len:
        raise ValueError(f"k={k} cannot exceed seq_len={seq_len}")
    g = torch.Generator().manual_seed(seed)
    X = torch.randint(0, vocab_size, (n_samples, seq_len), generator=g)
    # Fixed subset of positions defining the parity (seeded -> deterministic).
    parity_positions = torch.randperm(seq_len, generator=g)[:k].sort().values
    bits = (X[:, parity_positions] % 2)          # [n_samples, k]
    Y = bits.sum(dim=1) % 2                       # [n_samples] in {0,1}
    meta = {
        "vocab_size": vocab_size,
        "seq_len": seq_len,
        "n_classes": 2,
        "k": k,
        "parity_positions": parity_positions.tolist(),
    }
    X = X.to(device)
    Y = Y.to(device)
    return X, Y, meta


def train_test_split(X, Y, train_frac: float, seed: int):
    """Deterministic split via a seeded permutation (mirrors grokking pattern)."""
    g = torch.Generator().manual_seed(seed)
    n = X.shape[0]
    perm = torch.randperm(n, generator=g)
    n_train = int(round(train_frac * n))
    tr, te = perm[:n_train], perm[n_train:]
    return (X[tr], Y[tr]), (X[te], Y[te])


if __name__ == "__main__":
    X, Y, meta = make_sparse_parity_dataset(seed=0)
    print("X", tuple(X.shape), "Y", tuple(Y.shape), "meta", meta)
    # Determinism check.
    X2, Y2, _ = make_sparse_parity_dataset(seed=0)
    assert torch.equal(X, X2) and torch.equal(Y, Y2), "non-deterministic!"
    print("determinism OK; class balance:", Y.float().mean().item())
