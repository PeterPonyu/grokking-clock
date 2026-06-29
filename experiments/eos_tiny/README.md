# eos_tiny — Edge-of-Stability on tiny softmax transformers (003-K2)

**Purpose.** Test whether tiny *softmax* transformers obey the Edge-of-Stability /
progressive-sharpening law that minimalist theory proves for linear nets: under
full-batch GD the loss-Hessian top eigenvalue lambda_max rises to ~2/eta and then
hovers (ratio = lambda_max * eta / 2 ~ 1). The central instrument is lambda_max via
Hessian-vector-product power iteration (`hessian.py`). The softmax / quadratic QK
interaction is the point — it is the factor the minimalist proofs do not cover.

**Files.** `data.py` (synthetic sparse-parity sequence classification, in-memory,
deterministic), `model.py` (tiny softmax-attention transformer, d_model=128, 1-2
layers, explicit hand-written softmax + temperature knob), `hessian.py`
(`top_eigenvalue` via HVP power iteration; run `python hessian.py` for a quadratic
self-test), `train.py` (full-batch SGD loop logging sharpness/threshold/ratio),
`run_eos.py` (eta-sweep grid, >=3 seeds; `--dry-run` to preview cells).

**Smoke (writes no files, <60s):**
```
python train.py --smoke
```

**Plan / design pointer:** `directions/003-edge-of-stability-tiny-transformers.md`
(full design in `.omc/research/novelty-003.md`, section "## K2").
