# Direction 009 — numerics vs geometry: Softmax Collapse × norm-clock adjudication

Does the grokking **delay** have a **numerical** cause (Softmax Collapse, Prieto
et al. 2501.04697 — the softmax gradient underflows once logits grow large, so
"naive loss minimization" just inflates logit magnitude instead of learning the
circuit) or a **geometric** cause (the norm-separation delay law, 2603.13331 —
grokking is clocked by the weight-norm trajectory regardless of the loss head)?

On the 001 grokking testbed (mod-add p=97, the same tiny ~420k-param
`GrokTransformer`, **full-batch**) this experiment **factorially manipulates the
NUMERICS axis** and watches whether the delay moves:

- **dtype** ∈ {fp32, fp64, bf16} — if delay is numerical, higher precision (fp64)
  should shorten it and low precision (bf16) lengthen it; the norm-clock account
  predicts dtype is roughly inert.
- **loss-head** ∈ {softmax, stablemax, sparsemax} — StableMax (2501.04697's fix)
  and sparsemax remove the softmax saturation that drives the collapse; the
  numerical account predicts they shorten/erase the delay, the geometric account
  predicts the norm clock still governs.

crossed with **λ (weight decay)** ∈ {0, 0.01, 0.1, 1.0} (the norm-clock driver)
and **optimizer** ∈ {adamw, muon} (Muon's orthogonalized step is the geometric
control). Five eval-time probes read both clocks at once — see below.

Reuses the grokking infra by import (the grokking files are **NOT** modified),
following the local-data-shadowing discipline
(`degree_staircase/train_staircase.py:29-39`): the **local dir is at the FRONT**
of `sys.path` (local `data.py`/`heads.py`/`probes.py` win) and the **grokking dir
is APPENDED to the back** (we pull only `model.GrokTransformer`,
`data.make_modular_dataset`/`train_test_split`, `muon.Muon`/`split_params_for_muon`).

## Files
- `heads.py` — the three loss heads (softmax CE, StableMax-CE per 2501.04697,
  sparsemax projection + loss). Self-test: all three are finite on extreme logits
  (±1e4) where standard softmax saturates; under a confident+correct margin
  softmax and sparsemax gradients collapse to exactly 0 while StableMax's linear
  tail survives (the Softmax-Collapse signature).
- `probes.py` — the five eval-time probes (`grad_nlm_cosine`, `logit_norm`,
  `softmax_saturation_rate`, `gradient_collapse_events`, `spectral_entropy`).
  Self-test on planted cases with known answers (+ grad-restoration check).
- `train_numerics.py` — full-batch trainer; `Config` dataclass + dynamic argparse;
  the `--dtype` / `--head` numerics switch; per-eval jsonl with acc/loss,
  memorize/grok steps, the norm-clock weight norms, and all 5 probes. `--smoke`.
- `run_numerics.py` — STAGED grid runner (NOT executed). STAGE 1 core
  adjudication (default), STAGE 2 full factorial behind `--full`. Resume-aware.

## dtype scope (documented choice): FULL-MODEL
`--dtype` casts the **whole model AND the loss computation** to the chosen dtype
(`model.to(dtype)`; token ids stay `long` for the embedding lookup). This is the
clean choice — "numerical precision" becomes a single global knob rather than a
loss-path-only patch — at the cost of a **~2–4× slowdown for fp64** (no tensor
cores). bf16 keeps the model in bf16 throughout, so both the forward and the
backward feel the low-precision rounding the Softmax-Collapse account predicts
should *worsen* the delay.

## The five probes (numerics clock vs geometry clock)
| probe | reads | account |
|---|---|---|
| `grad_nlm_cosine` | cosine of the task gradient with the **Naive Loss Minimization** direction (gradient of pure logit-scaling) | numerical: high ⇒ optimizer just inflating logits (one extra backward, eval-only) |
| `logit_norm` | mean L2 norm of logit rows | numerical: the scalar NLM inflates |
| `softmax_saturation_rate` | fraction of rows with max softmax prob > 1−1e-7 (computed in fp32) | numerical: rows past the collapse threshold |
| `gradient_collapse_events` | # params with grad L2 below a 1e-12 floor | numerical: explicit gradient-collapse tally |
| `spectral_entropy` | entropy of normalized singular values of hidden matrices (2604.13123's 3rd signature) | geometric: spectrum concentration |

## Smoke check (no files written, <60 s)
```
python heads.py                       # loss-head self-test (PASS)
python probes.py                      # probe self-test (PASS on planted cases)
python train_numerics.py --smoke      # labeled smoke lines (incl. numerics probe)
python run_numerics.py --smoke        # delegates to the trainer smoke
```
The `--smoke` contract prints exactly (≤1 step, no jsonl, exit 0):
```
SMOKE DATASET SHAPE: ...               (mod-add p=97)
SMOKE PARAM COUNT: 419968
SMOKE FORWARD LOSS: <float>            (standard softmax head)
SMOKE OPTIMIZER STEP: OK
SMOKE NUMERICS PROBE: stablemax_loss=<f> grad_nlm_cos=<f> sat_rate=<f> spec_entropy=<f>
```

## Dry run (prints BOTH stages, launches nothing)
```
python run_numerics.py --dry-run            # STAGE 1 = 48 cells, STAGE 2 = 216 cells
```

## Staged grid (run when ready — do NOT launch yet; GPU busy with 004)
```
python run_numerics.py            # STAGE 1 core adjudication: 48 cells
                                  #   {fp32,fp64} × {softmax,stablemax}
                                  #   × {adamw,muon} × λ{0,1.0} × seeds{0,1,2}
python run_numerics.py --full     # STAGE 2 full factorial: 216 cells
                                  #   {fp32,fp64,bf16} × {softmax,stablemax,sparsemax}
                                  #   × {adamw,muon} × λ{0,0.01,0.1,1.0} × seeds{0,1,2}
python run_numerics.py --seeds 2  # drop to 32 cells if GPU time is tight
```
**Cell-count note.** The direction spec estimated STAGE 1 at "~36 cells (… × 2–3
seeds)". We use **3 seeds** (the root-`README.md` ≥3-seed rule wins over the
estimate) → **48 cells**. STAGE 1 is a strict resumed subset of STAGE 2 (same
cell names), so `--full` re-uses any STAGE-1 jsonl already on disk.

Results land in `experiments/results/grok_numerics/` (this runner writes ONLY its
own namespace; smoke writes nothing). Resume-aware: a cell whose `.jsonl` already
ends with a `_summary` line is skipped.

## Reference
See `directions/009-grokking-numerics-vs-norm.md` for the full research write-up.
