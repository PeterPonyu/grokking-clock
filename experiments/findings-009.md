# Findings 009 — Numerics and geometry own different regimes of the grokking delay; no numerics repair reproduces Muon

**Direction:** `directions/009-grokking-numerics-vs-norm.md` (bank MI3 8.2; single-axis
overlap waiver with 001/002 — see direction doc; method axis entirely new).
**Adjudicates:** 2501.04697 (Softmax Collapse, numerical account) vs 2603.13331
(norm-separation delay law, geometric account) vs 2604.13123 (spectral-entropy
third account) on the 001 mod-add testbed (p=97, GrokTransformer 419,968 params,
full-batch, 30k steps).
**Data:** `results/grok_numerics/` — 216 runs: {fp32, fp64, bf16 **full-model** cast}
× {softmax, stablemax, sparsemax} × {adamw, muon} × λ∈{0, 0.01, 0.1, 1.0} × 3 seeds
(STAGE 1 core 48 ⊂ STAGE 2 full factorial). Plus `results/grok_numerics_fine/` —
36 runs, eval_every=5, **probe-free**, rescuing every floor-censored cell
(001 Result 7 protocol). Probes (grid only): grad–NLM cosine, logit norm,
saturation rate, gradient-collapse events, fp64 spectral entropy.

## Headline

**The two published causal accounts partition the (precision, λ) plane instead of
competing on one mechanism.** The geometric λ-law's signature steepens with usable
numerical precision (delay–λ log-log slope at fp32 −0.50; the fp64 endpoint is a
low-λ grokking *trap*, not a comparable slope), while the bf16 slope 0.00 is **not
a clock effect but bf16 weight-decay underflow** (ηλw rounds away; final ‖w‖
λ-invariant — see P1). At λ=0 the numerical account's own repairs fail to
reproduce — and one of them *worsens* — the delay that Muon's update geometry
removes outright. No account survives as the single owner of the delay.

## P1 — Precision invariance of the delay–λ law: **REFUTED — precision-dependent; fp32 slope only (bf16 = decay-underflow artifact, fp64 = trap)**

Delay–λ log-log slope (adamw × softmax, λ∈{0.01, 0.1, 1.0}; floor-excluded;
"de-floored" = λ=1 endpoint replaced by fine-arm eval=5 measurements):

| precision | grid-only slope | de-floored slope |
|---|---|---|
| fp64 | −0.812 ± 0.140 | **−0.871 ± 0.112** |
| fp32 | −0.385 ± 0.127 | **−0.496 ± 0.094** |
| bf16 | −0.000 ± 0.120 | **−0.000 ± 0.120** |

**RED-TEAM CORRECTION (2026-06-14) — the 3-point monotone-slope framing OVERCLAIMS;
the fp64 endpoint is not a comparable slope.** Grok-support by λ differs across
precision: **fp32 groks 3/3 at every λ** (slope −0.50 fit on a full λ-range, clean)
and **bf16 groks 3/3 at every λ** with λ-independent delays — **but the slope 0.00
is bf16 weight-decay underflow, not a physical flat clock** (mechanism + verified
‖w‖ table below): not censoring, but an instrument artifact all the same. **And
fp64 fails to grok at low λ entirely**
(λ=0: 0/3, λ=0.01: 1/3, λ≥0.1: 3/3), so the fp64 "−0.87" is fit on essentially the
two high-λ points that survived — it is a **censored fit, not a slope comparable
to fp32/bf16**. The defensible claim is therefore two-part, not a clean monotone
trend: (i) **fp32→bf16 the delay–λ slope flattens (−0.50 → 0.00)** — both grok at
all λ, so this contrast is apples-to-apples and survives; (ii) **fp64 is a
SEPARATE regime where grokking fails at low λ outright** (the fp64-trap, = P2b),
not a steeper-but-comparable slope. This still supports the regime-partition
headline (each precision is a distinct regime) and still bounds both published
accounts, but the "monotone −0.87→−0.50→0.00 slope law" is downgraded: **fp32 is
the only like-for-like delay–λ slope** (bf16 flatness is an arithmetic artifact,
see mechanism below; fp64 is a trap). Caveat stands: 3 λ values; ordering-grade
not parameter-grade; fp64 endpoint = trap not slope.

**P1 MECHANISM (2026-06-14, independently re-verified) — the bf16 flat slope is
weight-decay underflow, not λ-independence of the clock.** In bf16 the final total
weight norm is λ-invariant: for softmax×AdamW the final ‖w‖ is bit-identical across
λ∈{0, 0.01, 0.1, 1.0}, whereas fp32 contracts strongly with λ —

| λ | bf16 final ‖w‖ (s0,s1,s2) | fp32 final ‖w‖ (s0,s1,s2) |
|---|---|---|
| 0.0  | 36.76, 37.03, 39.75 | 40.48, 42.60, 727.38 |
| 0.01 | 36.76, 37.08, 39.57 | 39.19, 40.05, 162.25 |
| 0.1  | 36.86, 37.03, 39.75 | 32.41, 32.40, 32.32 |
| 1.0  | 36.76, 37.08, 39.57 | 23.71, 22.13, 22.87 |

The decoupled decay update ηλw is below bf16's relative rounding threshold against
the gradient term, so weight decay is silently discarded — λ=1.0 leaves ‖w‖
unchanged from λ=0. The bf16 "delay–λ slope 0.00 / λ-independence" therefore
reflects **the weight-decay term never reaching the weights**, not a precision
regime of the grokking clock. Consequence for any downstream claim: the only
like-for-like delay–λ slope is fp32 (−0.50); a true bf16 clock would require fp32
master weights (mixed precision). This sharpens — does not overturn — the
regime-partition headline: bf16 is a distinct regime because its arithmetic
disables decay, fp64 because it traps low-λ runs.

## P2 — Does the SC signature track the delay? **Both falsifiers hit**

- **(a) NLM alignment is not sufficient to stall.** Muon shows the *highest*
  grad–NLM cosine in the grid (0.975–0.989 — near-perfect alignment with the
  logit-scaling direction that SC names as the stall mechanism) yet groks at
  delay ratio 1.1–1.75 (fine arm, all conditions). AdamW peaks lower
  (0.60–0.75) and stalls longer.
- **(b) The fp64 repair anti-correlates with the delay at λ=0.** fp64 softmax
  AdamW wd0: saturation rate → **1.00** and **0/3 grok within 30k steps**;
  fp32 same cell: saturation 0.69 and groks (delay ≈ 4933 ± seeds). Higher
  loss-precision merely postpones absorption until the logit gap exceeds
  fp64's wider mantissa, after which gradients null *completely and cleanly* —
  the run is trapped, not repaired. (Consistent with 2605.06152's spike-escape
  reading: fp32's absorption noise may be the escape mechanism, speculative.)

## P3 — Does numerics repair reproduce Muon's λ=0 acceleration? **NO — clean negative, with a reversal**

λ=0, fp32 (delay ratio T_grok/T_mem):

| arm | delay ratio |
|---|---|
| AdamW softmax (bare) | 50.3 ± 30.6 (✓ reconciles 001 R1: 41.8 ± 26) |
| AdamW + StableMax | 9.0 (n=1 — **2/3 seeds NaN train-fail**) |
| AdamW + fp64 loss | **worse: 0/3 grok in 30k** (see P2b) |
| Muon (any head, any precision; fine arm) | **1.50–1.75** |

StableMax repair buys ~5.6× of the ~50× gap and the surviving margin to Muon is
another ~6×; the fp64 repair moves the wrong direction. **Orthogonalization
acceleration and numerics repair are different mechanisms** — 2501.04697's
repair family does not contain 001's route-2 effect. Muon's delay flatness
(001 R5) extends across precision *and* head: ratio 1.1–1.75 in every fine-arm
condition.

## P4 — The entropy clock (2604.13123): **signature head-gated and delay-dissociated**

- At the third account's own operating point (softmax, AdamW, λ=1.0) and in
  every softmax/stablemax condition: representation spectral entropy moves
  ≤ ~0.16 nats from its init (4.769, ceiling log 128 ≈ 4.85) — **no collapse**,
  including over full 30k-step censored runs (drop ≤ 0.044 nats at saturation 1.0).
- All 15/216 threshold-crossing runs (drop 0.32–0.52 nats) are **sparsemax-head**
  (fp32+fp64, both optimizers) — the head whose output is *constructionally*
  sparse — and all of them grok **fast** (grok step 300–2000). Entropy collapse
  appears where delays are short and is absent where delays are long:
  **dissociated from the delay**, and plausibly an artifact of sparse output
  geometry rather than a delay mechanism. Numerics repair does not shift it
  (fp32 vs fp64 sparsemax drops overlap).

## Boundary discoveries (unplanned, findings-grade)

1. **StableMax fragility is precision-monotone.** fp64: 0 failures. fp32: λ=0
   only — AdamW 2/3, Muon 1/3 NaN train-fail (logit norm → NaN). **bf16:
   24/24 total failure** — both optimizers, all four λ, all seeds; none even
   memorize. The published repair is numerically catastrophic in the precision
   regime where repairs matter most.
2. **fp32 StableMax×Muon is run-to-run bistable, not merely seed-bistable.**
   Three documented divergence events between byte-identical configs across
   runs (grid vs fine instances; e.g. stablemax_muon_wd1_s1 groks at eval=100,
   diverges at eval=5; stablemax_adamw_wd1_s0 the converse). GPU
   nondeterminism suffices to flip the outcome ⇒ stablemax cells carry
   existence claims only, never rates.
3. **Sparsemax exposes an optimizer dissociation at the λ→0 edge:** fp64
   sparsemax wd0 — AdamW 0/3 grok in 30k vs Muon grok at 400–500. The
   2504.16041-parity side-arm thus reproduces the P3 gap on a head that paper
   also used.

## Instrument & discipline notes

- Floor discipline: every grid cell with delay ≤ 400 at eval_every=100 was
  re-measured in the fine arm (eval=5). Quantitative Muon/AdamW-wd1 numbers
  quoted from fine only.
- The fine arm is probe-free: probes run at eval cadence (one extra backward
  for the NLM cosine), and on knife-edge stablemax cells eval-cadence changes
  the trajectory (discovery 2). Grid comparisons share eval_every=100
  throughout, so cross-arm grid contrasts are internally consistent. Probed
  fine-v1 files quarantined at `grok_numerics_fine/_probed_v1_quarantine/`.
- Two grid files carried one torn jsonl line each (rsync-while-writing race in
  the dual-GPU run); repaired losslessly (full record embedded after the torn
  prefix; `.torn.bak` retained; steps verified monotonic).
- Cross-machine execution: 5090 + 4080 disjoint shard partitions; remote smoke
  verified bit-identical forward loss (4.612077) on torch 2.4.1 vs 2.12.

## Limitations

- One testbed (mod-add p=97, d=128/2L, full-batch), one lr per optimizer
  (hybrid 001 protocol); λ grid has 3 nonzero points — slopes are ordering
  evidence, not law fits.
- `dtype` is a full-model cast, stronger than 2501.04697's logit-segment-only
  intervention (their λ=0 fp64-softmax main effect is published; P1 claims only
  the interaction, P2b only the trap phenomenon).
- Entropy probe always fp64 on the eval batch; early stop bounds the
  post-grok horizon to ~500 steps except in censored cells (30k, entropy still
  flat) — a much-later collapse past early stop is unconstrained for grokked runs.
- StableMax claims are existence-grade per discovery 2.

## Figures

`results/figures-009/`: `fig_numerics.png` (P1 delay–λ per precision | P3 λ=0
bars | P2 cos-vs-delay | P4 onsets), `numerics_verdicts.json` (incl.
`p1_slope_defloored`, `p3_fine_arm`, `p4_entropy_absence`, `failure_census`).
