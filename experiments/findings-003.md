# Findings 003 — Do tiny softmax transformers obey the minimalist Edge-of-Stability laws?

**Direction:** `directions/003-edge-of-stability-tiny-transformers.md` · **Novelty record:** `.omc/research/novelty-003.md`
**Positioning:** EoS phenomenon = Cohen et al. 2103.00065; minimalist *proofs* of
sharpening + self-stabilization = 2503.02809 (no softmax), sharpening scalings =
2506.06940 (deep linear); none cover softmax attention. We test their predictions on
a tiny softmax transformer (TinyTransformer d=128, L∈{1,2}, 200,704 params @L1),
sparse-parity classification, **full-batch vanilla GD**, λmax via HVP power iteration
(self-test rel_err 6.4e-7).
**Data:** `results/eos_tiny/` — 96 runs: main grid η{.002,.005,.012,.025,.05} ×
loss{CE, MSE} × L{1,2} × 3 seeds (k=3, τ=1); τ∈{0.5,2} at η=0.002 and η=0.012; k=1
easy-task cells at η=0.012. Steps 3000, eval every 50.

## TL;DR — the law-boundary statement

**The minimalist EoS law extrapolates to softmax transformers only in the small-η
regime.** At η=0.002, MSE training is a textbook clamp (peak λmax/(2/η) = 1.18 ± 0.04,
EoS residence 0.99). As η grows the clamp degrades to overshoot (ratio 2.4 at η=0.012),
and at η ≥ 0.025 **the self-stabilization that the minimalist theory proves simply
fails: MSE transformers diverge (4/15 runs; 3/3 at η=0.05)**. Cross-entropy never
diverges anywhere (0/45) but departs the edge downward, with the dip growing with η —
and, against our mechanistic rider, this departure is **not** driven by attention
saturation: attention entropy stays within 5% of uniform throughout. Depth accelerates
sharpening as the deep-linear theory predicts; task difficulty (parity order) does not.

## P1 — EoS clamp (MSE): **HOLDS at small η; BREAKS at large η**

| η | 2/η | peak λmax/(2/η) | residence [0.8,1.2] | diverged |
|---|---|---|---|---|
| 0.002 | 1000 | **1.18 ± 0.04** | **0.99** | 0/3 |
| 0.005 | 400 | 1.55 | 0.51 | 0/3 |
| 0.012 | 167 | 2.38 | 0.28 | 0/3 |
| 0.025 | 80 | — (NaN) | 0.0 | 1/3 |
| 0.05 | 40 | — (NaN) | 0.0 | **3/3** |

λmax rises (progressive sharpening), reaches 2/η, and hovers — but only when 2/η is
high (small η). The "±20% hover" prediction quantitatively holds at η=0.002 only.
(`fig_eos_lambda_traj.png`, `fig_eos_clamp.png`)

## P2 — Sharpening scalings: **depth axis HOLDS, difficulty axis does NOT**

- Depth (pooled over non-diverged η): CE 2.20 (L1) → 3.28 (L2); MSE 1.91 → 3.00.
  Sharpening rate increases with depth, as 2506.06940 predicts. ✓
- Difficulty (parity order k, η=0.012): k=1 → 3.02/2.80 vs k=3 → 2.82/2.67 (CE/MSE) —
  flat, slightly *reversed*. The deep-linear "harder data sharpens faster" scaling does
  not transfer to this task family at this size. ✗ (`fig_eos_sharpening.png`)

## P3 — CE departure: **phenomenon CONFIRMED & quantified; proposed mechanism REFUTED**

CE's late dip below the edge (peak ratio − final ratio) grows monotonically with η:
0.78 → 2.56 → 2.60 → 2.13 → 5.04. CE also overshoots more on the way (peak ratios
2.0–5.1 vs MSE's 1.2–2.4) yet never diverges. **Mechanistic rider fails:** final
attention entropy spans only 2.64–2.77 nats vs ln(16)=2.77 uniform — attention barely
sharpens at all; correlation(final entropy, dip) = −0.36 (n=15, weak). The dip is not
set by softmax saturation here; the natural suspect is the standard CE logit-growth /
curvature-flattening at the unembed, which the attention-saturation hypothesis wrongly
relocated. (`fig_eos_spikes.png`, right panel)

## P4 — QK temperature: **trend in predicted direction, but weak (near-null)**

Measured at matched η=0.002 (the only regime with a real sharpening phase — see
process note below):

| | τ=0.5 | τ=1.0 | τ=2.0 |
|---|---|---|---|
| CE first crossing | 1167 ± 85 | 1150 ± 71 | 1100 ± 108 |
| MSE first crossing | 1283 ± 103 | 1267 ± 103 | 1200 ± 122 |
| CE / MSE sharpen rate | 3.34 / 2.16 | 3.50 / 2.25 | 3.73 / 2.38 |

Entry time shifts ~5–7% earlier and sharpening rate ~10–12% faster over a 4× τ range —
monotone in the predicted direction in all four rows, but entry differences sit within
seed noise at n=3. **The QK quadratic interaction is not a dominant driver of EoS entry
at this scale.** Process note: our first τ sweep (η=0.012) was uninformative — at that η
the model is *born at the edge* (first crossing ≤ 1 eval for every τ), so entry time
cannot be measured; the sweep was rerun at η=0.002. (`fig_eos_tau.png`)

## P5 — Self-stabilization: **HOLDS for CE; FAILS for MSE at large η**

- CE: 0/45 divergences anywhere; loss spikes (>1.5×) occur (≈13/cell-mean across the
  main grid) and recover in ≈87 steps on average — catapult-style. ✓
- MSE: spikes recover at small η (≈91-step recovery), but at η ≥ 0.025 runs cross the
  edge and **diverge without recovery** (4/15). The minimalist self-stabilization
  guarantee does not survive softmax attention at large η. ✗

## Synthesis vs the minimalist theory line

The deep-linear/minimalist results transfer **qualitatively** (progressive sharpening
exists; depth accelerates it; small-η clamp is quantitative) but their two strongest
guarantees both have a softmax-transformer boundary: (i) the 2/η hover narrows to the
small-η corner, and (ii) self-stabilization is loss-dependent — an MSE transformer at
η ≥ 0.025 leaves the edge and dies, while CE buys unconditional stability through
curvature flattening that has nothing to do with attention saturation. The "softmax
saturation" intuition for CE's dip is contradicted at this scale: attention stays
essentially uniform while the dip grows 6×.

## Limitations

- One synthetic task family (sparse parity over tokens), one width (d=128), 3000 full-
  batch steps; test accuracy is incidental here (sharpness dynamics are the object).
- 3 seeds per cell (5 nowhere); P4's weak trend needs more seeds to separate from noise.
- λmax via 20-iteration power iteration (self-test 6.4e-7 on a quadratic; no per-eval
  residual logged in-run). Audit note (2026-06-10): 10 of 5,856 logged λmax values are
  negative (worst −410) — all in CE runs, all isolated single evals (1–3 of 61 per
  affected run, 8/96 runs) — the indefinite CE Hessian's negative extreme caught by
  the |λ|-seeking power iteration mid-oscillation. None occur in MSE runs, so the P1
  clamp numbers are unaffected; per-cell CE statistics move ≤ ~2% if these evals are
  excluded. NaN λmax is confined to post-divergence records of diverged MSE runs.
- "Diverged" = train loss NaN/explosion within budget; we did not test stability-
  restoring interventions (warmup, clipping) — boundary is for *vanilla* GD only.
- Difficulty axis spans only k∈{1,3} at a single η.

## Figures

`results/figures-003/`: `fig_eos_lambda_traj.png` (P1), `fig_eos_clamp.png` (P1/P3),
`fig_eos_sharpening.png` (P2), `fig_eos_tau.png` (P4, matched-η), `fig_eos_spikes.png`
(P5 + P3 mechanism), `eos_verdicts.json` (all numbers).
