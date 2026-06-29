# Findings 018 (Stage-A) — The training objective reparameterizes grokking's weight-decay critical point λc

**Direction:** `directions/018-objective-family-boundary.md` (bank OBJ1 8.3).
**Status: CLOSED (Stage-A + Stage-B). P1 CONFIRMED + headline extension: Muon
ERASES the objective's λc shift. EoS-2/η probe (P3) BUILT 2026-06-15 = CLEAN-NEGATIVE
(Muon does NOT flatten cross-objective sharpness; recommend CUT — see EoS section
below). Masked-diffusion arm = CITE-not-run (prior art 2601.22450, out of charter).
fp64 dropped, cited to 009.**
**Data:** `results/objective_family/` Stage-A — 54 runs: {softmax-CE, StableMax-CE,
prob-MSE} × λ∈{0,0.01,0.03,0.1,0.3,1.0} × fp32 × AdamW × 3 seeds, mod-add p=97,
GrokTransformer ~420k (reuses 009's testbed; objectives.py injects MSE into 009's
head registry). Headline readout: grok-success rate and delay ratio per (objective, λ).

## Headline

Grokking's weight-decay critical point λc is **not a property of the optimizer
alone — it moves with the training objective.** Under MSE, grokking **requires
λ ≥ ~0.03** (0/3 grok at λ∈{0, 0.01}, 3/3 at λ≥0.03 — a finite positive λc),
whereas under cross-entropy and StableMax-CE the model **groks even at λ=0**
(λc ≈ 0). Same architecture, same optimizer, same precision: the loss function
reparameterizes the clock. This is the cross-objective shift OBJ1 was chartered
to find — and it lands as a clean positive.

## P0 — CE baseline (recalibrated on THIS testbed, not transferred)

Softmax-CE groks at every λ including 0 (3/3 throughout), with delay ratio
decreasing monotonically as λ rises: 35.0 (λ=0) → 33 → 29 → 18 → 9 → 6.0 (λ=1).
So **λc(CE) ≈ 0** here (grokking does not need weight decay under CE on this
420k/2L mod-add testbed) and the delay–λ law is monotone. (We do NOT transfer
2605.20441's λc=0.0158 — their λc is architecture/task-specific; this is our own
CE anchor.)

## P1 — λc shift across objectives: **CONFIRMED**

| objective | grok rate by λ {0, .01, .03, .1, .3, 1} | λc (this testbed) |
|---|---|---|
| softmax-CE | 3/3, 3/3, 3/3, 3/3, 3/3, 3/3 | **≈ 0** (groks at λ=0) |
| StableMax-CE | 2/3, 3/3, 3/3, 2/3, 2/3, 3/3 | **≈ 0** (groks at λ=0) |
| prob-MSE | **0/3, 0/3**, 3/3, 3/3, 3/3, 3/3 | **finite, ∈ (0.01, 0.03)** |

MSE exhibits a **sharp finite λc** between 0.01 and 0.03 (below it, test acc
stays at 0.49–0.60 = no generalization; at/above it, test acc 1.0). CE and
StableMax have λc ≈ 0. The objective therefore **moves λc from ≈0 (CE-family)
to a finite positive value (MSE)** — grokking under MSE genuinely requires weight
decay, while under CE it does not. (Scope discipline per the killer-sweep: the
*existence* of a CE λc is prior art — 2605.20441; 018 claims only the
cross-objective SHIFT, which no prior work mapped.)

## P2 — delay-vs-λ slope is objective-dependent

Delay ratio (T_grok/T_mem) vs λ, per objective:
- **MSE** (λ≥0.03): 38.8 → 13.5 → 5.6 → 2.2 — the steepest decay (and the
  highest delay near its λc).
- **softmax-CE**: 35 → 33 → 29 → 18 → 9 → 6 — shallow, gradual.
- **StableMax-CE**: ~15 → 7 → 8 → 11 → 8 → 5 — shallowest / nearly flat.

The delay–λ law's slope differs across objectives (MSE steep, StableMax flat),
so the "clock rate" is loss-shape-dependent, not just λ-dependent. A log-log
slope fit + CI is deferred to the Stage-B analyzer (more λ points / the
floor-rescue). StableMax's low delays (5–15 vs CE's 6–35) reproduce 009's
finding that StableMax shrinks the delay.

## Stage-B verdict — Muon ERASES the objective's λc shift (the headline extension)

Stage-B (fp32, 144 cells: + logit-MSE objective + the **Muon** arm; fp64 dropped
as inherently ~1/64-throughput and redundant with 009's precision map). The Muon
arm answers the key question — does orthogonalization move λc the way the
objective does, or orthogonally? **It erases it.** [Red-team framing note
2026-06-14: "erases" = the objective-λc-shift is PRESENT under AdamW but ABSENT
under Muon — NOT that Muon removed a shift it itself ever had (Muon groks at λ=0
for every objective, delay≈1, so within-Muon there is no objective gradient to
compare). State as the AdamW-has / Muon-lacks contrast.]

grok-success and delay ratio by optimizer × objective × λ:

| optimizer | objective | λc | delay ratio (λ=0 → λ=1) |
|---|---|---|---|
| AdamW | softmax-CE | ≈0 | 35 → 6 |
| AdamW | StableMax | ≈0 | 15 → 5 |
| AdamW | logit-MSE | ≈0 | 31 → 2.2 |
| AdamW | **prob-MSE** | **≈0.03 (finite)** | (0/3 at λ≤.01) 38.8 → 2.2 |
| Muon | softmax-CE | ≈0 | **1.0 → 1.0** |
| Muon | StableMax | ≈0 | **1.0 → 1.0** |
| Muon | **prob-MSE** | **≈0 (shift GONE)** | **1.0 → 1.0** |
| Muon | logit-MSE | ≈0 | 10 → 1 (small residual) |

**Two-part headline:**
1. **The objective reparameterizes grokking's clock ONLY under AdamW.** Under
   AdamW, prob-MSE has a finite λc≈0.03 (needs weight decay to grok) while CE/
   StableMax/logit-MSE have λc≈0 — the objective moves λc (P1, Stage-A confirmed,
   logit-MSE added: it behaves like CE, λc≈0, unlike prob-MSE).
2. **Muon makes the clock objective-invariant AND near-instant.** Under Muon,
   softmax / StableMax / **prob-MSE all grok at λ=0 with delay ratio = 1.0 at
   every λ** — the MSE λc shift is GONE and the delay is erased across the board.
   The objective-dependence of the grokking clock is an AdamW phenomenon;
   orthogonalization's growth route is objective-agnostic. (logit-MSE retains a
   small Muon delay 10→1 — the one objective whose target geometry leaves a trace.)

This unifies OBJ1 with the Muon non-contraction route (001/002): Muon doesn't
just accelerate — it **decouples grokking from both the weight-decay requirement
and the objective**, which CE/MSE-under-AdamW remain bound to. P2 (delay-slope):
AdamW slopes are objective-dependent (MSE steepest); Muon collapses them all to
the flat delay-1 floor.

## Still open
- **EoS-2/η sharpness probe (P3)** and the **masked-diffusion arm** not built (MD
  needs an input-corruption data hook — a custom loop). P3 remains the
  highest-novelty-or-intractable sub-question (no neighbor touches 2/η × objective).
- fp64 precision-robustness of the λc shift: cited to 009, not re-run here.

## Limitations

- Stage-A is fp32 / AdamW / 3 seeds / 6 λ-points — λc is bracketed to (0.01,
  0.03) for MSE, not point-fit; StableMax's 2/3 grok rates at some λ reflect
  the run-to-run StableMax instability already documented in 009 (existence-grade).
- prob-MSE here is softmax-prob MSE; logit-MSE (Stage-B) may differ.
- Single testbed (mod-add p=97, d=128/2L).

## EoS-2/η sharpness arm (Bundle-B optional, 2026-06-15) — CLEAN-NEGATIVE on its one novel claim → CUT

Built the chartered EoS piece (`objective_family/run_eos_sharpness.py` +
`analyze_eos_sharpness.py`): track loss-Hessian sharpness λmax(∇²L) (HVP power
iteration, MATH SDPA backend) across {softmax, MSE, StableMax} × {AdamW, Muon},
full-batch mod-add, wd=0.1, n=3. Data: `results/objective_eos/` (18 runs),
`results/figures-018/eos_sharpness_verdict.json`.

| opt | obj | grok | test | sharp_max | λmax/(2/η) |
|---|---|---|---|---|---|
| adamw | softmax | 2000 | 1.000 | 19.1 | 0.010 |
| adamw | mse | 6000 | 0.999 | 54.7 | 0.027 |
| adamw | stablemax | 2000 | **0.011 (did NOT grok)** | 13.3 | 0.007 |
| muon | softmax | 500 | 1.000 | 19.1 | 0.19 |
| muon | mse | 500 | 1.000 | **0.59** | 0.006 |
| muon | stablemax | 500 | 1.000 | 12.6 | 0.13 |

**Verdict — the arm does NOT yield a clean positive; recommend CUT from paper-B
(it was already flagged the weakest/cuttable arm by the novelty scan).**
1. **Claim 3 (Muon flattens cross-objective sharpness) — NOT supported.** Muon's
   cross-objective sharp_max spread is *larger*, not smaller (CV 0.71 ≥ AdamW 0.63).
   MSE is the SHARPEST objective under AdamW (54.7) but the FLATTEST under Muon (0.59):
   the sharpness *ordering* is optimizer-dependent, not homogenized. The clean-novelty
   claim is falsified by its own data.
2. **Confound:** adamw/stablemax did NOT grok at wd=0.1 (final test 0.011), so the
   AdamW cross-objective comparison is contaminated and "grokking held fixed" fails for
   that cell. n=3.
3. **Claims 1–2 are prior art** (novelty-eos-normctl-2026-0615.md): objective-dependent
   sharpness = Cohen 2021 (generic GD); λmax ≪ 2/η under AdamW = expected from Cohen 2022
   (~38/η preconditioned). Neither is ours.

Net: the EoS arm is documented as a clean-negative optional probe (Muon does not flatten
the objective-dependence of sharpness; landscape sharpness is jointly objective- and
optimizer-dependent, with Muon+MSE notably ultra-flat). Paper-B keeps at most a
one-paragraph honest mention; the OBJ1×Muon clock result (Stage-A/B above) stands on its
own and does not depend on this arm.

## Figures / data

`results/figures-018/fig_objective.png` — AdamW delay-vs-λ per objective (the λc
shift; MSE λc≈0.03 finite) + Muon-vs-AdamW λ=0 delay bars (Muon erases it, all
objs delay≈1). Raw: `results/objective_family/` per-cell jsonl (144 fp32 cells;
aborted fp64 partials quarantined in `_fp64_aborted_partials/`).
