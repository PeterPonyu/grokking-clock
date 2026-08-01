# S-B: bf16 decay deletion on FineWeb (sb25, 30 runs)

| lam | zero-frac pure (med, per-seed) | zero-frac master (med) | wn_hidden pure/master | val pure (med) | val master (med) | dval |
|---|---|---|---|---|---|---|
| 0.03 | 1.0000 (1.0000, 1.0000, 1.0000) | 0.000000 | 0.987 | 1.0425 | 1.0498 | -0.0073 |
| 0.1 | 1.0000 (1.0000, 1.0000, 1.0000) | 0.000000 | 1.397 | 1.0430 | 1.0469 | -0.0039 |
| 0.3 | 1.0000 (1.0000, 1.0000, 1.0000) | 0.000000 | 2.251 | 1.0444 | 1.0713 | -0.0269 |
| 1 | 1.0000 (1.0000, 1.0000, 1.0000) | 0.000000 | 3.581 | 1.0430 | 1.1904 | -0.1475 |
| 3 | 0.4213 (0.4213, 0.4275, 0.4193) | 0.000000 | 1.095 | 1.3838 | 1.9180 | -0.5342 |

Trajectory zero-frac ranges (pure): 
- lam=0.03: [1.0000, 1.0000]
- lam=0.1: [1.0000, 1.0000]
- lam=0.3: [1.0000, 1.0000]
- lam=1: [1.0000, 1.0000]
- lam=3: [0.4088, 0.6764]

Pure lam<=1 collapse: max per-seed final-val range across lam {0.03..1} = 0.0254 nats (cross-seed spread at lam=0.03: 0.1250); max hidden-norm rel. range = 5.0288%. eval tracks NOT byte-identical across lambda (GPU kernel nondeterminism, cf. p=251 audit); collapse is statistical, per-seed.

Sanity: meta: weight_decay=0.0 + lam field + lr=1e-3 + amp_bf16=False + lambda* note verified in all 30 runs; decay is the separate elementwise-op path (run_stier_ab.py DecayInParamDtype)
