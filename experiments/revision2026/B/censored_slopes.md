# B-T0-1 censored-regression slope refits

Model: log10(delay) = a + b log10(lambda). `MLE interval` = grokked runs only, eval-cadence interval censoring. `MLE full` = adds never-grokked runs as right-censored at 30000 - memorize_step.

| arm | published OLS | repro OLS | MLE interval-cens. | MLE interval+right-cens. | n (right-cens.) |
|---|---|---|---|---|---|
| fp32 defloored (headline) | -0.50 +- 0.09 | -0.496 +- 0.094 (n=9) | -0.496 +- 0.083 | -0.496 +- 0.083 | 9 (0) |
| bf16 defloored (pure-bf16 path) | 0.00 +- 0.12 | -0.000 +- 0.120 (n=9) | +0.000 +- 0.106 | +0.000 +- 0.106 | 9 (0) |
| fp64 defloored (trap; not like-for-like) | -0.87 +- 0.11 | -0.871 +- 0.112 (n=7) | -0.871 +- 0.094 | -0.997 +- 0.091 | 9 (2) |
| bf16 + fp32 master (control) | -0.46 +- 0.10 | -0.463 +- 0.096 (n=9) | -0.465 +- 0.087 | -0.465 +- 0.087 | 9 (0) |
| fp32 identical-grid refit | -0.48 +- 0.09 | -0.479 +- 0.092 (n=9) | -0.481 +- 0.085 | -0.481 +- 0.085 | 9 (0) |
| fp32 five-lambda refit | -0.49 +- 0.08 | -0.486 +- 0.079 (n=15) | -0.487 +- 0.076 | -0.487 +- 0.076 | 15 (0) |
| bf16 five-lambda refit | -0.00 +- 0.10 | -0.000 +- 0.100 (n=15) | -0.000 +- 0.094 | -0.000 +- 0.094 | 15 (0) |
| fp32 five-lambda refit (fine lam=1 variant) | -- | -0.500 +- 0.081 (n=15) | -0.500 +- 0.075 | -0.500 +- 0.075 | 15 (0) |
| fp32 new-ladder only (rev. 28 runs, cadence 5) | -- | -0.357 +- 0.073 (n=28) | -0.357 +- 0.070 | -0.357 +- 0.070 | 28 (0) |
| fp32 combined four-lambda (n=10/lam, no lam=1) | -- | -0.367 +- 0.062 (n=40) | -0.367 +- 0.061 | -0.367 +- 0.061 | 40 (0) |
| fp32 combined headline (publ. pop. + new 28) | -- | -0.410 +- 0.056 (n=37) | -0.410 +- 0.054 | -0.410 +- 0.054 | 37 (0) |
| fp32 combined all (headline + wdfine + new 28) | -- | -0.414 +- 0.053 (n=43) | -0.414 +- 0.052 | -0.414 +- 0.052 | 43 (0) |
