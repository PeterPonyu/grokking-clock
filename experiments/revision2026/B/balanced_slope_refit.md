# B revision: balanced vs pooled delay--lambda slope, sensitivity, splice

All values recomputed from raw jsonls. Model: log10(delay) = a + b log10(lambda).

## 1. Regression check (pooled OLS)

| population | n | repro OLS | claimed | slope match | SE match |
|---|---|---|---|---|---|
| fp32 headline (n=9) | 9 | -0.496 +- 0.094 | -0.496 +- 0.094 | YES | YES |
| fp32 new ladder (n=28) | 28 | -0.357 +- 0.073 | -0.357 +- 0.073 | YES | YES |
| fp32 combined four-lambda (n=40) | 40 | -0.367 +- 0.062 | -0.367 +- 0.062 | YES | YES |
| fp32 combined all (n=43) | 43 | -0.414 +- 0.053 | -0.414 +- 0.053 | YES | YES |
| bf16 defloored | 9 | -0.000 +- 0.120 | -0.000 +- 0.120 | YES | YES |
| bf16 + fp32 master | 9 | -0.463 +- 0.096 | -0.463 +- 0.096 | YES | YES |
| fp32 identical-grid | 9 | -0.479 +- 0.092 | -0.479 +- 0.092 | YES | YES |

## 2. Same 43 runs, three estimators

| estimator | slope | SE | 95% CI | dof |
|---|---|---|---|---|
| pooled OLS (per-run) | -0.414 | 0.053 | [-0.521, -0.306] | 41 |
| balanced level-means | -0.457 | 0.067 | [-0.669, -0.244] | 3 |
| pooled, lambda-clustered SE | -0.414 | 0.060 | [-0.580, -0.247] | 4 |

n per lambda: {0.01: 10, 0.03: 10, 0.1: 10, 0.3: 10, 1.0: 3}
level means of log10 delay: {0.01: 3.458, 0.03: 3.3921, 0.1: 3.2131, 0.3: 2.9116, 1.0: 2.5585}

## 3. Drop-one-lambda-level (43-run population)

| dropped lambda | pooled slope | SE | n | balanced slope |
|---|---|---|---|---|
| 0.01 | -0.524 | 0.072 | 33 | -0.555 |
| 0.03 | -0.398 | 0.054 | 33 | -0.442 |
| 0.1 | -0.426 | 0.054 | 33 | -0.457 |
| 0.3 | -0.402 | 0.069 | 33 | -0.464 |
| 1.0 | -0.367 | 0.062 | 40 | -0.367 |

## 4. Cadence splice (cadence-5 fine lam=1 vs cadence-100 grid lam=1)

| population | with cadence-5 lam=1 | with cadence-100 lam=1 | delta |
|---|---|---|---|
| headline (n=9) | -0.496 | -0.479 | -0.017 |
| five-lambda | -0.500 | -0.486 | -0.014 |
| all (43) | -0.414 | -0.406 | -0.007 |

lam=1 delays, cadence 5: [280, 360, 470]
lam=1 delays, cadence 100: [300, 400, 500]

## 5. prob-MSE lambda_c grok-fraction collapse (Fisher exact)

| lambda | grok / n | grok steps |
|---|---|---|
| 0.0 | 0/3 | [] |
| 0.01 | 3/10 | [8200, 26000, 27700] |
| 0.03 | 10/10 | [6400, 7500, 12700, 13700, 17700, 19100, 19400, 22400, 23300, 24100] |
| 0.1 | 10/10 | [4800, 5400, 5500, 5500, 5900, 5900, 6100, 6900, 7000, 7900] |
| 0.3 | 3/3 | [2400, 2400, 2800] |
| 1.0 | 3/3 | [900, 1100, 1100] |

- lam0.01_vs_lam0.03: 3/10 vs 10/10, Fisher exact two-sided p = 0.0031
- lam0.01_vs_lam0.1: 3/10 vs 10/10, Fisher exact two-sided p = 0.0031
- archived_only_0p01_vs_0p03: 0/3 vs 3/3, Fisher exact two-sided p = 0.1000
