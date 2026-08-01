# B-T0-2 endpoint-uncertainty propagation for derived meta-slopes

sigma_slope = sqrt(2)*Delta/span; 95% CI = +-1.96 sigma.

| study | derived slope | span (dex) | sigma (D=0.05) | 95% CI (D=0.05) | sigma (D=0.10) | 95% CI (D=0.10) |
|---|---|---|---|---|---|---|
| Norm-separation law (Truong/Khanh 2026) | -0.78 | 1.0 | 0.071 | [-0.92, -0.64] | 0.141 | [-1.06, -0.50] |
| Weight-decay regimes (Verma 2026) | -0.86 | 1.301 | 0.054 | [-0.97, -0.75] | 0.109 | [-1.07, -0.65] |
| Multi-task dual (Xu 2026) | -0.87 | 1.0 | 0.071 | [-1.01, -0.73] | 0.141 | [-1.15, -0.59] |
| Multi-task tri (Xu 2026) | -0.97 | 1.0 | 0.071 | [-1.11, -0.83] | 0.141 | [-1.25, -0.69] |

Reading: under the fine-increment scenario the four derived exponents carry 95% CIs of width ~0.21-0.28; under the coarse scenario ~0.43-0.55. The pairwise differences among the derived prior exponents (0.09-0.19 in magnitude) are within these CIs, so the cross-study scatter is descriptive: published exponents scatter across [-1, -0.5] and are not mutually distinguishable at plausible endpoint precision.
