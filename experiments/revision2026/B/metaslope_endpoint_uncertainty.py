#!/usr/bin/env python3
"""B-T0-2: propagate endpoint uncertainty into the derived meta-slopes of
Paper B's Table tab:meta-slope (Fig. B_metaslope).

The 'derived' exponents were computed by us from two reported delay
endpoints: slope = log10(T2/T1) / log10(lam2/lam1). Each endpoint T_i is
known only to a reporting increment (values read from published figures or
quoted at coarse rounding), so we assign each endpoint an uncertainty of
+-Delta dex (log10 units) -- i.e. +-half a reporting increment on a log
axis -- and propagate:

    sigma_slope = sqrt(2) * Delta / span,   span = log10(lam2/lam1).

Scenarios: Delta = 0.05 dex (~ +-12% per endpoint; half a fine log-grid
increment) and Delta = 0.10 dex (~ +-26%; half a coarse increment).
95% CI = +-1.96 sigma.

Output: metaslope_uncertainty.json + .md
"""
import json
import os

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))

STUDIES = [
    # (label, derived slope, lambda range)
    ("Norm-separation law (Truong/Khanh 2026)", -0.78, (0.1, 1.0)),
    ("Weight-decay regimes (Verma 2026)",       -0.86, (0.1, 2.0)),
    ("Multi-task dual (Xu 2026)",               -0.87, (0.1, 1.0)),
    ("Multi-task tri (Xu 2026)",                -0.97, (0.1, 1.0)),
]
DELTAS = [0.05, 0.10]


def main():
    rows = []
    for label, slope, (l1, l2) in STUDIES:
        span = np.log10(l2 / l1)
        row = {"study": label, "slope": slope, "span_dex": round(span, 3)}
        for d in DELTAS:
            sig = np.sqrt(2) * d / span
            row[f"sigma_delta{d:g}"] = round(sig, 4)
            row[f"ci95_delta{d:g}"] = [round(slope - 1.96 * sig, 3),
                                       round(slope + 1.96 * sig, 3)]
        rows.append(row)

    with open(os.path.join(OUT, "metaslope_uncertainty.json"), "w") as f:
        json.dump(rows, f, indent=2)

    lines = ["# B-T0-2 endpoint-uncertainty propagation for derived meta-slopes",
             "",
             "sigma_slope = sqrt(2)*Delta/span; 95% CI = +-1.96 sigma.",
             "",
             "| study | derived slope | span (dex) | "
             "sigma (D=0.05) | 95% CI (D=0.05) | sigma (D=0.10) | 95% CI (D=0.10) |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['study']} | {r['slope']:+.2f} | {r['span_dex']} "
            f"| {r['sigma_delta0.05']:.3f} | [{r['ci95_delta0.05'][0]:+.2f}, "
            f"{r['ci95_delta0.05'][1]:+.2f}] "
            f"| {r['sigma_delta0.1']:.3f} | [{r['ci95_delta0.1'][0]:+.2f}, "
            f"{r['ci95_delta0.1'][1]:+.2f}] |")
    lines += [
        "",
        "Reading: under the fine-increment scenario the four derived exponents "
        "carry 95% CIs of width ~0.21-0.28; under the coarse scenario ~0.43-0.55. "
        "The pairwise differences among the derived prior exponents "
        "(0.09-0.19 in magnitude) are within these CIs, so the cross-study "
        "scatter is descriptive: published exponents scatter across [-1, -0.5] "
        "and are not mutually distinguishable at plausible endpoint precision.",
    ]
    md = "\n".join(lines) + "\n"
    with open(os.path.join(OUT, "metaslope_uncertainty.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
