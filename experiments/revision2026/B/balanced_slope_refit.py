#!/usr/bin/env python3
"""B revision: balanced vs pooled delay--lambda slope fits, sensitivity, splice.

All numbers are recomputed from raw jsonls (never from derived tables).

Population definitions mirror censored_slopes.py exactly (softmax CE + AdamW
throughout, fp32 unless stated):

  headline (n=9)     grok_numerics fp32 lam in {0.01,0.1} defloored (delay>400)
                     + grok_numerics_fine fp32 lam=1 (cadence 5)
  new ladder (n=28)  pilot-AB/p1b1_fp32ladder lam {0.01,0.03,0.1,0.3}, seeds
                     10-16, cadence 5
  four-lambda (n=40) archived defloored {0.01,0.1} + wdfine {0.03,0.3} + new 28
  all (n=43)         headline + wdfine {0.03,0.3} + new 28  (n=10 at each of
                     0.01/0.03/0.1/0.3, n=3 at lam=1)

Fits reported on the 43-run population:
  * pooled OLS (one point per run) -- the estimator the manuscript published
  * BALANCED level-means OLS (one point per lambda level) -- removes the
    unbalanced-n bias (lam=1 has n=3 vs n=10 elsewhere)
  * lambda-clustered (CR1) robust SE on the pooled fit
  * drop-one-lambda-level jackknife (pooled)

Plus:
  * cadence-splice quantification: swapping the cadence-5 fine lam=1 cells for
    the cadence-100 grid lam=1 cells, on matched populations
  * Fisher exact test for the prob-MSE lam_c grok-fraction collapse
    (objective_family archived seeds + t1rem-AB/p2b1r_probmse extension)

Outputs balanced_slope_refit.json + balanced_slope_refit.md in this directory.
CPU-only.
"""
from pathlib import Path
import glob
import json
import os

import numpy as np
from scipy import stats

EXP = str(Path(__file__).resolve().parents[3] / 'experiments')
RES = os.path.join(EXP, "results")
OUT = os.path.join(EXP, "revision2026", "B")
PILOT = os.path.join(EXP, "revision2026", "pilot-AB", "p1b1_fp32ladder")
PROBMSE = os.path.join(EXP, "revision2026", "t1rem-AB", "p2b1r_probmse")
BUDGET = 30000
FLOOR_DELAY = 400  # analyzer floor at eval_every=100


# --------------------------------------------------------------------------
# raw-jsonl loading
# --------------------------------------------------------------------------
def load_dir(d, head="softmax", opt="adamw"):
    out = []
    root = d if os.path.isabs(d) else os.path.join(RES, d)
    for path in sorted(glob.glob(os.path.join(root, "*.jsonl"))):
        if path.endswith("_smoke.jsonl"):
            continue
        last = None
        with open(path) as f:
            for line in f:
                if line.strip():
                    last = line
        try:
            s = json.loads(last)["_summary"]
        except (KeyError, json.JSONDecodeError, TypeError):
            continue
        if head is not None and s.get("head") != head:
            continue
        if opt is not None and s.get("optimizer") != opt:
            continue
        mem, grok = s["memorize_step"], s["grok_step"]
        out.append({
            "dtype": s["dtype"], "wd": float(s["weight_decay"]),
            "seed": s["seed"], "cad": s["eval_every"],
            "mem": mem, "grok": grok,
            "delay": (grok - mem) if (mem is not None and grok is not None) else None,
            "no_grok": grok is None,
            "src": os.path.basename(root), "file": os.path.basename(path),
        })
    return out


# --------------------------------------------------------------------------
# estimators
# --------------------------------------------------------------------------
def _xy(runs):
    pts = [(r["wd"], r["delay"]) for r in runs
           if not r["no_grok"] and r["wd"] > 0 and r["delay"] and r["delay"] > 0]
    x = np.log10(np.array([w for w, _ in pts], float))
    y = np.log10(np.array([d for _, d in pts], float))
    return x, y


def ols(runs):
    """Pooled OLS, identical estimator to analyze_numerics.loglog_slope."""
    x, y = _xy(runs)
    A = np.vstack([x, np.ones_like(x)]).T
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    dof = max(len(x) - 2, 1)
    s2 = (res[0] / dof) if len(res) else 0.0
    cov = s2 * np.linalg.inv(A.T @ A)
    se = float(np.sqrt(cov[0, 0]))
    return {"slope": float(coef[0]), "se": se, "intercept": float(coef[1]),
            "n": int(len(x)), "dof": int(dof),
            "ci95": [float(coef[0] - stats.t.ppf(0.975, dof) * se),
                     float(coef[0] + stats.t.ppf(0.975, dof) * se)]}


def balanced_level_means(runs):
    """Unweighted OLS on one point per lambda level (mean of log10 delay).

    Removes the unbalanced-n weighting of the pooled fit: every lambda level
    contributes exactly one observation regardless of how many seeds it has.
    """
    x, y = _xy(runs)
    levels = sorted(set(x.tolist()))
    xm = np.array(levels, float)
    ym = np.array([y[np.isclose(x, L)].mean() for L in levels], float)
    ns = [int(np.isclose(x, L).sum()) for L in levels]
    A = np.vstack([xm, np.ones_like(xm)]).T
    coef, res, *_ = np.linalg.lstsq(A, ym, rcond=None)
    dof = max(len(xm) - 2, 1)
    s2 = (res[0] / dof) if len(res) else 0.0
    cov = s2 * np.linalg.inv(A.T @ A)
    se = float(np.sqrt(cov[0, 0]))
    return {"slope": float(coef[0]), "se": se, "intercept": float(coef[1]),
            "n_levels": int(len(xm)), "dof": int(dof),
            "n_per_level": dict(zip([round(float(10 ** L), 4) for L in levels], ns)),
            "level_mean_log10_delay": dict(
                zip([round(float(10 ** L), 4) for L in levels],
                    [round(float(v), 4) for v in ym])),
            "ci95": [float(coef[0] - stats.t.ppf(0.975, dof) * se),
                     float(coef[0] + stats.t.ppf(0.975, dof) * se)]}


def cluster_robust(runs):
    """CR1 cluster-robust SE on the pooled OLS, clustering by lambda level."""
    x, y = _xy(runs)
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    XtX_inv = np.linalg.inv(A.T @ A)
    meat = np.zeros((2, 2))
    clusters = sorted(set(x.tolist()))
    for L in clusters:
        m = np.isclose(x, L)
        u = A[m].T @ resid[m]
        meat += np.outer(u, u)
    G, n, k = len(clusters), len(x), 2
    cov0 = XtX_inv @ meat @ XtX_inv  # CR0, no small-sample correction
    c = (G / (G - 1.0)) * ((n - 1.0) / (n - k))  # CR1 small-sample correction
    cov = c * cov0
    se = float(np.sqrt(cov[0, 0]))
    dof = G - 1
    return {"slope": float(coef[0]), "se_cluster": se, "n_clusters": int(G),
            "se_cluster_cr0": float(np.sqrt(cov0[0, 0])),
            "se_cluster_G_only": float(np.sqrt(G / (G - 1.0) * cov0[0, 0])),
            "n": int(n), "dof": int(dof),
            "ci95": [float(coef[0] - stats.t.ppf(0.975, dof) * se),
                     float(coef[0] + stats.t.ppf(0.975, dof) * se)]}


def drop_one_level(runs):
    """Pooled OLS refit with each lambda level deleted in turn."""
    x, _ = _xy(runs)
    levels = sorted({round(float(10 ** L), 4) for L in x.tolist()})
    out = {}
    for lam in levels:
        keep = [r for r in runs if not np.isclose(r["wd"], lam)]
        o = ols(keep)
        out[lam] = {"slope": o["slope"], "se": o["se"], "n": o["n"]}
    return out


# --------------------------------------------------------------------------
def main():
    grid = load_dir("grok_numerics")
    fine = load_dir("grok_numerics_fine")
    wdfine = load_dir("grok_numerics_wdfine")
    master = load_dir("grok_numerics_masterweight")
    pilot = load_dir(PILOT)

    def sel(runs, dtype, wds):
        return [r for r in runs if r["dtype"] == dtype and r["wd"] in wds]

    def defl(runs):
        return [r for r in runs if r["delay"] is None or r["delay"] > FLOOR_DELAY]

    # --- populations -----------------------------------------------------
    headline = defl(sel(grid, "fp32", (0.01, 0.1))) + sel(fine, "fp32", (1.0,))
    new28 = sel(pilot, "fp32", (0.01, 0.03, 0.1, 0.3))
    arch4 = defl(sel(grid, "fp32", (0.01, 0.1))) + sel(wdfine, "fp32", (0.03, 0.3))
    four = arch4 + new28
    allpop = headline + sel(wdfine, "fp32", (0.03, 0.3)) + new28

    assert len(headline) == 9, len(headline)
    assert len(new28) == 28 and all(not r["no_grok"] for r in new28), len(new28)
    assert len(four) == 40, len(four)
    assert len(allpop) == 43, len(allpop)

    res = {"populations": {}, "regression_check": {}, "balanced": {},
           "cluster": {}, "drop_one": {}, "cadence_splice": {},
           "probmse_fisher": {}}

    # --- 1. regression check against published / red-team OLS values ------
    checks = [
        ("fp32 headline (n=9)", headline, -0.496, 0.094),
        ("fp32 new ladder (n=28)", new28, -0.357, 0.073),
        ("fp32 combined four-lambda (n=40)", four, -0.367, 0.062),
        ("fp32 combined all (n=43)", allpop, -0.414, 0.053),
        # published precision-arm slopes, for the byte-level regression check
        ("bf16 defloored", defl(sel(grid, "bf16", (0.01, 0.1, 1.0))), -0.000, 0.120),
        ("bf16 + fp32 master", sel(master, "bf16_master_fp32", (0.01, 0.1, 1.0)),
         -0.463, 0.096),
        ("fp32 identical-grid", sel(grid, "fp32", (0.01, 0.1, 1.0)), -0.479, 0.092),
    ]
    for name, runs, exp_slope, exp_se in checks:
        o = ols(runs)
        res["regression_check"][name] = {
            **o,
            "claimed_slope": exp_slope, "claimed_se": exp_se,
            "slope_matches_2dp": bool(abs(o["slope"] - exp_slope) < 0.005),
            "se_matches_2dp": bool(abs(o["se"] - exp_se) < 0.005),
            "n_runs": len(runs),
            "n_no_grok": sum(r["no_grok"] for r in runs),
        }

    for name, runs in [("headline_n9", headline), ("new_ladder_n28", new28),
                       ("four_lambda_n40", four), ("all_n43", allpop)]:
        x, _ = _xy(runs)
        lv = sorted({round(float(10 ** L), 4) for L in x.tolist()})
        res["populations"][name] = {
            "n_runs": len(runs), "n_grokked": int(len(x)),
            "lambdas": lv,
            "n_per_lambda": {lam: sum(1 for r in runs
                                      if np.isclose(r["wd"], lam) and not r["no_grok"])
                             for lam in lv},
            "cadences": sorted({r["cad"] for r in runs}),
            "sources": sorted({r["src"] for r in runs}),
        }

    # --- 2. balanced level-means + cluster-robust on the 43-run population -
    res["balanced"]["all_n43"] = balanced_level_means(allpop)
    res["balanced"]["four_lambda_n40"] = balanced_level_means(four)
    res["cluster"]["all_n43"] = cluster_robust(allpop)
    res["cluster"]["four_lambda_n40"] = cluster_robust(four)
    res["pooled"] = {"all_n43": ols(allpop), "four_lambda_n40": ols(four)}

    # --- 3. drop-one-cell -------------------------------------------------
    res["drop_one"]["all_n43_pooled"] = drop_one_level(allpop)
    res["drop_one"]["all_n43_balanced"] = {
        lam: balanced_level_means([r for r in allpop if not np.isclose(r["wd"], lam)])
        for lam in res["populations"]["all_n43"]["lambdas"]}

    # --- 4. cadence-splice quantification ---------------------------------
    # (a) headline population: cadence-5 fine lam=1 vs cadence-100 grid lam=1,
    #     everything else held fixed (defloored grid lam in {0.01,0.1}).
    base = defl(sel(grid, "fp32", (0.01, 0.1)))
    grid_l1 = sel(grid, "fp32", (1.0,))
    fine_l1 = sel(fine, "fp32", (1.0,))
    h_fine = ols(base + fine_l1)
    h_grid = ols(base + grid_l1)
    # (b) five-lambda population (the published -0.49 fit) with the same swap
    five_base = sel(grid, "fp32", (0.01, 0.1)) + sel(wdfine, "fp32", (0.03, 0.3))
    f_grid = ols(five_base + grid_l1)
    f_fine = ols(defl(sel(grid, "fp32", (0.01, 0.1)))
                 + sel(wdfine, "fp32", (0.03, 0.3)) + fine_l1)
    # (c) 43-run population with the lam=1 cells swapped to cadence 100
    a_grid = ols(defl(sel(grid, "fp32", (0.01, 0.1)))
                 + sel(wdfine, "fp32", (0.03, 0.3)) + new28 + grid_l1)
    res["cadence_splice"] = {
        "headline_with_fine_cad5_lam1": h_fine,
        "headline_with_grid_cad100_lam1": h_grid,
        "headline_delta_slope": float(h_fine["slope"] - h_grid["slope"]),
        "five_lambda_with_fine_cad5_lam1": f_fine,
        "five_lambda_with_grid_cad100_lam1": f_grid,
        "five_lambda_delta_slope": float(f_fine["slope"] - f_grid["slope"]),
        "all43_with_fine_cad5_lam1": ols(allpop),
        "all43_with_grid_cad100_lam1": a_grid,
        "all43_delta_slope": float(ols(allpop)["slope"] - a_grid["slope"]),
        "lam1_delays_cadence5_fine": sorted(r["delay"] for r in fine_l1),
        "lam1_delays_cadence100_grid": sorted(r["delay"] for r in grid_l1),
    }

    # --- 5. prob-MSE lambda_c Fisher exact --------------------------------
    arch_mse = load_dir("objective_family", head="mse")
    new_mse = load_dir(PROBMSE, head="mse")
    mse = [r for r in arch_mse + new_mse if r["dtype"] == "fp32"]
    by_lam = {}
    for r in mse:
        by_lam.setdefault(r["wd"], []).append(r)
    counts = {lam: {"n": len(v), "grok": sum(not r["no_grok"] for r in v),
                    "grok_steps": sorted(r["grok"] for r in v if not r["no_grok"]),
                    "seeds": sorted(r["seed"] for r in v)}
              for lam, v in sorted(by_lam.items())}
    res["probmse_fisher"]["counts_by_lambda"] = {str(k): v for k, v in counts.items()}
    tests = {}
    for a, b in [(0.01, 0.03), (0.01, 0.1)]:
        if a in counts and b in counts:
            ka, na = counts[a]["grok"], counts[a]["n"]
            kb, nb = counts[b]["grok"], counts[b]["n"]
            table = [[ka, na - ka], [kb, nb - kb]]
            odds, p = stats.fisher_exact(table)
            tests[f"lam{a}_vs_lam{b}"] = {
                "table": table, "p_two_sided": float(p),
                "grok_a": f"{ka}/{na}", "grok_b": f"{kb}/{nb}"}
    # the original n=3 comparison, for the record
    tests["archived_only_0p01_vs_0p03"] = None
    arch_only = {}
    for r in arch_mse:
        if r["dtype"] == "fp32":
            arch_only.setdefault(r["wd"], []).append(r)
    if 0.01 in arch_only and 0.03 in arch_only:
        ka = sum(not r["no_grok"] for r in arch_only[0.01]); na = len(arch_only[0.01])
        kb = sum(not r["no_grok"] for r in arch_only[0.03]); nb = len(arch_only[0.03])
        odds, p = stats.fisher_exact([[ka, na - ka], [kb, nb - kb]])
        tests["archived_only_0p01_vs_0p03"] = {
            "table": [[ka, na - ka], [kb, nb - kb]], "p_two_sided": float(p),
            "grok_a": f"{ka}/{na}", "grok_b": f"{kb}/{nb}"}
    res["probmse_fisher"]["tests"] = tests
    res["probmse_fisher"]["lambda_grid_gap"] = {
        "lambdas_run": sorted(counts),
        "note": "no lambda between 0.01 and 0.03; boundary localized to a 3x gap",
    }

    with open(os.path.join(OUT, "balanced_slope_refit.json"), "w") as f:
        json.dump(res, f, indent=2, default=str)

    # --- readable report --------------------------------------------------
    L = ["# B revision: balanced vs pooled delay--lambda slope, sensitivity, splice",
         "",
         "All values recomputed from raw jsonls. Model: log10(delay) = a + b log10(lambda).",
         "", "## 1. Regression check (pooled OLS)", "",
         "| population | n | repro OLS | claimed | slope match | SE match |",
         "|---|---|---|---|---|---|"]
    for name, c in res["regression_check"].items():
        L.append(f"| {name} | {c['n']} | {c['slope']:+.3f} +- {c['se']:.3f} "
                 f"| {c['claimed_slope']:+.3f} +- {c['claimed_se']:.3f} "
                 f"| {'YES' if c['slope_matches_2dp'] else 'NO'} "
                 f"| {'YES' if c['se_matches_2dp'] else 'NO'} |")

    b = res["balanced"]["all_n43"]; p = res["pooled"]["all_n43"]
    cl = res["cluster"]["all_n43"]
    L += ["", "## 2. Same 43 runs, three estimators", "",
          "| estimator | slope | SE | 95% CI | dof |", "|---|---|---|---|---|",
          f"| pooled OLS (per-run) | {p['slope']:+.3f} | {p['se']:.3f} "
          f"| [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] | {p['dof']} |",
          f"| balanced level-means | {b['slope']:+.3f} | {b['se']:.3f} "
          f"| [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}] | {b['dof']} |",
          f"| pooled, lambda-clustered SE | {cl['slope']:+.3f} | {cl['se_cluster']:.3f} "
          f"| [{cl['ci95'][0]:+.3f}, {cl['ci95'][1]:+.3f}] | {cl['dof']} |",
          "",
          f"n per lambda: {b['n_per_level']}",
          f"level means of log10 delay: {b['level_mean_log10_delay']}"]

    L += ["", "## 3. Drop-one-lambda-level (43-run population)", "",
          "| dropped lambda | pooled slope | SE | n | balanced slope |",
          "|---|---|---|---|---|"]
    for lam, d in res["drop_one"]["all_n43_pooled"].items():
        bb = res["drop_one"]["all_n43_balanced"][lam]
        L.append(f"| {lam} | {d['slope']:+.3f} | {d['se']:.3f} | {d['n']} "
                 f"| {bb['slope']:+.3f} |")

    cs = res["cadence_splice"]
    L += ["", "## 4. Cadence splice (cadence-5 fine lam=1 vs cadence-100 grid lam=1)",
          "",
          "| population | with cadence-5 lam=1 | with cadence-100 lam=1 | delta |",
          "|---|---|---|---|",
          f"| headline (n=9) | {cs['headline_with_fine_cad5_lam1']['slope']:+.3f} "
          f"| {cs['headline_with_grid_cad100_lam1']['slope']:+.3f} "
          f"| {cs['headline_delta_slope']:+.3f} |",
          f"| five-lambda | {cs['five_lambda_with_fine_cad5_lam1']['slope']:+.3f} "
          f"| {cs['five_lambda_with_grid_cad100_lam1']['slope']:+.3f} "
          f"| {cs['five_lambda_delta_slope']:+.3f} |",
          f"| all (43) | {cs['all43_with_fine_cad5_lam1']['slope']:+.3f} "
          f"| {cs['all43_with_grid_cad100_lam1']['slope']:+.3f} "
          f"| {cs['all43_delta_slope']:+.3f} |",
          "",
          f"lam=1 delays, cadence 5: {cs['lam1_delays_cadence5_fine']}",
          f"lam=1 delays, cadence 100: {cs['lam1_delays_cadence100_grid']}"]

    L += ["", "## 5. prob-MSE lambda_c grok-fraction collapse (Fisher exact)", "",
          "| lambda | grok / n | grok steps |", "|---|---|---|"]
    for lam, c in res["probmse_fisher"]["counts_by_lambda"].items():
        L.append(f"| {lam} | {c['grok']}/{c['n']} | {c['grok_steps']} |")
    L.append("")
    for k, t in res["probmse_fisher"]["tests"].items():
        if t:
            L.append(f"- {k}: {t['grok_a']} vs {t['grok_b']}, "
                     f"Fisher exact two-sided p = {t['p_two_sided']:.4f}")
    md = "\n".join(L) + "\n"
    with open(os.path.join(OUT, "balanced_slope_refit.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
