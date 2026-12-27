#!/usr/bin/env python3
"""B-T0-1: censored-regression refits of the Paper-B delay-lambda log-log slopes.

Model: log10(delay) = a + b*log10(lambda) + eps, eps ~ N(0, sigma^2).

Two censoring mechanisms the published OLS fits ignore:
  (1) right-censoring at the 30k-step budget: runs that never grok within
      budget were EXCLUDED from the OLS fits; here they enter the likelihood
      as right-censored at L = 30000 - memorize_step (a lower bound on the
      true delay).
  (2) eval-cadence quantization as interval censoring: with cadence c the
      measured grok/memorize steps are first-eval-past-threshold values, so
      the true delay d_true of a run with measured delay d lies in
      (d - c, d + c); each grokked run contributes an interval likelihood
      Phi((log10(d+c)-mu)/sig) - Phi((log10(d-c)-mu)/sig)  (lower bound
      -inf when d <= c).

Fit populations mirror the published fits exactly (same runs), with the
censored fits ADDING the never-grokked runs that OLS dropped.

Arms (softmax CE x AdamW throughout):
  fp32 defloored   grid lam in {0.01,0.1} (eval=100) + fine lam=1 (eval=5)   OLS -0.50+-0.09
  bf16 defloored   grid lam in {0.01,0.1,1.0} (eval=100; no fine cells)      OLS  0.00+-0.12
  fp64 defloored   grid lam in {0.01,0.1} + fine lam=1; 2/3 no-grok at 0.01  OLS -0.87+-0.11
  bf16+fp32master  masterweight grid lam in {0.01,0.1,1.0} (eval=100)        OLS -0.46+-0.10
  fp32 same-grid   grid lam in {0.01,0.1,1.0} (eval=100, incl. floor cells)  OLS -0.48+-0.09
  fp32 5-lambda    {0.01,0.03,0.1,0.3,1.0} grid+wdfine (variants tried)      OLS -0.49+-0.08
  bf16 5-lambda    {0.01,0.03,0.1,0.3,1.0} grid+wdfine                       OLS -0.00+-0.10

Outputs: censored_slopes.json + censored_slopes.md in this directory.
CPU-only; reads raw jsonls under experiments/results/.
"""
from pathlib import Path
import glob
import json
import os

import numpy as np
from scipy import optimize, stats

EXP = str(Path(__file__).resolve().parents[3] / 'experiments')
RES = os.path.join(EXP, "results")
OUT = os.path.join(EXP, "revision2026", "B")
PILOT = os.path.join(EXP, "revision2026", "pilot-AB", "p1b1_fp32ladder")
BUDGET = 30000
FLOOR_DELAY = 400  # analyzer floor: delay <= 400 at eval_every=100


def load_dir(d):
    """-> list of dicts with dtype, wd, seed, eval_every, mem, grok, delay."""
    out = []
    root = d if os.path.isabs(d) else os.path.join(RES, d)
    for path in sorted(glob.glob(os.path.join(root, "*.jsonl"))):
        if path.endswith("_smoke.jsonl"):
            continue
        with open(path) as f:
            last = None
            for line in f:
                if line.strip():
                    last = line
        try:
            s = json.loads(last)["_summary"]
        except (KeyError, json.JSONDecodeError, TypeError):
            continue
        if s.get("head") != "softmax" or s.get("optimizer") != "adamw":
            continue
        mem, grok = s["memorize_step"], s["grok_step"]
        out.append({
            "dtype": s["dtype"], "wd": float(s["weight_decay"]),
            "seed": s["seed"], "cad": s["eval_every"],
            "mem": mem, "grok": grok,
            "delay": (grok - mem) if (mem is not None and grok is not None) else None,
            "no_grok": grok is None,
            "src": d,
        })
    return out


def ols(pts):
    """pts: (lam, delay) with delay>0. Same estimator as analyze_numerics.loglog_slope."""
    pts = [(w, d) for w, d in pts if w > 0 and d is not None and d > 0]
    x = np.log10([w for w, _ in pts]); y = np.log10([d for _, d in pts])
    A = np.vstack([x, np.ones_like(x)]).T
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    dof = max(len(x) - 2, 1)
    s2 = (res[0] / dof) if len(res) else 0.0
    cov = s2 * np.linalg.inv(A.T @ A)
    return {"slope": float(coef[0]), "se": float(np.sqrt(cov[0, 0])),
            "intercept": float(coef[1]), "n": len(x)}


def build_obs(runs, quantized=True):
    """runs -> observation list for the censored likelihood.
    Each obs: (x=log10 lam, kind, lo, hi) with lo/hi = log10 delay bounds.
    kind 'int' = interval-censored grokked run; 'right' = right-censored."""
    obs = []
    for r in runs:
        x = np.log10(r["wd"])
        if r["no_grok"]:
            if r["mem"] is None:
                continue  # never memorized: delay undefined, excluded everywhere
            lo = np.log10(BUDGET - r["mem"])
            obs.append((x, "right", lo, np.inf))
        else:
            d, c = r["delay"], (r["cad"] if quantized else 0)
            if c == 0:
                obs.append((x, "exact", np.log10(d), np.log10(d)))
            else:
                hi = np.log10(d + c)
                lo = np.log10(d - c) if d - c > 0 else -np.inf
                obs.append((x, "int", lo, hi))
    return obs


def nll(params, obs):
    a, b, logsig = params
    sig = np.exp(logsig)
    total = 0.0
    for x, kind, lo, hi in obs:
        mu = a + b * x
        if kind == "right":
            total -= stats.norm.logsf(lo, loc=mu, scale=sig)
        elif kind == "exact":
            total -= stats.norm.logpdf(lo, loc=mu, scale=sig)
        else:
            p = stats.norm.cdf(hi, loc=mu, scale=sig) - \
                (stats.norm.cdf(lo, loc=mu, scale=sig) if np.isfinite(lo) else 0.0)
            total -= np.log(max(p, 1e-300))
    return total


def num_hessian(f, p, h=1e-4):
    n = len(p)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            pp = np.array(p, float)
            pp[i] += h; pp[j] += h; fpp = f(pp)
            pp = np.array(p, float)
            pp[i] += h; pp[j] -= h; fpm = f(pp)
            pp = np.array(p, float)
            pp[i] -= h; pp[j] += h; fmp = f(pp)
            pp = np.array(p, float)
            pp[i] -= h; pp[j] -= h; fmm = f(pp)
            H[i, j] = (fpp - fpm - fmp + fmm) / (4 * h * h)
    return H


def censored_fit(runs, quantized=True):
    obs = build_obs(runs, quantized=quantized)
    n_right = sum(1 for o in obs if o[1] == "right")
    # start at OLS of the grokked points
    pts = [(r["wd"], r["delay"]) for r in runs if not r["no_grok"]]
    o = ols(pts)
    x0 = np.array([o["intercept"], o["slope"], np.log(max(o["se"] * 2, 0.05))])
    best = None
    for x_init in (x0, x0 + np.array([0.1, 0.1, 0.3])):
        r1 = optimize.minimize(nll, x_init, args=(obs,), method="Nelder-Mead",
                               options={"xatol": 1e-8, "fatol": 1e-10,
                                        "maxiter": 20000})
        if best is None or r1.fun < best.fun:
            best = r1
    p = best.x
    H = num_hessian(lambda q: nll(q, obs), p)
    try:
        cov = np.linalg.inv(H)
        se_b = float(np.sqrt(max(cov[1, 1], 0.0)))
    except np.linalg.LinAlgError:
        se_b = float("nan")
    return {"slope": float(p[1]), "se": se_b, "intercept": float(p[0]),
            "sigma": float(np.exp(p[2])), "n_obs": len(obs),
            "n_right_censored": n_right, "nll": float(best.fun)}


def main():
    grid = load_dir("grok_numerics")
    fine = load_dir("grok_numerics_fine")
    wdfine = load_dir("grok_numerics_wdfine")
    master = load_dir("grok_numerics_masterweight")

    def sel(runs, dtype, wds):
        return [r for r in runs if r["dtype"] == dtype and r["wd"] in wds]

    arms = {}

    # --- defloored arms (published tab:precision-slopes) -------------------
    # fp32: grid {0.01,0.1} non-floor + fine lam=1
    fp32_def = ([r for r in sel(grid, "fp32", (0.01, 0.1))
                 if r["delay"] is None or r["delay"] > FLOOR_DELAY]
                + sel(fine, "fp32", (1.0,)))
    arms["fp32 defloored (headline)"] = (fp32_def, "-0.50 +- 0.09")

    # bf16: grid {0.01,0.1,1.0}; no fine cells; analyzer floor-excludes, but
    # bf16 delays are all > 400 so exclusion is vacuous
    bf16_def = [r for r in sel(grid, "bf16", (0.01, 0.1, 1.0))
                if r["delay"] is None or r["delay"] > FLOOR_DELAY]
    arms["bf16 defloored (pure-bf16 path)"] = (bf16_def, "0.00 +- 0.12")

    # fp64: grid {0.01,0.1} (incl. the 2 no-grok runs at 0.01 -> right-censored)
    # + fine lam=1
    fp64_def = ([r for r in sel(grid, "fp64", (0.01, 0.1))
                 if r["delay"] is None or r["delay"] > FLOOR_DELAY]
                + sel(fine, "fp64", (1.0,)))
    arms["fp64 defloored (trap; not like-for-like)"] = (fp64_def, "-0.87 +- 0.11")

    # --- master-weight control block (Section 3.1 paragraph) ---------------
    arms["bf16 + fp32 master (control)"] = (
        sel(master, "bf16_master_fp32", (0.01, 0.1, 1.0)), "-0.46 +- 0.10")
    arms["fp32 identical-grid refit"] = (
        sel(grid, "fp32", (0.01, 0.1, 1.0)), "-0.48 +- 0.09")

    # --- five-lambda hardening refit ---------------------------------------
    five = (0.01, 0.03, 0.1, 0.3, 1.0)
    fp32_five = sel(grid, "fp32", (0.01, 0.1, 1.0)) + sel(wdfine, "fp32", (0.03, 0.3))
    bf16_five = sel(grid, "bf16", (0.01, 0.1, 1.0)) + sel(wdfine, "bf16", (0.03, 0.3))
    arms["fp32 five-lambda refit"] = (fp32_five, "-0.49 +- 0.08")
    arms["bf16 five-lambda refit"] = (bf16_five, "-0.00 +- 0.10")
    # variant: five-lambda with fine lam=1 replacing grid lam=1 (defloored style)
    fp32_five_fine = (sel(grid, "fp32", (0.01, 0.1)) + sel(wdfine, "fp32", (0.03, 0.3))
                      + sel(fine, "fp32", (1.0,)))
    arms["fp32 five-lambda refit (fine lam=1 variant)"] = (fp32_five_fine, None)

    # --- 2026-07 revision: combined populations incl. the new n=7 fp32 ladder
    # (pilot-AB/p1b1_fp32ladder: lam in {0.01,0.03,0.1,0.3}, seeds 10-16,
    #  eval_every=5, all 28 runs grok; delays 545-6040, no floor exclusions)
    new28 = sel(load_dir(PILOT), "fp32", (0.01, 0.03, 0.1, 0.3))
    assert len(new28) == 28 and all(not r["no_grok"] for r in new28), \
        f"expected 28 grokked new runs, got {len(new28)}"
    arms["fp32 new-ladder only (rev. 28 runs, cadence 5)"] = (new28, None)
    # 4-lambda sub-population: all archived defloored fp32 cells at lam<=0.3
    # (grid {0.01,0.1} defloored + wdfine {0.03,0.3}) + new 28 -> n=10 per lam
    arch4 = ([r for r in sel(grid, "fp32", (0.01, 0.1))
              if r["delay"] is None or r["delay"] > FLOOR_DELAY]
             + sel(wdfine, "fp32", (0.03, 0.3)))
    arms["fp32 combined four-lambda (n=10/lam, no lam=1)"] = (arch4 + new28, None)
    # headline-comparable combined population: the published -0.50 population
    # (grid {0.01,0.1} defloored + fine lam=1) + new 28
    arms["fp32 combined headline (publ. pop. + new 28)"] = (fp32_def + new28, None)
    # widest fp32 population: headline + wdfine + new 28 (n=10 at each of the
    # four ladder lambdas, n=3 at lam=1)
    arms["fp32 combined all (headline + wdfine + new 28)"] = (
        fp32_def + sel(wdfine, "fp32", (0.03, 0.3)) + new28, None)

    results = {}
    for name, (runs, published) in arms.items():
        grokked = [(r["wd"], r["delay"]) for r in runs if not r["no_grok"]]
        res = {
            "published": published,
            "n_runs": len(runs),
            "n_no_grok": sum(r["no_grok"] for r in runs),
            "lambdas": sorted({r["wd"] for r in runs}),
            "ols": ols(grokked),
            "mle_interval": censored_fit(
                [r for r in runs if not r["no_grok"]], quantized=True),
            "mle_full": censored_fit(runs, quantized=True),
        }
        results[name] = res

    with open(os.path.join(OUT, "censored_slopes.json"), "w") as f:
        json.dump(results, f, indent=2)

    lines = ["# B-T0-1 censored-regression slope refits",
             "",
             "Model: log10(delay) = a + b log10(lambda). "
             "`MLE interval` = grokked runs only, eval-cadence interval censoring. "
             "`MLE full` = adds never-grokked runs as right-censored at "
             "30000 - memorize_step.",
             "",
             "| arm | published OLS | repro OLS | MLE interval-cens. | "
             "MLE interval+right-cens. | n (right-cens.) |",
             "|---|---|---|---|---|---|"]
    for name, r in results.items():
        o, mi, mf = r["ols"], r["mle_interval"], r["mle_full"]
        lines.append(
            f"| {name} | {r['published'] or '--'} "
            f"| {o['slope']:+.3f} +- {o['se']:.3f} (n={o['n']}) "
            f"| {mi['slope']:+.3f} +- {mi['se']:.3f} "
            f"| {mf['slope']:+.3f} +- {mf['se']:.3f} "
            f"| {mf['n_obs']} ({mf['n_right_censored']}) |")
    md = "\n".join(lines) + "\n"
    with open(os.path.join(OUT, "censored_slopes.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
