"""Direction 009 analysis — P1–P4 verdicts for numerics-vs-geometry adjudication.

Reads results/grok_numerics/*.jsonl (STAGE 1 core 48 + any completed STAGE 2
cells; in-flight files without a _summary tail line are skipped, so this script
can run while the grid is still filling). Writes to results/figures-009/:
  numerics_verdicts.json
  fig_numerics.png   P1 delay-vs-λ per dtype | P3 λ=0 bars | P2 SC panel | P4 onsets

Readouts follow the direction doc:
  delay        = grok_step − memorize_step (steps; None if censored)
  SC onset     = first eval step with sat_rate ≥ 0.5
  entropy onset= first eval step with spec_entropy ≤ init − 0.5·(init − min),
                 only when total collapse depth > 0.3 nats
  NLM peak cos = max grad_nlm_cos in [memorize_step, grok_step or end]
Floor discipline (001 Result 7): cells with delay ≤ 400 at eval_every=100 are
flagged floor-limited; they enter tables but are marked in fits.
"""
from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_THIS = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(_THIS, "..", "..", "experiments", "results", "grok_numerics")
FINE = os.path.join(_THIS, "..", "..", "experiments", "results",
                    "grok_numerics_fine")
FIG = os.path.join(_THIS, "..", "..", "experiments", "results", "figures-009")

FLOOR_DELAY = 400  # ≤4 eval intervals at eval_every=100


def load_runs(res_dir: str):
    runs = []
    for path in sorted(glob.glob(os.path.join(res_dir, "*.jsonl"))):
        with open(path) as f:
            lines = []
            for l in f:
                if not l.strip():
                    continue
                try:
                    lines.append(json.loads(l))
                except json.JSONDecodeError:
                    # torn line from an rsync-while-writing race; one eval
                    # record at most — summaries are unaffected
                    print(f"  WARN skipping unparseable line in {os.path.basename(path)}")
        if not lines or "_summary" not in lines[-1]:
            continue  # in-flight or corrupt — skip
        s = lines[-1]["_summary"]
        traj = [r for r in lines if "step" in r]
        runs.append({"name": os.path.basename(path)[:-6], "summary": s, "traj": traj})
    return runs


def derive(run):
    s, traj = run["summary"], run["traj"]
    mem, grok = s["memorize_step"], s["grok_step"]
    delay = (grok - mem) if (mem is not None and grok is not None) else None
    steps = [r["step"] for r in traj]
    sat = [r["sat_rate"] for r in traj]
    ent = [r["spec_entropy"] for r in traj]
    cos = [r["grad_nlm_cos"] for r in traj]

    sc_onset = next((st for st, v in zip(steps, sat) if v >= 0.5), None)

    ent_onset = None
    if ent:
        init, minv = ent[0], min(ent)
        if init - minv > 0.3:
            thresh = init - 0.5 * (init - minv)
            ent_onset = next((st for st, v in zip(steps, ent) if v <= thresh), None)

    lo = mem if mem is not None else 0
    hi = grok if grok is not None else (steps[-1] if steps else 0)
    win = [c for st, c in zip(steps, cos) if lo <= st <= hi and np.isfinite(c)]
    peak_cos = max(win) if win else None

    ent_fin = [e for e in ent if np.isfinite(e)]
    ent_drop = (ent_fin[0] - min(ent_fin)) if ent_fin else None

    return {
        "dtype": s["dtype"], "head": s["head"], "opt": s["optimizer"],
        "wd": s["weight_decay"], "seed": s["seed"],
        "memorize_step": mem, "grok_step": grok, "delay": delay,
        "delay_ratio": s["delay_ratio"],
        "no_mem": mem is None, "no_grok": mem is not None and grok is None,
        "floor": delay is not None and delay <= FLOOR_DELAY,
        "train_fail": s["final_train_acc"] < 0.5,
        "final_test_acc": s["final_test_acc"],
        "final_sat_rate": s["final_sat_rate"],
        "nan_logits": not np.isfinite(s["final_logit_norm"]),
        "sc_onset": sc_onset, "entropy_onset": ent_onset, "peak_nlm_cos": peak_cos,
        "ent_drop": ent_drop,
    }


def load_fine(fine_dir):
    """Fine arm (eval_every=5, probe-free) -> {(dtype,head,opt,wd,seed): {...}}."""
    out = {}
    for path in sorted(glob.glob(os.path.join(fine_dir, "*.jsonl"))):
        with open(path) as f:
            last = None
            for l in f:
                if l.strip():
                    last = l
        try:
            s = json.loads(last)["_summary"]
        except (KeyError, json.JSONDecodeError, TypeError):
            continue
        mem, grok = s["memorize_step"], s["grok_step"]
        out[(s["dtype"], s["head"], s["optimizer"], s["weight_decay"], s["seed"])] = {
            "delay": (grok - mem) if (mem is not None and grok is not None) else None,
            "delay_ratio": s["delay_ratio"],
            "no_grok": grok is None,
            "train_fail": s["final_train_acc"] < 0.5,
        }
    return out


def cell_key(d):
    return (d["dtype"], d["head"], d["opt"], d["wd"])


def agg(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}


def loglog_slope(points):
    """points: list of (wd, delay) per-seed, wd>0, delay>0."""
    pts = [(w, d) for w, d in points if w > 0 and d is not None and d > 0]
    if len({w for w, _ in pts}) < 3:
        return None
    x = np.log10([w for w, _ in pts]); y = np.log10([d for _, d in pts])
    A = np.vstack([x, np.ones_like(x)]).T
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    dof = max(len(x) - 2, 1)
    s2 = (res[0] / dof) if len(res) else 0.0
    cov = s2 * np.linalg.inv(A.T @ A)
    return {"slope": float(coef[0]), "intercept": float(coef[1]),
            "slope_se": float(np.sqrt(cov[0, 0])), "n_pts": len(x),
            "n_lambdas": len({w for w, _ in pts})}


def main():
    os.makedirs(FIG, exist_ok=True)
    runs = [derive(r) for r in load_runs(RES)]
    print(f"loaded {len(runs)} completed runs")

    cells = defaultdict(list)
    for d in runs:
        cells[cell_key(d)].append(d)

    # ---- per-cell table -------------------------------------------------
    table = {}
    for k, ds in sorted(cells.items()):
        dtype, head, opt, wd = k
        table["|".join([dtype, head, opt, f"wd{wd:g}"])] = {
            "n_seeds": len(ds),
            "delay": agg([d["delay"] for d in ds]),
            "delay_ratio": agg([d["delay_ratio"] for d in ds]),
            "n_no_mem": sum(d["no_mem"] for d in ds),
            "n_no_grok": sum(d["no_grok"] for d in ds),
            "n_floor": sum(d["floor"] for d in ds),
            "n_train_fail": sum(d["train_fail"] for d in ds),
            "n_nan_logits": sum(d["nan_logits"] for d in ds),
            "final_sat_rate": agg([d["final_sat_rate"] for d in ds]),
            "peak_nlm_cos": agg([d["peak_nlm_cos"] for d in ds]),
            "sc_onset": agg([d["sc_onset"] for d in ds]),
            "entropy_onset": agg([d["entropy_onset"] for d in ds]),
        }

    # ---- P1: delay–λ log-log slope per dtype (adamw × softmax, λ≥0.01) --
    p1 = {}
    for dtype in ("fp32", "fp64", "bf16"):
        pts = [(d["wd"], d["delay"]) for d in runs
               if d["opt"] == "adamw" and d["head"] == "softmax"
               and d["dtype"] == dtype and d["wd"] >= 0.01 and not d["floor"]]
        p1[dtype] = loglog_slope(pts) or {"status": "PENDING",
                                          "n_lambdas": len({w for w, _ in pts})}

    # ---- P3: λ=0 corner bars (fp32 unless noted) -------------------------
    def cell_delay_ratio(dtype, head, opt, wd):
        ds = cells.get((dtype, head, opt, wd), [])
        return {"delay_ratio": agg([d["delay_ratio"] for d in ds]),
                "delay": agg([d["delay"] for d in ds]),
                "n_no_grok": sum(d["no_grok"] for d in ds),
                "n_train_fail": sum(d["train_fail"] for d in ds),
                "n": len(ds)}

    p3 = {
        "adamw_softmax_fp32": cell_delay_ratio("fp32", "softmax", "adamw", 0.0),
        "adamw_stablemax_fp32": cell_delay_ratio("fp32", "stablemax", "adamw", 0.0),
        "adamw_softmax_fp64": cell_delay_ratio("fp64", "softmax", "adamw", 0.0),
        "muon_softmax_fp32": cell_delay_ratio("fp32", "softmax", "muon", 0.0),
        "muon_stablemax_fp32": cell_delay_ratio("fp32", "stablemax", "muon", 0.0),
        "muon_softmax_fp64": cell_delay_ratio("fp64", "softmax", "muon", 0.0),
    }

    # ---- P2: SC-signature dissociation table -----------------------------
    p2 = {}
    for k, ds in sorted(cells.items()):
        dtype, head, opt, wd = k
        if head != "softmax":
            continue
        p2["|".join([dtype, opt, f"wd{wd:g}"])] = {
            "peak_nlm_cos": agg([d["peak_nlm_cos"] for d in ds]),
            "final_sat_rate": agg([d["final_sat_rate"] for d in ds]),
            "sc_onset": agg([d["sc_onset"] for d in ds]),
            "delay": agg([d["delay"] for d in ds]),
            "n_no_grok": sum(d["no_grok"] for d in ds),
        }

    # ---- P4: entropy-collapse onset vs numerics repair (adamw, λ=1) ------
    p4 = {}
    for label, key in [("fp32_softmax", ("fp32", "softmax", "adamw", 1.0)),
                       ("fp64_softmax", ("fp64", "softmax", "adamw", 1.0)),
                       ("fp32_stablemax", ("fp32", "stablemax", "adamw", 1.0)),
                       ("fp64_stablemax", ("fp64", "stablemax", "adamw", 1.0)),
                       ("bf16_softmax", ("bf16", "softmax", "adamw", 1.0))]:
        ds = cells.get(key, [])
        if ds:
            p4[label] = {"entropy_onset": agg([d["entropy_onset"] for d in ds]),
                         "delay": agg([d["delay"] for d in ds]), "n": len(ds)}

    # ---- fine-arm merge (eval_every=5, probe-free; 001 Result 7 protocol) ----
    fine = load_fine(FINE)
    print(f"fine arm: {len(fine)} runs loaded")

    # P1 de-floored: grid points at λ∈{0.01,0.1} + fine-arm λ=1 where measured
    # (grid λ=1 falls back in when no fine cell exists, e.g. bf16).
    p1_defloored = {}
    for dtype in ("fp32", "fp64", "bf16"):
        pts = [(d["wd"], d["delay"]) for d in runs
               if d["opt"] == "adamw" and d["head"] == "softmax"
               and d["dtype"] == dtype and d["wd"] in (0.01, 0.1) and not d["floor"]]
        for seed in range(3):
            fr = fine.get((dtype, "softmax", "adamw", 1.0, seed))
            if fr and fr["delay"]:
                pts.append((1.0, fr["delay"]))
        if not any(w == 1.0 for w, _ in pts):  # no fine coverage -> grid fallback
            pts += [(d["wd"], d["delay"]) for d in runs
                    if d["opt"] == "adamw" and d["head"] == "softmax"
                    and d["dtype"] == dtype and d["wd"] == 1.0 and not d["floor"]]
        p1_defloored[dtype] = loglog_slope(pts) or {"status": "PENDING"}

    # P3 fine readouts: the floor-rescued quantitative corner
    p3_fine = {}
    for (dtype, head, opt, wd, seed), fr in sorted(fine.items()):
        key = f"{dtype}|{head}|{opt}|wd{wd:g}"
        p3_fine.setdefault(key, {"ratios": [], "n_no_grok": 0, "n_train_fail": 0})
        if fr["delay_ratio"] is not None:
            p3_fine[key]["ratios"].append(round(fr["delay_ratio"], 3))
        p3_fine[key]["n_no_grok"] += fr["no_grok"]
        p3_fine[key]["n_train_fail"] += fr["train_fail"]

    # P4 absence statement: entropy never collapses anywhere (incl. 30k cells)
    drops = [(d["ent_drop"], f"{d['dtype']}|{d['head']}|{d['opt']}|wd{d['wd']:g}|s{d['seed']}")
             for d in runs if d["ent_drop"] is not None]
    max_drop, max_drop_cell = max(drops) if drops else (None, None)
    p4_absence = {
        "n_runs_with_entropy": len(drops),
        "max_entropy_drop_nats": round(max_drop, 4) if max_drop is not None else None,
        "max_drop_cell": max_drop_cell,
        "collapse_threshold_nats": 0.3,
        "n_runs_crossing_threshold": sum(1 for v, _ in drops if v > 0.3),
    }

    # failure census (the StableMax fragility boundary)
    census = {k: {"n_train_fail": c["n_train_fail"], "n_nan": c["n_nan_logits"],
                  "n_seeds": c["n_seeds"]}
              for k, c in table.items() if c["n_train_fail"] or c["n_nan_logits"]}

    verdicts = {"n_runs": len(runs), "p1_slope_by_dtype": p1,
                "p1_slope_defloored": p1_defloored, "p2_sc_signature": p2,
                "p3_lambda0_corner": p3, "p3_fine_arm": p3_fine,
                "p4_entropy_onset": p4, "p4_entropy_absence": p4_absence,
                "failure_census": census, "cells": table}
    out = os.path.join(FIG, "numerics_verdicts.json")
    with open(out, "w") as f:
        json.dump(verdicts, f, indent=1, default=str)
    print(f"wrote {out}")

    # ---- figure ----------------------------------------------------------
    # Publication layout: 3 panels (the P4 entropy-onset panel is dropped — it was
    # empty/uninformative). Colourblind-safe; rendered at figure* (2-column) width.
    import sys as _sys
    import shutil as _shutil
    _sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import figstyle
    figstyle.apply()
    DC = {"fp32": figstyle.CB["blue"], "fp64": figstyle.CB["orange"],
          "bf16": figstyle.CB["green"]}
    fig, axes = plt.subplots(1, 3, figsize=(figstyle.WIDTH_IN["col2_full"], 2.7))

    ax = axes[0]
    for dtype in ("fp32", "fp64", "bf16"):
        pts = [(d["wd"], d["delay"]) for d in runs
               if d["opt"] == "adamw" and d["head"] == "softmax"
               and d["dtype"] == dtype and d["wd"] >= 0.01 and d["delay"]]
        if pts:
            ax.scatter(*zip(*pts), c=DC[dtype], label=dtype, alpha=0.75)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("$\\lambda$ (weight decay)"); ax.set_ylabel("delay (steps)")
    ax.set_title("(a) delay vs $\\lambda$"); ax.legend()

    ax = axes[1]
    labels, means, errs, fails = [], [], [], []
    for lab, v in p3.items():
        dr = v["delay_ratio"]
        labels.append(lab.replace("_", "\n"))
        means.append(dr["mean"] if dr else 0)
        errs.append(dr["std"] if dr else 0)
        fails.append(v["n_no_grok"] + v["n_train_fail"])
    ax.bar(range(len(labels)), means, yerr=errs, color=figstyle.CB["purple"], alpha=0.85)
    for i, nf in enumerate(fails):
        if nf:
            ax.text(i, 0.5, f"{nf} fail/cens", ha="center", rotation=90, fontsize=7)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("delay ratio $T_{\\mathrm{grok}}/T_{\\mathrm{mem}}$")
    ax.set_title("(b) $\\lambda=0$ corner")

    ax = axes[2]
    for d in runs:
        if d["opt"] == "adamw" and d["head"] == "softmax" and d["wd"] == 0.0:
            ax.scatter(d["peak_nlm_cos"], d["delay"] or 3e4, c=DC[d["dtype"]],
                       marker="o", alpha=0.75)
        if d["opt"] == "muon" and d["head"] == "softmax" and d["wd"] == 0.0:
            ax.scatter(d["peak_nlm_cos"], d["delay"] or 3e4, c="k", marker="x")
    ax.set_yscale("log"); ax.set_xlabel("peak grad–NLM cosine")
    ax.set_ylabel("delay (steps; 3e4=censored)")
    ax.set_title("(c) NLM alignment ($\\times$=Muon)")

    fig.tight_layout()
    fp = os.path.join(FIG, "fig_numerics.png")
    fig.savefig(fp)
    _shutil.copy(fp, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "..", "..", "papers", "figs", "B_numerics.png"))
    print(f"wrote {fp} + copied to papers/figs/B_numerics.png")

    # ---- console verdict sketch ------------------------------------------
    print("\n=== P3 λ=0 corner (delay ratio) ===")
    for lab, v in p3.items():
        dr = v["delay_ratio"]
        print(f"  {lab:24s} {dr['mean']:8.1f}±{dr['std']:.1f} (n={dr['n']})" if dr
              else f"  {lab:24s} all censored/failed ({v['n']} runs,"
                   f" {v['n_train_fail']} train-fail)")
    print("\n=== P1 slopes (grid-only, floor-excluded | de-floored w/ fine λ=1) ===")
    for dt in ("fp32", "fp64", "bf16"):
        a, b = p1.get(dt, {}), p1_defloored.get(dt, {})
        fa = (f"{a['slope']:.3f}±{a['slope_se']:.3f} ({a['n_pts']}pts)"
              if "slope" in a else "PENDING")
        fb = (f"{b['slope']:.3f}±{b['slope_se']:.3f} ({b['n_pts']}pts)"
              if "slope" in b else "PENDING")
        print(f"  {dt}: {fa}  |  {fb}")

    print("\n=== P3 fine arm (eval=5, probe-free; delay ratios per seed) ===")
    for k, v in p3_fine.items():
        extra = (f"  [{v['n_no_grok']} no-grok/{v['n_train_fail']} fail]"
                 if v["n_no_grok"] or v["n_train_fail"] else "")
        print(f"  {k:32s} {v['ratios']}{extra}")

    print(f"\n=== P4 absence === max entropy drop {p4_absence['max_entropy_drop_nats']}"
          f" nats ({p4_absence['max_drop_cell']});"
          f" {p4_absence['n_runs_crossing_threshold']}/{p4_absence['n_runs_with_entropy']}"
          f" runs cross the 0.3-nat collapse threshold")
    print(f"=== failure census === {len(census)} cells with failures"
          f" (bf16|stablemax|*: total)")


if __name__ == "__main__":
    main()
