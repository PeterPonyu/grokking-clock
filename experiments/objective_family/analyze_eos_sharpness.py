"""Analyze the 018 EoS-2/eta sharpness arm (Bundle-B optional).

Reads results/objective_eos/*.jsonl (run_eos_sharpness.py). Per (optimizer, head):
aggregates across seeds the grok step, final test acc, sharpness-at-grok,
sharpness_max, and the seed-mean sharpness trajectory. Then reports the two readouts
the charter cares about:

  (1) CROSS-OBJECTIVE SHIFT under AdamW: does the sharpness signature
      (sharpness_at_grok / sharpness_max) move across {softmax, mse, stablemax}?
  (2) Does Muon FLATTEN that cross-objective spread (paralleling 018's clock result
      "the objective reparameterizes the clock under AdamW; Muon erases it")?

HONEST scope: 2/eta is a plain-GD bound; under AdamW the adaptive-EoS constant
differs, so we report sharpness in absolute units + the ratio to 2/eta (expected ≪1
under AdamW), NOT a 2/eta-law verdict. The claim is the cross-objective SHIFT.

Writes results/figures-018/eos_sharpness_verdict.json. Read-only on data.
"""
from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "experiments", "results")
DIR = os.path.join(RES, "objective_eos")
FIG = os.path.join(RES, "figures-018")
OBJS = ["softmax", "mse", "stablemax"]
OPTS = ["adamw", "muon"]


def load(path):
    meta = summ = None
    hist = []
    with open(path) as f:
        for line in f:
            o = json.loads(line)
            if "_meta" in o:
                meta = o["_meta"]
            elif o.get("_summary"):
                summ = o
            else:
                hist.append(o)
    return meta, summ, hist


def spread(vals):
    """max-min and CV across objective means (the cross-objective shift size)."""
    v = [x for x in vals if x is not None]
    if len(v) < 2:
        return None
    return {"min": float(min(v)), "max": float(max(v)),
            "range": float(max(v) - min(v)),
            "cv": float(np.std(v) / (np.mean(v) + 1e-12))}


def main():
    cells = defaultdict(dict)   # (opt,obj) -> seed -> summary
    for p in sorted(glob.glob(os.path.join(DIR, "*.jsonl"))):
        meta, summ, hist = load(p)
        if not summ:
            continue
        cells[(summ["optimizer"], summ["head"])][summ["seed"]] = (summ, hist)

    out = {"by_cell": {}, "cross_objective_shift": {}, "note": (
        "2/eta is a GD bound; under AdamW observed sharpness <<2/lr (adaptive EoS), "
        "so the readout is the cross-objective sharpness SHIFT, not a 2/eta law.")}
    agg = {opt: {} for opt in OPTS}
    print(f"{'opt':6s} {'obj':9s}  n  grok    test   sharp@grok  sharp_max  2/eta   ratio_max")
    for opt in OPTS:
        for obj in OBJS:
            cell = cells.get((opt, obj), {})
            if not cell:
                continue
            groks = [s["grok_step"] for s, _ in cell.values() if s["grok_step"] is not None]
            tests = [s["final_test_acc"] for s, _ in cell.values()]
            s_at = [s["sharpness_at_grok"] for s, _ in cell.values() if s["sharpness_at_grok"]]
            s_max = [s["sharpness_max"] for s, _ in cell.values()]
            toe = [s["two_over_eta_ref"] for s, _ in cell.values()][0]
            rec = {
                "n": len(cell),
                "grok_step_med": float(np.median(groks)) if groks else None,
                "grok_rate": sum(1 for s, _ in cell.values()
                                 if s["grok_step"] is not None) / len(cell),
                "final_test_med": float(np.median(tests)),
                "sharp_at_grok_med": float(np.median(s_at)) if s_at else None,
                "sharp_max_med": float(np.median(s_max)),
                "two_over_eta": float(toe),
                "ratio_max_to_2eta_med": float(np.median(s_max) / toe),
            }
            out["by_cell"][f"{opt}_{obj}"] = rec
            agg[opt][obj] = rec
            print(f"{opt:6s} {obj:9s} {rec['n']:2d}  "
                  f"{str(rec['grok_step_med']):6s}  {rec['final_test_med']:.3f}  "
                  f"{str(round(rec['sharp_at_grok_med'],3)) if rec['sharp_at_grok_med'] else 'NA':>9s}  "
                  f"{rec['sharp_max_med']:8.2f}  {rec['two_over_eta']:6.0f}  "
                  f"{rec['ratio_max_to_2eta_med']:.4f}")

    # cross-objective shift per optimizer (the chartered quantity)
    for opt in OPTS:
        a = agg[opt]
        if len(a) < 2:
            continue
        out["cross_objective_shift"][opt] = {
            "sharp_at_grok": spread([a[o]["sharp_at_grok_med"] for o in a]),
            "sharp_max": spread([a[o]["sharp_max_med"] for o in a]),
            "grok_step": spread([a[o]["grok_step_med"] for o in a]),
        }

    # verdict: does AdamW show a cross-objective sharpness shift, and does Muon flatten it?
    aw = out["cross_objective_shift"].get("adamw", {}).get("sharp_max")
    mu = out["cross_objective_shift"].get("muon", {}).get("sharp_max")
    if aw and mu:
        out["verdict"] = {
            "adamw_sharp_max_range": aw["range"], "adamw_cv": aw["cv"],
            "muon_sharp_max_range": mu["range"], "muon_cv": mu["cv"],
            "muon_flattens_shift": bool(mu["cv"] < aw["cv"]),
        }
        print(f"\nCROSS-OBJECTIVE sharp_max spread:  adamw CV={aw['cv']:.3f} (range {aw['range']:.1f})  "
              f"muon CV={mu['cv']:.3f} (range {mu['range']:.1f})  "
              f"-> Muon {'FLATTENS' if mu['cv'] < aw['cv'] else 'does NOT flatten'} the objective shift")

    os.makedirs(FIG, exist_ok=True)
    with open(os.path.join(FIG, "eos_sharpness_verdict.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {os.path.join(FIG, 'eos_sharpness_verdict.json')}")


if __name__ == "__main__":
    main()
