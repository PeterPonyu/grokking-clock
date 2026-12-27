#!/usr/bin/env python3
"""Analyze B-G2 JSONL cells.

Reports per precision path and fused setting: completed-cell counts, grokking
rates, final norms, isolated decay zero-fraction, and delay-vs-log10(lambda)
slope. Missing grokking is retained as right-censored rather than converted to a
fake step.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


LAMBDAS = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0)
PATHS = ("fp32_baseline", "pure_bf16", "bf16_master", "stochastic_bf16")


def load_runs(root):
    rows = []
    for path in sorted(Path(root).glob("bg2_*.jsonl")):
        meta = None
        summary = None
        with path.open() as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if "_meta" in rec:
                    meta = rec["_meta"]
                elif "_summary" in rec:
                    summary = rec["_summary"]
        if meta is not None and summary is not None:
            rows.append({"file": path.name, "meta": meta, "summary": summary})
    return rows


def validate_grid(rows, root, require_complete=True):
    man_path = Path(root) / "MANIFEST.json"
    if not man_path.exists():
        if require_complete:
            raise ValueError(f"missing {man_path}")
        return {"complete": False, "missing": [], "extra": [], "duplicates": []}
    manifest = json.loads(man_path.read_text())
    expected = {(r["precision_path"], bool(r["fused"]), float(r["lam"]), int(r["seed"]))
                for r in manifest.get("runs", [])}
    seen = []
    for row in rows:
        m = row["meta"]
        seen.append((m["precision_path"], bool(m["fused"]), float(m["lam"]), int(m["seed"])))
    duplicates = sorted({k for k in seen if seen.count(k) > 1})
    actual = set(seen)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    complete = not missing and not extra and not duplicates and len(rows) == len(expected)
    if require_complete and not complete:
        raise ValueError(f"incomplete BG2 grid: missing={len(missing)} extra={len(extra)} duplicates={len(duplicates)}")
    return {"complete": complete, "missing": missing, "extra": extra,
            "duplicates": duplicates, "expected_n": len(expected)}


def _slope(xs, ys):
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None and math.isfinite(y)]
    if len(pairs) < 2:
        return None
    mx = sum(x for x, _ in pairs) / len(pairs)
    my = sum(y for _, y in pairs) / len(pairs)
    den = sum((x - mx) ** 2 for x, _ in pairs)
    return sum((x - mx) * (y - my) for x, y in pairs) / den if den else None


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        m, s = row["meta"], row["summary"]
        key = (m["precision_path"], bool(m["fused"]))
        groups[key].append((m, s))
    out = []
    for (path, fused), cells in sorted(groups.items()):
        by_lam = defaultdict(list)
        for m, s in cells:
            by_lam[float(m["lam"])].append(s)
        points = []
        for lam in sorted(by_lam):
            ss = by_lam[lam]
            grok = [s["grok_step"] for s in ss if s.get("grok_step") is not None]
            zf = [s["final_zero_decay_frac"] for s in ss if s.get("final_zero_decay_frac") is not None]
            wn = [s["final_wn_total"] for s in ss if s.get("final_wn_total") is not None]
            points.append({"lam": lam, "n": len(ss), "grok_n": len(grok),
                           "grok_rate": len(grok) / len(ss),
                           "grok_median": sorted(grok)[len(grok) // 2] if grok else None,
                           "grok_mean": sum(grok) / len(grok) if grok else None,
                           "zero_decay_frac_mean": sum(zf) / len(zf) if zf else None,
                           "final_wn_total_mean": sum(wn) / len(wn) if wn else None})
        slope_points = [(math.log10(p["lam"]), p["grok_median"])
                        for p in points if p["lam"] > 0 and p["grok_median"] is not None]
        n_censored = sum(p["n"] - p["grok_n"] for p in points)
        slope = None if n_censored else _slope(
            [x for x, _ in slope_points], [y for _, y in slope_points])
        out.append({"precision_path": path, "fused": fused, "n_cells": len(cells),
                    "n_grok": sum(p["grok_n"] for p in points),
                    "n_no_grok": n_censored,
                    "delay_slope_steps_per_log10_lambda": slope,
                    "slope_status": "withheld_due_to_right_censoring" if n_censored else "complete_case_uncensored",
                    "by_lambda": points})
    return {"n_rows": len(rows), "groups": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="diagnostic only: report a partial grid instead of exiting nonzero")
    args = ap.parse_args()
    rows = load_runs(args.root)
    grid = validate_grid(rows, args.root, require_complete=not args.allow_incomplete)
    report = summarize(rows)
    report["grid_validation"] = grid
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"BG2 rows={report['n_rows']} groups={len(report['groups'])}")
        for g in report["groups"]:
            print(f"{g['precision_path']:16s} fused={str(g['fused']):5s} "
                  f"n={g['n_cells']:2d} grok={g['n_grok']:2d} "
                  f"no_grok={g['n_no_grok']:2d} slope={g['delay_slope_steps_per_log10_lambda']}")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
