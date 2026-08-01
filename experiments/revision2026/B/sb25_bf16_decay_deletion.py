#!/usr/bin/env python3
"""S-B analysis: bf16 weight-decay deletion in real FineWeb pretraining (sb25).

Raw: experiments/revision2026/stier-AB/stier_sb25/*.jsonl
30 runs: 29,999,360-param byte-level LM (vocab 256, seq 256), FineWeb stream
shard, 0.35B tokens (21,363 steps), AdamW lr=1e-3, arms {bf16pure, bf16master}
x lambda {0.03, 0.1, 0.3, 1, 3} x 3 seeds. Decay applied as a separate
elementwise op p.mul_(1 - lr*lambda) in the PARAM dtype with
AdamW(weight_decay=0) -- the Prop 1 mechanism path (run_stier_ab.py).
Prediction: with lr=1e-3 the rounding threshold is lambda* = 2^-9/lr ~ 1.95,
so pure-bf16 deletes decay entirely for lambda <= 1 and applies it for
lambda = 3; fp32-master applies it everywhere.

Outputs sb25_bf16_decay_deletion.{json,md} next to this script.
"""
import json
import statistics
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "stier-AB" / "stier_sb25"
OUT = Path(__file__).resolve().parent
ARMS = ["bf16pure", "bf16master"]
LAMS = [("0p03", 0.03), ("0p1", 0.1), ("0p3", 0.3), ("1", 1.0), ("3", 3.0)]
SEEDS = [0, 1, 2]


def load(arm, ltag, seed):
    fp = RAW / f"sb25_{arm}_lam{ltag}_s{seed}.jsonl"
    meta, recs, summ = None, [], None
    with open(fp) as fh:
        for line in fh:
            d = json.loads(line)
            if "_meta" in d:
                meta = d["_meta"]
            elif "_summary" in d:
                summ = d["_summary"]
            else:
                recs.append(d)
    return meta, recs, summ


def med(xs):
    return statistics.median(xs)


def main():
    cells = {}
    sanity = []
    for arm in ARMS:
        for ltag, lam in LAMS:
            per_seed = []
            for s in SEEDS:
                meta, recs, summ = load(arm, ltag, s)
                # sanity: mechanism path fields
                assert meta["weight_decay"] == 0.0, (arm, lam, s)
                assert abs(meta["lam"] - lam) < 1e-12, (arm, lam, s)
                assert meta["lr"] == 1e-3 and meta["amp_bf16"] is False
                assert "2^-9/lr" in meta["lr_probe_note"]
                assert summ["tokens_seen"] >= meta["budget_tokens"]
                zf = [r["zero_decay_frac_mean"] for r in recs
                      if r["zero_decay_frac_mean"] is not None]
                per_seed.append({
                    "seed": s,
                    "zero_frac_final": summ["final_zero_decay_frac"],
                    "zero_frac_traj_median": med(zf),
                    "zero_frac_traj_min": min(zf),
                    "zero_frac_traj_max": max(zf),
                    "final_wn_hidden": summ["final_wn_hidden"],
                    "final_wn_total": recs[-1]["wn_total"],
                    "final_val_loss": summ["final_val_loss"],
                    "final_train_loss": summ["final_train_loss"],
                    "steps": summ["steps"],
                })
            cells[f"{arm}_lam{ltag}"] = {
                "arm": arm, "lam": lam,
                "zero_frac_final_median": med([p["zero_frac_final"] for p in per_seed]),
                "zero_frac_final_per_seed": [p["zero_frac_final"] for p in per_seed],
                "zero_frac_traj_median_of_medians": med([p["zero_frac_traj_median"] for p in per_seed]),
                "zero_frac_traj_range": [min(p["zero_frac_traj_min"] for p in per_seed),
                                         max(p["zero_frac_traj_max"] for p in per_seed)],
                "final_wn_hidden_median": med([p["final_wn_hidden"] for p in per_seed]),
                "final_wn_hidden_per_seed": [p["final_wn_hidden"] for p in per_seed],
                "final_val_loss_median": med([p["final_val_loss"] for p in per_seed]),
                "final_val_loss_per_seed": [p["final_val_loss"] for p in per_seed],
                "per_seed": per_seed,
            }
    sanity.append("meta: weight_decay=0.0 + lam field + lr=1e-3 + amp_bf16=False "
                  "+ lambda* note verified in all 30 runs; decay is the separate "
                  "elementwise-op path (run_stier_ab.py DecayInParamDtype)")

    # cross-arm comparisons per lambda
    comp = {}
    for ltag, lam in LAMS:
        p = cells[f"bf16pure_lam{ltag}"]
        m = cells[f"bf16master_lam{ltag}"]
        comp[ltag] = {
            "lam": lam,
            "zero_frac_pure_median": p["zero_frac_final_median"],
            "zero_frac_master_median": m["zero_frac_final_median"],
            "wn_hidden_ratio_pure_over_master":
                p["final_wn_hidden_median"] / m["final_wn_hidden_median"],
            "val_loss_pure_median": p["final_val_loss_median"],
            "val_loss_master_median": m["final_val_loss_median"],
            "val_loss_diff_pure_minus_master":
                p["final_val_loss_median"] - m["final_val_loss_median"],
            "val_seed_ranges": {
                "pure": [min(p["final_val_loss_per_seed"]), max(p["final_val_loss_per_seed"])],
                "master": [min(m["final_val_loss_per_seed"]), max(m["final_val_loss_per_seed"])],
            },
        }

    # no-decay collapse check: pure-bf16 lambda<=1 cells should be one
    # no-decay trajectory per seed (up to GPU kernel nondeterminism)
    sub = ["0p03", "0p1", "0p3", "1"]
    collapse = {"per_seed": []}
    for s in SEEDS:
        vals = [cells[f"bf16pure_lam{t}"]["per_seed"][s]["final_val_loss"] for t in sub]
        wns = [cells[f"bf16pure_lam{t}"]["per_seed"][s]["final_wn_hidden"] for t in sub]
        collapse["per_seed"].append({
            "seed": s,
            "final_val_range_across_lam<=1": max(vals) - min(vals),
            "final_wn_hidden_rel_range": (max(wns) - min(wns)) / min(wns),
        })
    collapse["max_val_range"] = max(p["final_val_range_across_lam<=1"]
                                    for p in collapse["per_seed"])
    collapse["max_wn_rel_range"] = max(p["final_wn_hidden_rel_range"]
                                       for p in collapse["per_seed"])
    collapse["cross_seed_val_spread_lam0p03"] = (
        max(cells["bf16pure_lam0p03"]["final_val_loss_per_seed"])
        - min(cells["bf16pure_lam0p03"]["final_val_loss_per_seed"]))
    collapse["note"] = ("eval tracks NOT byte-identical across lambda "
                        "(GPU kernel nondeterminism, cf. p=251 audit); "
                        "collapse is statistical, per-seed")

    out = {"cells": cells, "per_lambda_comparison": comp,
           "pure_lam_le1_collapse": collapse, "sanity": sanity,
           "n_runs": len(ARMS) * len(LAMS) * len(SEEDS)}
    (OUT / "sb25_bf16_decay_deletion.json").write_text(json.dumps(out, indent=1))

    lines = ["# S-B: bf16 decay deletion on FineWeb (sb25, 30 runs)", "",
             "| lam | zero-frac pure (med, per-seed) | zero-frac master (med) | "
             "wn_hidden pure/master | val pure (med) | val master (med) | dval |",
             "|---|---|---|---|---|---|---|"]
    for ltag, lam in LAMS:
        c = comp[ltag]
        pcell = cells[f"bf16pure_lam{ltag}"]
        lines.append(
            f"| {lam:g} | {c['zero_frac_pure_median']:.4f} "
            f"({', '.join(f'{v:.4f}' for v in pcell['zero_frac_final_per_seed'])}) | "
            f"{c['zero_frac_master_median']:.6f} | "
            f"{c['wn_hidden_ratio_pure_over_master']:.3f} | "
            f"{c['val_loss_pure_median']:.4f} | {c['val_loss_master_median']:.4f} | "
            f"{c['val_loss_diff_pure_minus_master']:+.4f} |")
    lines += ["", "Trajectory zero-frac ranges (pure): "]
    for ltag, lam in LAMS:
        r = cells[f"bf16pure_lam{ltag}"]["zero_frac_traj_range"]
        lines.append(f"- lam={lam:g}: [{r[0]:.4f}, {r[1]:.4f}]")
    lines += ["", f"Pure lam<=1 collapse: max per-seed final-val range across "
              f"lam {{0.03..1}} = {collapse['max_val_range']:.4f} nats "
              f"(cross-seed spread at lam=0.03: "
              f"{collapse['cross_seed_val_spread_lam0p03']:.4f}); max hidden-norm "
              f"rel. range = {collapse['max_wn_rel_range']:.4%}. {collapse['note']}.",
              "", "Sanity: " + sanity[0]]
    (OUT / "sb25_bf16_decay_deletion.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
