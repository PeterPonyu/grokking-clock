#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "eos_tiny"))
from train import Config, run  # noqa:E402

OUT = ROOT / "experiments/results/ultragoal_20260619_fullattack/b_eos_neighbors"


def archive_incomplete(p: Path, reason: str) -> None:
    target = p.with_name(f"{p.name}.{reason}.{int(time.time())}")
    p.rename(target)
    print(f"archived incomplete evidence {p} -> {target}", flush=True)


def done(p: Path):
    if not p.exists():
        return None
    last = ""
    for line in p.read_text().splitlines():
        if line.strip():
            last = line
    if not last:
        archive_incomplete(p, "empty")
        return None
    try:
        obj = json.loads(last)
    except json.JSONDecodeError:
        archive_incomplete(p, "corrupt")
        return None
    summary = obj.get("_summary")
    if summary is None:
        archive_incomplete(p, "partial")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lrs", type=float, nargs="+", default=[0.012, 0.075, 0.1])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(6)))
    ap.add_argument("--losses", nargs="+", default=["ce", "mse"])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--eval-every", type=int, default=50)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    summaries = []
    cells = [(lr, loss, seed) for lr in a.lrs for loss in a.losses for seed in a.seeds]
    for i, (lr, loss, seed) in enumerate(cells, 1):
        p = OUT / f"lr{lr}_{loss}_k3_temp1.0_L2_s{seed}.jsonl"
        s = done(p)
        if s is not None:
            print(f"[{i}/{len(cells)}] skip {p.name}", flush=True)
            summaries.append(s)
            continue
        cfg = Config(
            lr=lr,
            loss_type=loss,
            k=3,
            attn_temp=1.0,
            n_layers=2,
            seed=seed,
            steps=a.steps,
            eval_every=a.eval_every,
        )
        print(f"[{i}/{len(cells)}] run {p.name}", flush=True)
        s, _ = run(cfg, out_path=str(p))
        summaries.append(s)
        print(
            json.dumps(
                {
                    "lr": lr,
                    "loss": loss,
                    "seed": seed,
                    "final_ratio": s.get("final_ratio"),
                    "max_lambda_max": s.get("max_lambda_max"),
                    "threshold": s.get("eos_threshold"),
                    "test_acc": s.get("final_test_acc"),
                }
            ),
            flush=True,
        )
    (OUT / "summaries.json").write_text(
        json.dumps(summaries, indent=2, allow_nan=True) + "\n"
    )
    print(
        json.dumps(
            {"status": "done", "out": str(OUT.relative_to(ROOT)), "n": len(summaries)},
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
