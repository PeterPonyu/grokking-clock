#!/usr/bin/env python3
"""B-G2 -- bf16 decay reality probe.

This arm separates four parameter/update paths on the mod-add p=97 testbed:
fp32 baseline, pure bf16, bf16 compute with fp32 master weights, and bf16
parameters with stochastic rounding for decoupled decay. The fused/unfused
AdamW switch is crossed with every path. Standard paths execute weight decay
inside the selected AdamW kernel and log a read-only isolated representability
probe. The stochastic path uses AdamW(weight_decay=0) and applies stochastic-
rounded decay externally because PyTorch exposes no such kernel mode.

Grid: 4 precision paths x 2 fused settings x 6 lambdas x 5 seeds = 240 cells.
Every cell is resumable and writes a JSONL tail ``_summary`` sentinel.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
THIS = EXP / "grok_numerics"
for p in (THIS, EXP):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _early_gpu_pin(argv):
    for i, arg in enumerate(argv):
        if arg == "--gpu" and i + 1 < len(argv):
            os.environ["CUDA_VISIBLE_DEVICES"] = argv[i + 1]
        elif arg.startswith("--gpu="):
            os.environ["CUDA_VISIBLE_DEVICES"] = arg.split("=", 1)[1]


_early_gpu_pin(sys.argv)

import torch  # noqa: E402
import train_numerics as TN  # noqa: E402
from heads import make_head  # noqa: E402
from runner_utils import add_shard_args, shard_cells, validate_shard_args  # noqa: E402

OUT = EXP / "revision2026" / "gpu2026" / "bg2"
PATHS = ("fp32_baseline", "pure_bf16", "bf16_master", "stochastic_bf16")
FUSED = (False, True)
LAMBDAS = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0)
SEEDS = tuple(range(5))
STEPS = 30_000
EVAL_EVERY = 100
LR = 1e-3


@dataclass(frozen=True)
class Cell:
    precision_path: str
    fused: bool
    lam: float
    seed: int


def _tag(x: float) -> str:
    return f"{x:g}".replace(".", "p")


def make_cells():
    return [Cell(path, fused, lam, seed)
            for path in PATHS for fused in FUSED
            for lam in LAMBDAS for seed in SEEDS]


def cell_name(c: Cell) -> str:
    return f"bg2_{c.precision_path}_{'fused' if c.fused else 'unfused'}_lam{_tag(c.lam)}_s{c.seed}"


def cell_path(c: Cell, out_dir=OUT) -> Path:
    return Path(out_dir) / f"{cell_name(c)}.jsonl"


def already_done(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        with path.open("rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 8192))
            return b'"_summary"' in fh.read()
    except OSError:
        return False


def _bf16_neighbors(x: torch.Tensor):
    """Return lower/upper bf16 grid points surrounding float32 x."""
    xb = x.to(torch.bfloat16)
    lo = xb.to(torch.float32)
    # round-to-nearest can choose the upper point; step down in that case.
    lo_b = torch.where(lo > x, torch.nextafter(xb, torch.tensor(float("-inf"), device=x.device, dtype=torch.bfloat16)), xb)
    lo = lo_b.to(torch.float32)
    hi = torch.nextafter(lo_b, torch.tensor(float("inf"), device=x.device, dtype=torch.bfloat16)).to(torch.float32)
    return lo, hi


def stochastic_bf16(x: torch.Tensor, generator=None) -> torch.Tensor:
    """Stochastically round float x to the adjacent bfloat16 grid points."""
    x = x.float()
    lo, hi = _bf16_neighbors(x)
    span = hi - lo
    prob = torch.where(span > 0, (x - lo) / span, torch.zeros_like(x))
    if generator is None:
        u = torch.rand(x.shape, device=x.device)
    else:
        u = torch.rand(x.shape, device=x.device, generator=generator)
    return torch.where(u < prob, hi, lo).to(torch.bfloat16)


def stochastic_rounding_check(n=20_000, seed=123):
    """Check a quarter-way value rounds up at approximately 25 percent."""
    torch.manual_seed(seed)
    base = torch.tensor(1.0, dtype=torch.float32)
    lo = base.to(torch.bfloat16)
    hi = torch.nextafter(lo, torch.tensor(float("inf"), dtype=torch.bfloat16))
    x = lo.float() + 0.25 * (hi.float() - lo.float())
    vals = stochastic_bf16(x.expand(n))
    frac = float((vals == hi).float().mean())
    assert 0.22 <= frac <= 0.28, f"stochastic rounding fraction {frac:.4f} outside [0.22,0.28]"
    return frac


@torch.no_grad()
def probe_decay_zero_fraction(params, lr, lam):
    """Read-only isolated probe of decay representability in parameter dtype."""
    changed = total = 0
    mult = 1.0 - lr * lam
    for p in params:
        before = p.detach()
        after = (before * mult).to(before.dtype)
        nz = before != 0
        changed += int(((after != before) & nz).sum())
        total += int(nz.sum())
    return 1.0 - changed / max(1, total)


@torch.no_grad()
def apply_stochastic_decay(params, lr, lam, generator=None):
    """Apply stochastic-rounded decoupled decay and return its zero fraction."""
    changed = total = 0
    mult = 1.0 - lr * lam
    for p in params:
        before = p.detach().clone()
        p.copy_(stochastic_bf16(p.float() * mult, generator=generator))
        nz = before != 0
        changed += int(((p != before) & nz).sum())
        total += int(nz.sum())
    return 1.0 - changed / max(1, total)


def _optimizer(params, fused, weight_decay):
    kw = dict(lr=LR, betas=(0.9, 0.98), weight_decay=weight_decay)
    try:
        return torch.optim.AdamW(params, fused=fused, **kw)
    except (TypeError, RuntimeError) as exc:
        if fused:
            raise RuntimeError("fused AdamW requested but unavailable on this device") from exc
        return torch.optim.AdamW(params, **kw)


def _cfg(seed, lam, device):
    return TN.Config(op="add", p=97, d_model=128, n_layers=2,
                     optimizer="adamw", lr=LR, weight_decay=0.0,
                     train_frac=0.4, seed=seed, steps=STEPS,
                     eval_every=EVAL_EVERY, dtype="fp32", probes=False,
                     device=device)


def run_cell(c: Cell, out_path=None, steps=STEPS, eval_every=EVAL_EVERY,
             device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(c.seed)
    cfg = _cfg(c.seed, c.lam, device)
    cfg = TN.Config(**{**asdict(cfg), "steps": steps, "eval_every": eval_every})
    X, Y = TN.make_modular_dataset(cfg.p, cfg.op, device=device)
    (Xtr, Ytr), (Xte, Yte) = TN.train_test_split(X, Y, cfg.train_frac, seed=c.seed)
    head = make_head("softmax")
    master = compute = None
    cpu_bf16_fallback = device == "cpu" and c.precision_path in ("pure_bf16", "bf16_master", "stochastic_bf16")
    effective_path = "fp32_baseline" if c.precision_path in ("pure_bf16", "stochastic_bf16") and cpu_bf16_fallback else c.precision_path
    if effective_path == "fp32_baseline":
        model = TN.build_model(cfg, cfg.p + 1, device, torch.float32)
        opt_params = list(model.parameters())
        decay_params = opt_params
    elif effective_path == "bf16_master":
        master = TN.build_model(cfg, cfg.p + 1, device, torch.float32)
        compute_dtype = torch.float32 if cpu_bf16_fallback else torch.bfloat16
        compute = TN.build_model(cfg, cfg.p + 1, device, compute_dtype)
        with torch.no_grad():
            for pc, pm in zip(compute.parameters(), master.parameters()):
                pc.copy_(pm.to(compute_dtype))
        model = compute
        opt_params = list(master.parameters())
        decay_params = opt_params
    else:
        dtype = torch.bfloat16
        model = TN.build_model(cfg, cfg.p + 1, device, dtype)
        opt_params = list(model.parameters())
        decay_params = opt_params
    sr = c.precision_path == "stochastic_bf16"
    # Standard paths exercise decay inside the selected fused/unfused AdamW
    # kernel. The stochastic path owns decay externally because PyTorch AdamW
    # has no stochastic-rounding decay mode.
    opt = _optimizer(opt_params, c.fused, 0.0 if sr else c.lam)
    gen = torch.Generator(device=device).manual_seed(c.seed * 7919 + 17) if sr else None
    history, mem, grok = [], None, None
    zsum = zn = 0.0
    zinst = None
    t0 = time.time()
    f = open(out_path, "w") if out_path else None
    meta = {**asdict(cfg), "precision_path": c.precision_path,
            "effective_precision_path": effective_path,
            "cpu_bf16_fallback": cpu_bf16_fallback,
            "fused": c.fused, "lam": c.lam,
            "optimizer_weight_decay": 0.0 if sr else c.lam,
            "decay_mode": "external_stochastic" if sr else "adamw_kernel",
            "decay_probe": "read_only_isolated",
            "stochastic_decay": sr, "steps": steps, "eval_every": eval_every}
    if f:
        f.write(json.dumps({"_meta": meta}) + "\n")
    for step in range(steps + 1):
        if step % eval_every == 0:
            tr_loss, tr_acc = TN.evaluate(model, Xtr, Ytr, head)
            te_loss, te_acc = TN.evaluate(model, Xte, Yte, head)
            norm_model = master if master is not None else model
            wt, wh, we = TN.weight_norms(norm_model)
            if mem is None and tr_acc >= cfg.memorize_thresh:
                mem = step
            if grok is None and te_acc >= cfg.grok_thresh:
                grok = step
            rec = {"step": step, "train_loss": tr_loss, "train_acc": tr_acc,
                   "test_loss": te_loss, "test_acc": te_acc,
                   "wn_total": wt, "wn_hidden": wh, "wn_embed": we,
                   "zero_decay_frac_mean": zsum / zn if zn else None,
                   "zero_decay_frac_inst": zinst}
            history.append(rec)
            if f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            zsum = zn = 0.0
            if grok is not None and te_acc >= 0.999 and step - grok >= 500:
                break
        if step == steps:
            break
        model.train()
        logits = model(Xtr)
        loss = head(logits, Ytr)
        opt.zero_grad(set_to_none=True)
        if master is not None:
            for p in model.parameters():
                p.grad = None
        loss.backward()
        if master is not None:
            with torch.no_grad():
                for pc, pm in zip(model.parameters(), master.parameters()):
                    pm.grad = pc.grad.float() if pc.grad is not None else None
        opt.step()
        if sr:
            zinst = apply_stochastic_decay(decay_params, LR, c.lam, generator=gen)
        else:
            zinst = probe_decay_zero_fraction(decay_params, LR, c.lam)
        zsum += zinst
        zn += 1
        if master is not None:
            with torch.no_grad():
                for pc, pm in zip(model.parameters(), master.parameters()):
                    pc.copy_(pm.to(torch.bfloat16))
    summary = {**meta, "memorize_step": mem, "grok_step": grok,
               "delay_ratio": grok / mem if mem and grok else None,
               "final_train_acc": history[-1]["train_acc"],
               "final_test_acc": history[-1]["test_acc"],
               "final_wn_total": history[-1]["wn_total"],
               "final_wn_hidden": history[-1]["wn_hidden"],
               "final_zero_decay_frac": history[-1]["zero_decay_frac_mean"],
               "n_params": sum(p.numel() for p in model.parameters()),
               "elapsed_sec": time.time() - t0, "stopped_step": history[-1]["step"]}
    if f:
        f.write(json.dumps({"_summary": summary}) + "\n")
        f.close()
    return summary, history


def write_manifest(out_dir=OUT):
    cells = make_cells()
    runs = [{"name": cell_name(c), "file": cell_name(c) + ".jsonl",
             "precision_path": c.precision_path, "fused": c.fused,
             "lam": c.lam, "seed": c.seed, "steps": STEPS,
             "eval_every": EVAL_EVERY} for c in cells]
    man = {"arm": "B-G2", "n_runs": len(runs), "runs": runs,
           "paths": list(PATHS), "fused": list(FUSED), "lambdas": list(LAMBDAS),
           "seeds": list(SEEDS), "seed_block": [SEEDS[0], SEEDS[-1]],
           "testbed": "mod-add p=97; standard paths use AdamW kernel decay; stochastic path uses external stochastic decay",
           "stochastic_rounding_unit_test": "quarter-way bf16 grid point, 20,000 draws, 22-28% gate",
           "decay_probe_caveat": "per-element zero fraction is a read-only isolated representability probe; standard decay executes inside fused/unfused AdamW kernels",
           "completion_sentinel": "_summary in jsonl tail"}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "MANIFEST.json").write_text(json.dumps(man, indent=1) + "\n")
    return man


def run_smoke():
    import analyze_bg2 as AN

    torch.set_num_threads(1)
    frac = stochastic_rounding_check()
    tmp = Path(tempfile.mkdtemp(prefix="bg2_smoke_"))
    try:
        man = write_manifest(tmp)
        assert man["n_runs"] == 240
        rows = []
        for i, path in enumerate(PATHS):
            c = Cell(path, bool(i % 2), 1.0 if i else 0.0, i)
            s, h = run_cell(c, tmp / (cell_name(c) + ".jsonl"), steps=10, eval_every=5, device="cpu")
            assert len(h) == 3 and already_done(cell_path(c, tmp))
            rows.append(s)
        assert all(math.isfinite(r["final_test_acc"]) for r in rows)
        loaded = AN.load_runs(tmp)
        report = AN.summarize(loaded)
        grid = AN.validate_grid(loaded, tmp, require_complete=False)
        assert report["n_rows"] == 4 and len(report["groups"]) == 4
        assert not grid["complete"] and len(grid["missing"]) == 236
        print(f"SMOKE PASS: BG2 manifest=240; paths={len(rows)}; stochastic_round_up={frac:.4f}; "
              "fused/unfused CPU steps; isolated decay readout; analyzer read-back; summary sentinels")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--gpu", default=None)
    add_shard_args(ap)
    args = ap.parse_args()
    if args.smoke:
        run_smoke(); return
    validate_shard_args(args)
    all_cells = make_cells()
    man = write_manifest(OUT)
    cells = [c for c in all_cells if args.only in cell_name(c)] if args.only else all_cells
    cells = shard_cells(cells, args.num_shards, args.shard_id)
    if args.dry_run:
        for c in cells: print(cell_name(c))
        print(f"\n{len(cells)} runs selected (full grid 240) | paths={list(PATHS)} lambdas={list(LAMBDAS)} seeds={SEEDS[0]}-{SEEDS[-1]}")
        print(f"steps={STEPS}, eval_every={EVAL_EVERY} -> {OUT}")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(cells, 1):
        path = cell_path(c)
        if already_done(path):
            print(f"[{i}/{len(cells)}] skip {path.name}", flush=True); continue
        t0 = time.time()
        s, _ = run_cell(c, path)
        print(f"[{i}/{len(cells)}] {path.name}: grok={s['grok_step']} test={s['final_test_acc']:.3f} ({time.time()-t0:.0f}s)", flush=True)
    print("[bg2] DONE; run analyze_bg2.py --root " + str(OUT), flush=True)


if __name__ == "__main__":
    main()
