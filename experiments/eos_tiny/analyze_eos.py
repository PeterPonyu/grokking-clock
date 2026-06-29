"""Direction 003 analysis — P1-P5 verdicts for the Edge-of-Stability study.

Reads results/eos_tiny/*.jsonl. Writes to results/figures-003/:
  eos_verdicts.json            quantified per-cell P1-P5 numbers
  fig_eos_lambda_traj.png      λmax trajectories + 2/η lines per η (P1, MSE vs CE)
  fig_eos_clamp.png            EoS residence & peak ratio vs η per loss (P1/P3)
  fig_eos_sharpening.png       sharpening rate vs depth & difficulty k (P2)
  fig_eos_tau.png              first-crossing step vs attention temperature (P4)
  fig_eos_spikes.png           loss spikes & recovery + CE dip vs attn entropy (P3/P5)

Definitions (all computed from logged history; no re-training):
  first_cross   first eval step with ratio >= 0.9
  residence     fraction of post-cross evals with ratio in [0.8, 1.2]
  sharpen_rate  max over evals of dλ/dstep before first_cross (trailing diff)
  spike         train_loss[t] > 1.5 * train_loss[t-1] after step 0
  recovery      evals until train_loss returns below pre-spike level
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
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "experiments", "results")
EOS_DIR = os.path.join(RES, "eos_tiny")
FIG = os.path.join(RES, "figures-003")
LOSS_COLOR = {"ce": "tab:blue", "mse": "tab:red"}


def load(path):
    meta = summ = None
    hist = []
    with open(path) as f:
        for line in f:
            o = json.loads(line)
            if "_meta" in o:
                meta = o["_meta"]
            elif "_summary" in o:
                summ = o["_summary"]
            else:
                hist.append(o)
    return meta, summ, hist


def metrics(hist):
    steps = np.array([h["step"] for h in hist])
    lam = np.array([h["lambda_max"] for h in hist])
    ratio = np.array([h["ratio"] for h in hist])
    tloss = np.array([h["train_loss"] for h in hist])
    ent = np.array([h.get("attn_entropy") or np.nan for h in hist])

    cross_idx = np.argmax(ratio >= 0.9) if (ratio >= 0.9).any() else None
    first_cross = int(steps[cross_idx]) if cross_idx is not None else None
    if cross_idx is not None and cross_idx + 1 < len(ratio):
        post = ratio[cross_idx:]
        residence = float(((post >= 0.8) & (post <= 1.2)).mean())
    else:
        residence = None
    # sharpening rate before crossing (or over all history if never crossed)
    end = cross_idx if cross_idx is not None and cross_idx > 1 else len(lam)
    dlam = np.diff(lam[:end]) / np.diff(steps[:end]) if end > 1 else np.array([0.0])
    sharpen_rate = float(np.max(dlam)) if len(dlam) else 0.0
    # spikes & recovery
    spikes, rec_times = 0, []
    i = 1
    while i < len(tloss):
        if tloss[i] > 1.5 * tloss[i - 1] and tloss[i - 1] > 0:
            spikes += 1
            base = tloss[i - 1]
            j = i + 1
            while j < len(tloss) and tloss[j] > base:
                j += 1
            if j < len(tloss):
                rec_times.append(int(steps[j] - steps[i]))
            i = j
        else:
            i += 1
    diverged = bool(np.isnan(tloss[-1]) or tloss[-1] > 10 * np.nanmin(tloss) + 10)
    # CE late dip: ratio drop after its peak (only meaningful if crossed)
    peak_i = int(np.argmax(ratio))
    late_dip = float(ratio[peak_i] - ratio[-1])
    ent_at_peak = float(ent[peak_i]) if not np.isnan(ent[peak_i]) else None
    ent_final = float(ent[-1]) if not np.isnan(ent[-1]) else None
    return {
        "first_cross": first_cross, "residence": residence,
        "sharpen_rate": sharpen_rate, "peak_ratio": float(ratio.max()),
        "final_ratio": float(ratio[-1]), "late_dip": late_dip,
        "n_spikes": spikes,
        "mean_recovery": float(np.mean(rec_times)) if rec_times else None,
        "n_unrecovered": spikes - len(rec_times),
        "diverged": diverged,
        "attn_entropy_peak": ent_at_peak, "attn_entropy_final": ent_final,
        "final_train_acc": hist[-1]["train_acc"],
    }


def main():
    os.makedirs(FIG, exist_ok=True)
    runs = []
    for p in sorted(glob.glob(os.path.join(EOS_DIR, "*.jsonl"))):
        meta, summ, hist = load(p)
        if meta and summ and len(hist) > 3:
            runs.append((meta, summ, hist, metrics(hist)))
    print(f"loaded {len(runs)} eos runs")
    if not runs:
        return

    # ---------- verdicts json (cell-aggregated) ----------
    cells = defaultdict(list)
    for meta, _, _, m in runs:
        key = (meta["lr"], meta.get("loss_type", "ce"), meta.get("k", 3),
               meta.get("attn_temp", 1.0), meta["n_layers"])
        cells[key].append(m)
    verdicts = {}
    for (lr, loss, k, temp, nl), ms in sorted(cells.items()):
        def agg(f):
            vals = [m[f] for m in ms if m[f] is not None]
            return (float(np.mean(vals)), float(np.std(vals)), len(vals)) if vals else (None, None, 0)
        verdicts[f"lr{lr}_{loss}_k{k}_t{temp}_L{nl}"] = {
            "lr": lr, "loss": loss, "k": k, "attn_temp": temp, "n_layers": nl,
            "n_seeds": len(ms),
            "first_cross": agg("first_cross"), "residence": agg("residence"),
            "peak_ratio": agg("peak_ratio"), "final_ratio": agg("final_ratio"),
            "late_dip": agg("late_dip"), "sharpen_rate": agg("sharpen_rate"),
            "n_spikes": agg("n_spikes"), "mean_recovery": agg("mean_recovery"),
            "n_diverged": sum(1 for m in ms if m["diverged"]),
        }
    with open(os.path.join(FIG, "eos_verdicts.json"), "w") as f:
        json.dump(verdicts, f, indent=2)
    print("wrote eos_verdicts.json")

    # ---------- P1: λmax trajectories per η ----------
    lrs = sorted({meta["lr"] for meta, *_ in runs})
    base = [r for r in runs if r[0].get("k", 3) == 3 and r[0].get("attn_temp", 1.0) == 1.0
            and r[0]["n_layers"] == 2]
    if not base:
        base = runs
    # Publication layout: the old 1x5 dashboard was 18in wide and became
    # unreadable after LaTeX compressed it to \linewidth.  Keep the same data,
    # but render at final paper width in a 2x3 grid so panel fonts survive.
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 5.0), sharey=False)
    axes = np.atleast_1d(axes).ravel()
    for ax, lr in zip(axes, lrs):
        for meta, _, hist, _m in base:
            if meta["lr"] != lr:
                continue
            steps = [h["step"] for h in hist]
            ax.plot(steps, [h["lambda_max"] for h in hist],
                    color=LOSS_COLOR.get(meta.get("loss_type", "ce"), "gray"),
                    alpha=0.55)
        ax.axhline(2.0 / lr, color="k", ls="--", lw=1.2, label="2/η")
        ax.set_title(f"η={lr}  (2/η={2/lr:.0f})")
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("λmax(Hessian)")
    axes[3].set_ylabel("λmax(Hessian)")
    handles = [Line2D([0], [0], color=c, label=loss_name) for loss_name, c in LOSS_COLOR.items()]
    handles.append(Line2D([0], [0], color="k", ls="--", label="2/η"))
    # Use the spare sixth panel for a readable legend rather than squeezing it
    # into a data panel.
    if len(lrs) < len(axes):
        for ax in axes[len(lrs):]:
            ax.axis("off")
        axes[-1].legend(handles=handles, fontsize=8, loc="center")
    else:
        axes[-1].legend(handles=handles, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_eos_lambda_traj.png"), dpi=130)
    plt.close(fig)
    print("wrote fig_eos_lambda_traj.png")

    # ---------- P1/P3: clamp summary ----------
    # Final-width stacked layout; avoids shrinking the sharpening diagnostic in
    # the PDF while preserving both depth and difficulty panels.
    fig, axes = plt.subplots(2, 1, figsize=(6.0, 6.2))
    for loss in sorted({meta.get("loss_type", "ce") for meta, *_ in runs}):
        xs, peaks, peaks_e, res, res_e = [], [], [], [], []
        for lr in lrs:
            ms = [m for meta, _, _, m in base
                  if meta["lr"] == lr and meta.get("loss_type", "ce") == loss]
            if not ms:
                continue
            xs.append(lr)
            peaks.append(np.mean([m["peak_ratio"] for m in ms]))
            peaks_e.append(np.std([m["peak_ratio"] for m in ms]))
            rs = [m["residence"] for m in ms if m["residence"] is not None]
            res.append(np.mean(rs) if rs else 0)
            res_e.append(np.std(rs) if rs else 0)
        axes[0].errorbar(xs, peaks, yerr=peaks_e, fmt="-o",
                         color=LOSS_COLOR[loss], capsize=4, label=loss)
        axes[1].errorbar(xs, res, yerr=res_e, fmt="-o",
                         color=LOSS_COLOR[loss], capsize=4, label=loss)
    axes[0].axhline(1.0, color="k", ls="--", lw=1)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("η (log)")
    axes[0].set_ylabel("peak λmax / (2/η)")
    axes[0].set_title("Peak sharpness ratio (1.0 = exact clamp)")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("η (log)")
    axes[1].set_ylabel("EoS residence fraction")
    axes[1].set_title("Post-crossing residence in [0.8,1.2]·2/η")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_eos_clamp.png"), dpi=130)
    plt.close(fig)
    print("wrote fig_eos_clamp.png")

    # ---------- P2: sharpening rate vs depth & difficulty ----------
    # Final-width stacked layout; avoids LaTeX shrinking this diagnostic.
    fig, axes = plt.subplots(2, 1, figsize=(6.0, 6.2))
    for loss in sorted({meta.get("loss_type", "ce") for meta, *_ in runs}):
        for ax, axis_key, axis_vals in [
            (axes[0], "n_layers", sorted({meta["n_layers"] for meta, *_ in runs})),
            (axes[1], "k", sorted({meta.get("k", 3) for meta, *_ in runs})),
        ]:
            xs, ys, es = [], [], []
            for v in axis_vals:
                ms = [m for meta, _, _, m in runs
                      if meta.get("loss_type", "ce") == loss
                      and (meta[axis_key] if axis_key == "n_layers"
                           else meta.get(axis_key, 3)) == v]
                if ms:
                    xs.append(v)
                    ys.append(np.mean([m["sharpen_rate"] for m in ms]))
                    es.append(np.std([m["sharpen_rate"] for m in ms]))
            if xs:
                ax.errorbar(xs, ys, yerr=es, fmt="-o", color=LOSS_COLOR[loss],
                            capsize=4, label=loss)
    axes[0].set_xlabel("depth (n_layers)")
    axes[1].set_xlabel("difficulty (parity k)")
    for ax in axes:
        ax.set_ylabel("max sharpening rate dλ/dstep")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("P2: progressive-sharpening rate vs depth & task difficulty")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_eos_sharpening.png"), dpi=130)
    plt.close(fig)
    print("wrote fig_eos_sharpening.png")

    # ---------- P4: first crossing vs τ ----------
    # CRITICAL: compare at a MATCHED lr, and only in a regime where the model is
    # NOT born at the edge (small η). Pooling across lrs confounds entry time.
    P4_LR = 0.002
    p4_runs = [r for r in runs if r[0]["lr"] == P4_LR and r[0]["n_layers"] == 2
               and r[0].get("k", 3) == 3]
    temps = sorted({meta.get("attn_temp", 1.0) for meta, *_ in p4_runs})
    if len(temps) > 1:
        fig, ax = plt.subplots(figsize=(7, 4.4))
        for loss in sorted({meta.get("loss_type", "ce") for meta, *_ in p4_runs}):
            xs, ys, es = [], [], []
            for t in temps:
                fc = [m["first_cross"] for meta, _, _, m in p4_runs
                      if meta.get("attn_temp", 1.0) == t
                      and meta.get("loss_type", "ce") == loss
                      and m["first_cross"] is not None]
                if fc:
                    xs.append(t)
                    ys.append(np.mean(fc))
                    es.append(np.std(fc))
            if xs:
                ax.errorbar(xs, ys, yerr=es, fmt="-o", color=LOSS_COLOR[loss],
                            capsize=4, label=loss)
        ax.set_xscale("log")
        ax.set_xlabel("attention temperature τ (QK multiplier)")
        ax.set_ylabel("first 2/η-crossing step")
        ax.set_title("P4: EoS entry vs QK temperature")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "fig_eos_tau.png"), dpi=130)
        plt.close(fig)
        print("wrote fig_eos_tau.png")

    # ---------- P3/P5: spikes, recovery, CE dip vs entropy ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for meta, _, _, m in base:
        loss = meta.get("loss_type", "ce")
        axes[0].scatter(meta["lr"], m["n_spikes"], color=LOSS_COLOR[loss], alpha=0.6)
        if m["attn_entropy_final"] is not None:
            axes[1].scatter(m["attn_entropy_final"], m["late_dip"],
                            color=LOSS_COLOR[loss], alpha=0.6)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("η (log)")
    axes[0].set_ylabel("# train-loss spikes (>1.5×)")
    axes[0].set_title("P5: spike counts (recovery ⇒ catapult, not divergence)")
    axes[1].set_xlabel("final attention entropy (low = saturated)")
    axes[1].set_ylabel("late ratio dip (peak − final)")
    axes[1].set_title("P3: CE dip vs softmax saturation")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_eos_spikes.png"), dpi=130)
    plt.close(fig)
    print("wrote fig_eos_spikes.png")


if __name__ == "__main__":
    main()
