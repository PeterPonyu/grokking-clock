# Grokking Clock

**Live door:** https://peterponyu.github.io/grokking-clock/

The delay atlas opens on that door: Regimes, Slopes, EOS, Scale, Methods, and rebuild. Precision, objective, λ, and optimizer are the four hands of the clock.

Warehouse: https://github.com/PeterPonyu/grokking-clock

Concept DOI: [10.5281/zenodo.21020326](https://doi.org/10.5281/zenodo.21020326) (this version: 10.5281/zenodo.21020327).

Reproducibility archive: experiment code and per-run result logs.

## Contents
- `experiments/<study>/` — runner / analysis code per sub-experiment.
- `experiments/results/` — per-run logs (JSON/JSONL) behind every reported number.

## Reproducing
The committed per-run logs are the recorded outputs. To re-run a study from
scratch (GPU recommended): `python experiments/<study>/run_*.py`. Runs are seeded
(seed lists appear in result-log filenames). Dependencies: Python 3.11+, PyTorch,
numpy. All inputs are synthetic and fully specified in the code, except large
standard datasets (MNIST / WikiText) which are not bundled.

## Scale-hardening additions (v1.3, 2026-07)
- `experiments/tools/run_20260707_scaleladder.py` (+ `gapB_common.py`) and
  `experiments/results/scaleladder_obj/` (144 runs): the four-rung objective x optimizer
  scale ladder (p,d) in {(97,128),(251,256),(337,384),(337,512)} x {softmax,mse} x
  {adamw,muon} x lambda {0,0.03,0.1} x 3 seeds. Set `GAPB_RESULTS_ROOT` to redirect output.

## License
Code: MIT (`LICENSE`). Result logs: CC BY 4.0. See `CITATION.cff`.
