# The grokking clock: precision, objective, weight decay — code & data

Reproducibility archive: **experiment code and per-run result logs only**.
Manuscript and write-up/derivation documents are intentionally **not** included.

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

## Paper pointer + atlas portal

Warehouse layout on this remote:

- Pointer manuscript: [`papers/B/main.tex`](papers/B/main.tex) (full canonical copy; figures via `papers/figs/figpreamble.tex`)
- Figure contract: [`papers/FIGURE-INDEX.json`](papers/FIGURE-INDEX.json)
- Rebuild figures: [`papers/figs/PIPELINE.md`](papers/figs/PIPELINE.md)
- Atlas portal: Next.js `output: 'export'` in `portal/` with `basePath` `/grokking-clock`
  (Pages URL `https://peterponyu.github.io/grokking-clock/`). Structure and provenance
  only — not a manuscript dump.

Clone: https://github.com/PeterPonyu/grokking-clock

Concept DOI: [10.5281/zenodo.21020326](https://doi.org/10.5281/zenodo.21020326) (this version: 10.5281/zenodo.21020327).

Pages (after enable on `main`): https://peterponyu.github.io/grokking-clock/

Compiled `papers/figs/tex/` and `papers/figs/vec/` are gitignored. Venue-flat `B_*.pdf` are not committed here.

## License
Code: MIT (`LICENSE`). Result logs: CC BY 4.0. See `CITATION.cff`.
