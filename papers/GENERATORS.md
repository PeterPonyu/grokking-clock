# Paper B figure generators (R → TikZ / vector PDF)

Tracked under `papers/figs/`. Compiled `tex/` and `vec/` are gitignored.

- `figpreamble.tex` — unmodified `\figtikz` / graphicspath contract
- `fig_pipeline.R` — shared emitter
- `B_panel_contract.R`
- `make_B_figs_r.R` — numerics, case, objective, eos, scale, regimemap
- `make_B_new_figs_r.R` — wdcollapse, cliff
- `make_B_metaslope4_r.R`
- `make_B_scaleladder_r.R`
- `make_gap20260705_B_figs_r.R` — lrconfound
- `PIPELINE.md` — rebuild instructions

`B_scheme` is a TikZ schematic included from `papers/B/main.tex` via `\figtikz{B_scheme}`.
