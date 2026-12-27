# Grokking Clock

Project page: https://peterponyu.github.io/grokking-clock/

Code and result logs on the delay in grokking and its dependence on precision, objective, weight decay (λ) and optimizer. The project page has the parts Regimes, Slopes, EOS (edge of stability), Scale, Methods and Reproduce.

Clone: [https://github.com/PeterPonyu/grokking-clock](https://github.com/PeterPonyu/grokking-clock)

Archive: [10.5281/zenodo.21020326](https://doi.org/10.5281/zenodo.21020326)

## Reproduction

The experiment runners and per-run logs are in `experiments/`, the figure code in `plotting/`. The project page is a static Next.js export, built with:

```bash
bash portal/build.sh
```

## License

Code: MIT. Result logs and figures: CC BY 4.0.
