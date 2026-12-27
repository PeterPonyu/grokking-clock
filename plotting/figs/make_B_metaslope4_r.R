#!/usr/bin/env Rscript
# make_B_metaslope4_r.R — 4-panel expansion of B_metaslope (cross-study slope map).
# Panels: (a) published cross-study slopes, (b) balanced level-means fit,
# (c) censored/refit variants, (d) within- versus between-study uncertainty.
# Numbers are read from the three revision2026/B summary families declared by
# the figure contract.
# Output: plotting/figs/vec/B_metaslope.pdf (cairo) + PNG + SVG. Does NOT touch
# make_landscape_r.R or any other figure.

ver <- paste(R.version$major, sub('\\..*', '', R.version$minor), sep = '.')
.libPaths(c(file.path(Sys.getenv('HOME'), 'R', 'x86_64-pc-linux-gnu-library', ver),
            .libPaths()))
suppressPackageStartupMessages({
  library(jsonlite); library(ggplot2); library(dplyr); library(tidyr)
  library(patchwork); library(ragg); library(svglite)
})
root <- normalizePath(getwd()); fig_dir <- file.path(root, 'plotting', 'figs')
evd <- file.path(fig_dir, 'evidence_r'); dir.create(evd, showWarnings = FALSE, recursive = TRUE)
source(file.path(fig_dir, 'fig_pipeline.R'))   # .fp_emit_pdf, .fp_vecdir
source(file.path(fig_dir, 'B_panel_contract.R'))

CB <- list(blue = '#0072B2', orange = '#E69F00', green = '#009E73',
           vermillion = '#D55E00', grey = '#999999')
paper_theme <- function(bs = 9) {
  theme_minimal(base_size = bs, base_family = 'TeX Gyre Termes') +
    theme(panel.grid.minor = element_blank(), panel.grid.major.x = element_blank(),
          panel.grid.major.y = element_line(linewidth = 0.25, colour = '#d9dde3'),
          axis.title = element_text(family = 'TeX Gyre Termes', colour = '#1a202c', size = bs),
          axis.text = element_text(family = 'TeX Gyre Termes', colour = '#2d3748', size = bs - 0.5),
          plot.title = element_text(family = 'TeX Gyre Termes', face = 'plain',
                                    colour = '#111827', size = bs + 1),
          plot.margin = margin(5.5, 6, 5.5, 6))
}

slope_json <- fromJSON(file.path(root, 'experiments', 'revision2026', 'B',
                                 'balanced_slope_refit.json'), simplifyVector = FALSE)
metaslope_uncertainty <- fromJSON(file.path(root, 'experiments', 'revision2026', 'B',
                                            'metaslope_uncertainty.json'), simplifyVector = FALSE)
num <- function(x) as.numeric(unlist(x))
meta_rows <- bind_rows(lapply(metaslope_uncertainty, function(z) {
  data.frame(study = z$study, slope = num(z$slope), span = num(z$span_dex),
             se = num(z[['sigma_delta0.05']]),
             lo = num(z[['ci95_delta0.05']][1]), hi = num(z[['ci95_delta0.05']][2]),
             stringsAsFactors = FALSE)
}))

## ── (a) published cross-study forest
dfa <- meta_rows %>% mutate(y = rev(seq_len(n())))
p_a <- ggplot(dfa, aes(slope, y)) +
  annotate('rect', xmin = -1, xmax = -0.35, ymin = 0.4, ymax = 4.6, fill = CB$blue, alpha = 0.06) +
  geom_vline(xintercept = -1, linetype = 'dashed', colour = '#444444', linewidth = 0.4) +
  geom_errorbarh(aes(xmin = lo, xmax = hi), height = 0.18, linewidth = 0.7, colour = CB$grey) +
  geom_point(size = 3.0, colour = CB$grey) +
  geom_text(aes(label = sprintf('%+.2f', slope)), vjust = -1.3,
            family = 'TeX Gyre Termes', size = 2.2, colour = 'black') +
  scale_x_continuous(limits = c(-1.25, -0.35), breaks = seq(-1.2, -0.4, 0.2),
                     labels = function(z) sprintf('%.1f', z)) +
  scale_y_continuous(breaks = dfa$y, labels = dfa$study, limits = c(0.4, 4.9)) +
  labs(title = 'Published delay slopes', x = 'log-log exponent (95% interval)', y = NULL) +
  paper_theme(8.5)

## ── (b) balanced level-means fit: five lambda levels, with imbalanced endpoint flagged
bal <- slope_json$balanced$all_n43
lm_ <- bal$level_mean_log10_delay
lams <- as.numeric(names(lm_)); dly <- as.numeric(unlist(lm_))
nlvl <- as.numeric(unlist(bal$n_per_level))
dfb <- data.frame(lam = lams, dly = dly, n = nlvl)
p_b <- ggplot(dfb, aes(lam, dly)) +
  geom_smooth(method = 'lm', formula = y ~ x, se = FALSE, colour = CB$blue, linewidth = 0.8) +
  geom_point(aes(size = n), colour = CB$blue) +
  geom_point(data = dfb[dfb$lam == 1.0, ], colour = CB$vermillion, size = 3) +
  annotate('text', x = 0.50, y = 2.58, hjust = 0,
           label = expression(lambda == 1 ~ '(n=3)'), colour = CB$vermillion,
           size = 2.3, family = 'TeX Gyre Termes') +
  annotate('text', x = 0.011, y = 2.66, hjust = 0, vjust = 0,
           label = sprintf('slope %.2f, df=%d\n95%% CI [%.2f, %.2f]',
                           num(bal$slope), num(bal$dof),
                           num(bal$ci95[1]), num(bal$ci95[2])),
           colour = 'black', size = 2.3, family = 'TeX Gyre Termes') +
  scale_x_log10(breaks = c(0.01, 0.03, 0.1, 0.3, 1)) +
  scale_size_continuous(range = c(2, 4), guide = 'none') +
  coord_cartesian(ylim = c(2.42, 3.65)) +
  labs(title = 'Balanced level-means fit', x = expression(lambda*' (log scale)'),
       y = 'level-mean log10 delay') +
  paper_theme(8.5)

## ── (c) censoring/refit variants: full published population and controlled subsets
cs <- jsonlite::fromJSON(file.path(root, 'experiments', 'revision2026', 'B',
                                    'censored_slopes.json'), simplifyVector = FALSE)
cs_names <- c('fp32 defloored (headline)', 'fp32 identical-grid refit',
              'fp32 five-lambda refit', 'fp32 combined four-lambda (n=10/lam, no lam=1)',
              'fp32 combined headline (publ. pop. + new 28)', 'fp32 combined all (headline + wdfine + new 28)')
cs_rows <- bind_rows(lapply(cs_names, function(nm) {
  z <- cs[[nm]]$mle_interval
  data.frame(refit = nm, est = num(z$slope), lo = num(z$slope) - 1.96 * num(z$se),
             hi = num(z$slope) + 1.96 * num(z$se), n = num(z$n_obs), stringsAsFactors = FALSE)
}))
cs_rows$refit <- factor(cs_rows$refit, levels = rev(cs_rows$refit))
p_c <- ggplot(cs_rows, aes(y = refit)) +
  geom_errorbarh(aes(xmin = lo, xmax = hi), height = 0.2, linewidth = 0.7, colour = 'black') +
  geom_point(aes(x = est), size = 2.5, colour = CB$orange) +
  geom_text(aes(x = hi, label = sprintf('%.2f (n=%d)', est, n)), hjust = -0.08, size = 2.1,
            family = 'TeX Gyre Termes', colour = 'black') +
  coord_cartesian(xlim = c(-0.85, 0.05)) +
  labs(title = 'Censored/refit variants', x = 'interval slope (approx. 95% CI)', y = NULL) +
  paper_theme(8.1)

## ── (d) uncertainty decomposition: within-study endpoint uncertainty vs spread
unc_df <- data.frame(
  component = c('within-study endpoint\nuncertainty', 'between-study slope\nspread'),
  value = c(mean(meta_rows$se), sd(meta_rows$slope)),
  stringsAsFactors = FALSE)
p_d <- ggplot(unc_df, aes(value, component, fill = component)) +
  geom_col(width = 0.62, show.legend = FALSE) +
  geom_text(aes(label = sprintf('%.3f', value)), hjust = -0.25, size = 2.6,
            family = 'TeX Gyre Termes') +
  scale_fill_manual(values = c('within-study endpoint\nuncertainty' = CB$grey,
                                'between-study slope\nspread' = CB$blue)) +
  coord_cartesian(xlim = c(0, max(unc_df$value) * 1.25)) +
  labs(title = 'Uncertainty decomposition', x = 'slope scale (SD / endpoint SE)',
       y = NULL) +
  paper_theme(8.5)

comp <- compose_B_four_panel(list(p_a, p_b, p_c, p_d), 'B_metaslope', 6.8, 5.6, root)

W <- 6.8; H <- 5.6
ragg::agg_png(file.path(fig_dir, 'B_metaslope.png'), width = W, height = H, units = 'in', res = 300, scaling = 1)
print(comp); dev.off()
svglite::svglite(file.path(evd, 'B_metaslope.svg'), width = W, height = H)
print(comp); dev.off()
emit_vector(comp, 'B_metaslope', W, H)   # vec tier, consumed by \includegraphics{B_metaslope.pdf}
cat('done B_metaslope 4-panel\n')
