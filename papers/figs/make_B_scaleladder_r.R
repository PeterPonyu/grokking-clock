#!/usr/bin/env Rscript
# B_scaleladder: objective x optimizer grok step across the 4-rung scale ladder
# (AutoDL round-1, 2026-07-08; findings-018-addendum-scaleladder.md).
# Data: experiments/results/ieee_gap_20260705/B/scaleladder_obj/*.jsonl
#   (p,d) in {(97,128),(251,256),(337,384),(337,512)} x {softmax,mse} x
#   {adamw,muon} x lambda {0,0.03,0.1} x 3 seeds, fp32 mod-add, 30k steps.
# Cells where NO seed groks within the 30k budget (prob-MSE/AdamW/lambda=0 at
# p=97 only) are drawn as an open cross AT the 30k budget ceiling.
# Run from repo root:  Rscript papers/figs/make_B_scaleladder_r.R

ver <- paste(R.version$major, sub('\\..*', '', R.version$minor), sep = '.')
userlib <- file.path(Sys.getenv('HOME'), 'R', 'x86_64-pc-linux-gnu-library', ver)
.libPaths(c(userlib, .libPaths()))

suppressPackageStartupMessages({
  library(jsonlite); library(ggplot2); library(dplyr); library(tidyr)
  library(scales); library(patchwork); library(ragg); library(svglite)
})

root    <- normalizePath(file.path(getwd()))
fig_dir <- file.path(root, 'papers', 'figs')
evid    <- file.path(root, 'papers', 'figs', 'evidence_r')
res_dir <- file.path(root, 'experiments', 'results')
source(file.path(fig_dir, "fig_pipeline.R"))

paper_theme <- function(base_size = 9) {
  theme_minimal(base_size = base_size, base_family = 'TeX Gyre Termes') +
    theme(
      panel.grid.minor   = element_blank(),
      panel.grid.major.x = element_blank(),
      panel.grid.major.y = element_line(linewidth = 0.25, colour = '#d9dde3'),
      axis.title  = element_text(size = base_size, colour = '#1a1a1a', family = 'TeX Gyre Termes'),
      axis.text   = element_text(size = base_size - 0.5, colour = '#1a1a1a', family = 'TeX Gyre Termes'),
      legend.position = 'top',
      legend.title    = element_text(size = base_size - 0.5, family = 'TeX Gyre Termes'),
      legend.text     = element_text(size = base_size - 0.5, family = 'TeX Gyre Termes'),
      strip.text = element_text(face = 'plain', colour = '#1a1a1a', family = 'TeX Gyre Termes'),
      plot.margin = margin(5.5, 6, 5.5, 6),
      legend.box = 'horizontal', legend.margin = margin(0, 0, 0, 0)
    )
}
CB <- list(blue = '#1f77b4', orange = '#ff7f0e', green = '#2ca02c',
           purple = '#9467bd', grey = '#7f7f7f')

save_both <- function(p, name, w = 5.0, h = 3.6) {
  ragg::agg_png(file.path(fig_dir, paste0(name, '.png')), width = w, height = h,
                units = 'in', res = 300, scaling = 1)
  print(p); dev.off()
  svglite::svglite(file.path(evid, paste0(name, '.svg')), width = w, height = h)
  print(p); dev.off()
  emit_vector(p, name, w, h)
  cat('saved', file.path(fig_dir, paste0(name, '.png')), '\n')
}

# ---- load ---------------------------------------------------------------
lad_dir <- file.path(res_dir, 'ieee_gap_20260705', 'B', 'scaleladder_obj')
files   <- list.files(lad_dir, pattern = '\\.jsonl$', full.names = TRUE)
stopifnot(length(files) == 144)

rows <- bind_rows(lapply(files, function(f) {
  bn <- basename(f)
  m  <- regmatches(bn, regexec(
    '^p(\\d+)_d(\\d+)_(softmax|mse)_(adamw|muon)_wd(0p?\\d*)_s(\\d)\\.jsonl$', bn))[[1]]
  if (!length(m)) return(NULL)
  lines <- readLines(f, warn = FALSE); lines <- lines[nzchar(trimws(lines))]
  su <- NULL; gb <- NULL
  for (ln in rev(lines)) {   # summary + sidecar sit at the tail
    d <- tryCatch(jsonlite::fromJSON(ln), error = function(e) NULL)
    if (is.null(d)) next
    if (is.null(gb) && !is.null(d[['_gapB']]))    gb <- d[['_gapB']]
    if (is.null(su) && !is.null(d[['_summary']])) su <- d[['_summary']]
    if (!is.null(su) && !is.null(gb)) break
  }
  tibble(p = as.integer(m[2]), d = as.integer(m[3]), obj = m[4], opt = m[5],
         wd = as.numeric(sub('p', '.', m[6])), seed = as.integer(m[7]),
         status = if (is.null(gb)) NA_character_ else gb[['status']],
         grok = if (is.null(su) || is.null(su[['grok_step']])) NA_real_
                else as.numeric(su[['grok_step']]))
}))
cat(sprintf('B_scaleladder: %d rows loaded (expect 144)\n', nrow(rows)))
stopifnot(nrow(rows) == 144)

BUDGET <- 30000
rows <- rows %>%
  mutate(rung = factor(sprintf('p=%d, d=%d', p, d),
                       levels = c('p=97, d=128', 'p=251, d=256',
                                  'p=337, d=384', 'p=337, d=512')),
         objlab = factor(ifelse(obj == 'softmax', 'cross-entropy', 'prob-MSE'),
                         levels = c('cross-entropy', 'prob-MSE')),
         optlab = factor(ifelse(opt == 'adamw', 'AdamW', 'Muon'),
                         levels = c('AdamW', 'Muon')))

meds <- rows %>%
  group_by(rung, objlab, optlab, wd) %>%
  summarise(n_grok = sum(!is.na(grok) & status == 'converged'),
            med_grok = ifelse(n_grok > 0,
                              median(grok[!is.na(grok) & status == 'converged']),
                              NA_real_),
            .groups = 'drop') %>%
  mutate(nogrok = n_grok == 0,
         y = ifelse(nogrok, BUDGET, med_grok))

cat('cells with no grokking seed (drawn at the 30k ceiling):\n')
print(meds %>% filter(nogrok))

RUNG_COL <- c('p=97, d=128' = CB$blue,  'p=251, d=256' = CB$orange,
              'p=337, d=384' = CB$green, 'p=337, d=512' = CB$purple)

pseudo_log_x <- scale_x_continuous(
  trans = scales::pseudo_log_trans(sigma = 0.005),
  breaks = c(0, 0.03, 0.1), labels = c('0', '0.03', '0.1'))

# AdamW: one coloured line per rung. Muon: the four rungs' medians coincide at
# 100-200 and overplot into a single unreadable line, so draw Muon as ONE grey
# dashed line (median across rungs) with a min-max band across rungs -- the
# rung-collapse IS the claim (scale-invariant no-clock regime).
adamw <- meds %>% filter(optlab == 'AdamW')
muon_band <- meds %>% filter(optlab == 'Muon') %>%
  group_by(objlab, wd) %>%
  summarise(lo = min(med_grok), hi = max(med_grok), mid = median(med_grok),
            .groups = 'drop')

p <- ggplot(adamw, aes(x = wd)) +
  geom_hline(yintercept = BUDGET, linewidth = 0.3, colour = '#9aa2ad', linetype = 'dotted') +
  geom_ribbon(data = muon_band, aes(ymin = lo, ymax = hi, y = NULL),
              fill = CB$grey, alpha = 0.25) +
  geom_line(data = muon_band, aes(y = mid, linetype = 'Muon (all rungs)'),
            colour = CB$grey, linewidth = 0.9) +
  geom_line(aes(y = y, colour = rung, group = rung), linewidth = 0.9, na.rm = TRUE) +
  geom_point(data = filter(adamw, !nogrok), aes(y = y, colour = rung),
             shape = 16, size = 2.2, na.rm = TRUE) +
  geom_point(data = filter(adamw, nogrok), aes(y = y, colour = rung),
             shape = 4, size = 3, stroke = 1.1, show.legend = FALSE) +
  facet_wrap(~objlab) +
  pseudo_log_x +
  scale_y_log10(breaks = c(100, 1000, 10000, 30000),
                labels = c('100', '1k', '10k', '30k')) +
  coord_cartesian(ylim = c(80, 42000)) +
  scale_colour_manual(values = RUNG_COL, name = 'AdamW') +
  scale_linetype_manual(values = c('Muon (all rungs)' = 'dashed'), name = NULL) +
  guides(colour = guide_legend(nrow = 2, order = 1),
         linetype = guide_legend(order = 2)) +
  labs(x = expression('weight decay '*lambda), y = 'median grok step',
       title = '(a) Median grok step across the scale ladder') +
  paper_theme(9)

# (b) per-seed grok steps by rung at wd = 0.1 (the spread behind the medians)
seed_b <- rows %>% filter(wd == 0.1, !is.na(grok), status == 'converged')
p_b <- ggplot(seed_b, aes(rung, grok, colour = optlab)) +
  stat_summary(fun = median, geom = 'crossbar', width = 0.5, colour = '#1a1a1a',
               position = position_dodge(width = 0.7)) +
  geom_point(position = position_jitterdodge(jitter.width = 0.08, dodge.width = 0.7,
                                             seed = 35),
             size = 1.8, alpha = 0.8) +
  facet_wrap(~ objlab) +
  scale_colour_manual(values = c(AdamW = CB$blue, Muon = CB$grey), name = NULL) +
  scale_y_log10() +
  labs(x = NULL, y = 'grok step (log)',
       title = '(b) Per-seed grok steps at λ = 0.1') +
  paper_theme(9) +
  theme(axis.text.x = element_text(size = 7, angle = 25, hjust = 1),
        legend.position = 'top')

# (c) grok rate per cell (3 seeds): only prob-MSE/AdamW/λ=0 at p=97 fails
rate_c <- meds %>% mutate(rate = n_grok / 3)
p_c <- ggplot(rate_c, aes(factor(wd), rate, fill = rung)) +
  geom_col(position = position_dodge(width = 0.78), width = 0.7, colour = NA) +
  facet_wrap(~ objlab + optlab) +
  scale_fill_manual(values = RUNG_COL, name = NULL) +
  coord_cartesian(ylim = c(0, 1.1)) +
  labs(x = expression('weight decay '*lambda), y = 'grok rate (3 seeds)',
       title = '(c) Grok rate: one no-grok cell flagged') +
  paper_theme(9) +
  theme(axis.text.x = element_text(size = 7.5),
        legend.position = 'none')

# (d) scale-invariance contrast: Muon's cross-rung spread vs AdamW's
#     cross-rung spread (median grok step at wd = 0.1)
spr <- meds %>% filter(wd == 0.1, !nogrok) %>%
  group_by(objlab, optlab) %>%
  summarise(spread = max(med_grok) / min(med_grok),
            lo = min(med_grok), hi = max(med_grok), .groups = 'drop')
p_d <- ggplot(spr, aes(optlab, spread, fill = optlab)) +
  geom_col(width = 0.55, colour = '#1f2937', linewidth = 0.2) +
  geom_text(aes(label = sprintf('%.1fx\n(%.0f-%.0f)', spread, lo, hi)),
            vjust = -0.35, size = 2.8) +
  coord_cartesian(ylim = c(0, max(spr$spread, na.rm = TRUE) * 1.35)) +
  facet_wrap(~ objlab) +
  scale_fill_manual(values = c(AdamW = CB$blue, Muon = CB$grey), guide = 'none') +
  labs(x = NULL, y = 'cross-rung spread (max/min)',
       title = '(d) Scale moves AdamW, not Muon (λ = 0.1)') +
  paper_theme(9)

# flat single-level patchwork: keeps .fp_has_plotmath detection working
# (nested (a|b)/(c|d) hides the expression() x-labels one level down and the
# figure would land on the tikz tier, whose translator drops the lambda glyph)
combo <- (p | p_b | p_c | p_d) +
  plot_layout(nrow = 2) +
  plot_annotation(tag_levels = NULL) &
  theme(legend.position = 'top')

save_both(combo, 'B_scaleladder', w = 7.2, h = 5.6)
