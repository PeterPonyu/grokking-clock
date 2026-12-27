#!/usr/bin/env Rscript
# Gap-battery (2026-07-05) new figure for Paper B.
#   B_lrconfound : matched-learning-rate delay-lambda grid, AdamW vs Muon at
#                  eta in {1e-3, 3e-3, 1e-2}. The confound control: AdamW keeps a
#                  steep delay-lambda slope at every eta (including Muon's 1e-2)
#                  while Muon stays flat at every eta (including AdamW's 1e-3),
#                  so Muon's near-instant grokking is not a 10x step-size effect.
# Reads raw per-run logs under results/ieee_gap_20260705/B/b1_muonlr/ (converged
# runs only, matching analyze_gapB_20260705.py verdict_b1). Renders via the
# shared vector pipeline (emit_vector -> figs/vec or figs/tex).
# Style mirrors make_B_new_figs_r.R (TeX Gyre Termes, paper_theme, save_one).

ver <- paste(R.version$major, sub('\\..*', '', R.version$minor), sep = '.')
userlib <- file.path(Sys.getenv('HOME'), 'R', 'x86_64-pc-linux-gnu-library', ver)
.libPaths(c(userlib, .libPaths()))

suppressPackageStartupMessages({
  library(ragg)
  library(jsonlite)
  library(ggplot2)
  library(dplyr)
  library(patchwork)
})

`%||%` <- function(x, y) if (is.null(x) || length(x) == 0) y else x

root    <- normalizePath(file.path(getwd()))
fig_dir <- file.path(root, 'plotting', 'figs')
res_dir <- file.path(root, 'results', 'ieee_gap_20260705', 'B', 'b1_muonlr')
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)
source(file.path(fig_dir, "fig_pipeline.R"))
source(file.path(fig_dir, "B_panel_contract.R"))

# ---- shared style (matches make_B_new_figs_r.R) -------------------------

paper_theme <- function(base_size = 9) {
  theme_minimal(base_size = base_size, base_family = 'TeX Gyre Termes') +
    theme(
      panel.grid.minor   = element_blank(),
      panel.grid.major.x = element_blank(),
      panel.grid.major.y = element_line(linewidth = 0.25, colour = '#d9dde3'),
      axis.title  = element_text(size = base_size, colour = '#1a1a1a', family = 'TeX Gyre Termes'),
      axis.text   = element_text(size = base_size - 0.5, colour = '#1a1a1a', family = 'TeX Gyre Termes'),
      plot.title  = element_text(face = 'plain', colour = '#111827', size = base_size + 1, family = 'TeX Gyre Termes'),
      plot.subtitle = element_text(face = 'plain', colour = '#1a1a1a', size = base_size - 0.5, family = 'TeX Gyre Termes'),
      legend.position = 'top',
      legend.title    = element_text(size = base_size - 0.5, family = 'TeX Gyre Termes'),
      legend.text     = element_text(size = base_size - 0.5, family = 'TeX Gyre Termes'),
      strip.text = element_text(face = 'plain', colour = '#1a1a1a', family = 'TeX Gyre Termes'),
      plot.margin = margin(5.5, 6, 5.5, 6),
      plot.tag = element_text(face = 'bold', size = 11, family = 'TeX Gyre Termes'),
      plot.tag.position = c(0.02, 0.98)
    )
}

OPT <- list(adamw = '#2166ac', muon = '#d73027')

save_one <- function(p, name, w = 6.5, h = 4.0) {
  emit_vector(p, name, w, h)
}

# ---- read per-run grok steps (converged only) ---------------------------

read_last <- function(path, key) {
  ln <- readLines(path, warn = FALSE)
  ln <- ln[nzchar(ln)]
  for (i in rev(seq_along(ln))) {
    rec <- tryCatch(fromJSON(ln[i]), error = function(e) NULL)
    if (!is.null(rec) && key %in% names(rec)) return(rec[[key]])
  }
  NULL
}

files <- list.files(res_dir, pattern = '\\.jsonl$', full.names = TRUE)
rows <- lapply(files, function(f) {
  g <- read_last(f, '_gapB')
  s <- read_last(f, '_summary')
  if (is.null(g) || is.null(s)) return(NULL)
  if ((g$status %||% '') != 'converged') return(NULL)   # match verdict_b1
  gs <- s$grok_step %||% NA_real_
  if (!is.finite(gs)) return(NULL)
  data.frame(optimizer = g$optimizer %||% NA_character_,
             eta       = as.numeric(g$eta %||% NA),
             lambda    = as.numeric(g$lambda %||% NA),
             grok_step = as.numeric(gs),
             stringsAsFactors = FALSE)
})
dat <- bind_rows(rows)
stopifnot(nrow(dat) > 0)

# discrete, evenly spaced lambda axis (0, 0.01, 0.1, 1) as an ordered factor
lam_levels <- c('0', '0.01', '0.1', '1')
fmt_lam <- function(x) {
  out <- ifelse(x == 0, '0', formatC(x, format = 'g'))
  factor(out, levels = lam_levels)
}
dat$lamf <- fmt_lam(dat$lambda)
dat$etaf <- factor(sprintf('%g', dat$eta), levels = c('0.001', '0.003', '0.01'))

meds <- dat %>%
  group_by(optimizer, eta, etaf, lamf) %>%
  summarise(grok = mean(grok_step), .groups = 'drop')
meds$xpos <- as.integer(meds$lamf)
dat$xpos  <- as.integer(dat$lamf)

eta_lab  <- c('0.001' = expression(eta == 10^-3),
              '0.003' = expression(eta == 3 %*% 10^-3),
              '0.01'  = expression(eta == 10^-2))
opt_lab  <- c('adamw' = 'AdamW', 'muon' = 'Muon')

p <- ggplot() +
  geom_jitter(data = dat,
              aes(x = xpos, y = grok_step, colour = optimizer),
              width = 0.06, height = 0, size = 0.9, alpha = 0.30, show.legend = FALSE) +
  geom_line(data = meds,
            aes(x = xpos, y = grok, colour = optimizer, linetype = etaf, group = interaction(optimizer, etaf)),
            linewidth = 0.9) +
  geom_point(data = meds,
             aes(x = xpos, y = grok, colour = optimizer, shape = etaf),
             size = 2.4) +
  scale_x_continuous(breaks = seq_along(lam_levels), labels = lam_levels,
                     expand = expansion(mult = c(0.05, 0.08))) +
  scale_y_log10(breaks = c(100, 300, 1000, 3000, 10000),
                labels = c('100', '300', '1000', '3000', '10000')) +
  scale_colour_manual(values = c(adamw = OPT$adamw, muon = OPT$muon),
                      labels = opt_lab, name = NULL) +
  scale_linetype_manual(values = c('0.001' = 'solid', '0.003' = 'longdash', '0.01' = 'dotted'),
                        labels = eta_lab, name = NULL) +
  scale_shape_manual(values = c('0.001' = 16, '0.003' = 17, '0.01' = 15),
                     labels = eta_lab, name = NULL) +
  labs(x = expression(paste('weight decay  ', lambda)),
       y = expression(T[grok]*'  (steps, log scale)')) +
  guides(colour = guide_legend(order = 1, override.aes = list(linetype = 0, shape = 15, size = 3)),
         linetype = guide_legend(order = 2, nrow = 2, byrow = TRUE), shape = 'none') +
  paper_theme(9) +
  theme(legend.box = 'horizontal', legend.spacing.x = unit(6, 'pt'),
        legend.key.width = unit(1.6, 'lines'),
        legend.text = element_text(size = 8, margin = margin(r = 5)))

p_matched <- p + labs(title = 'Matched-rate contrast')

# ---- (b) convergence map: which (optimizer, eta) cells converge at all ------
all_rows <- lapply(files, function(f) {
  g <- read_last(f, '_gapB')
  if (is.null(g)) return(NULL)
  data.frame(optimizer = g$optimizer %||% NA_character_,
             eta = as.numeric(g$eta %||% NA),
             status = g$status %||% 'unknown', stringsAsFactors = FALSE)
})
conv <- bind_rows(all_rows) %>%
  mutate(etaf = factor(sprintf('%g', eta), levels = c('0.001', '0.003', '0.01'))) %>%
  group_by(optimizer, etaf) %>%
  summarise(rate = mean(status == 'converged'), n = n(), .groups = 'drop')
p_convergence <- ggplot(conv, aes(etaf, rate, fill = optimizer)) +
  geom_col(position = position_dodge(width = 0.75), width = 0.68, colour = NA) +
  geom_text(aes(label = sprintf('%d', round(rate * n)), group = optimizer),
            position = position_dodge(width = 0.75), vjust = -0.4, size = 2.5,
            colour = '#1a1a1a', show.legend = FALSE) +
  scale_fill_manual(values = c(adamw = OPT$adamw, muon = OPT$muon),
                    labels = opt_lab, name = NULL) +
  coord_cartesian(ylim = c(0, 1.15)) +
  labs(x = expression(eta), y = 'converged fraction',
       title = 'Convergence by learning rate') +
  paper_theme(9) +
  theme(legend.position = 'none')
transplant <- dat %>%
  filter((optimizer == 'adamw' & etaf == '0.01') |
         (optimizer == 'muon' & etaf == '0.001'))
transplant_meds <- transplant %>%
  group_by(optimizer, lamf) %>%
  summarise(grok = mean(grok_step), .groups = 'drop') %>%
  mutate(xpos = as.integer(lamf))
p_transplant <- ggplot() +
  geom_jitter(data = transplant,
              aes(x = xpos, y = grok_step, colour = optimizer),
              width = 0.06, height = 0, size = 1.1, alpha = 0.45) +
  geom_line(data = transplant_meds,
            aes(x = xpos, y = grok, colour = optimizer, group = optimizer),
            linewidth = 0.9) +
  geom_point(data = transplant_meds,
             aes(x = xpos, y = grok, colour = optimizer), size = 2.4) +
  scale_x_continuous(breaks = seq_along(lam_levels), labels = lam_levels,
                     expand = expansion(mult = c(0.05, 0.08))) +
  scale_colour_manual(values = c(adamw = OPT$adamw, muon = OPT$muon),
                      labels = opt_lab, name = NULL) +
  scale_y_log10() +
  labs(x = expression(lambda), y = expression(T[grok]*' (log)'),
       title = 'Rate transplant') +
  paper_theme(9) +
  theme(legend.position = 'none')

# ---- (d) native learning-rate boundaries: delay response at eta = 1e-3 / 1e-2
native <- meds %>%
  filter((optimizer == 'adamw' & etaf == '0.001') |
         (optimizer == 'muon' & etaf == '0.01')) %>%
  mutate(native = ifelse(optimizer == 'adamw', 'AdamW native eta=1e-3',
                         'Muon native eta=1e-2'))
p_native <- ggplot(native, aes(xpos, grok, colour = optimizer, group = optimizer)) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2.4) +
  scale_x_continuous(breaks = seq_along(lam_levels), labels = lam_levels,
                     expand = expansion(mult = c(0.05, 0.08))) +
  scale_y_log10() +
  scale_colour_manual(values = c(adamw = OPT$adamw, muon = OPT$muon),
                      labels = opt_lab, name = NULL) +
  labs(x = expression(lambda), y = expression(T[grok]*' (log)'),
       title = 'Native-rate boundary') +
  paper_theme(9) +
  theme(legend.position = 'none')

panel_sources <- list(
  file.path('results', 'ieee_gap_20260705', 'B', 'b1_muonlr', basename(files)),
  file.path('results', 'ieee_gap_20260705', 'B', 'b1_muonlr', basename(files)),
  file.path('results', 'ieee_gap_20260705', 'B', 'b1_muonlr',
            basename(files[grepl('^(adamw_lr0p01|muon_lr0p001)_', basename(files))])),
  file.path('results', 'ieee_gap_20260705', 'B', 'b1_muonlr',
            basename(files[grepl('^(adamw_lr0p001|muon_lr0p01)_', basename(files))]))
)
summary <- load_B_panel_summary('B_lrconfound', root)
panel_questions <- vapply(summary$panels, function(panel) as.character(panel$question), character(1))
manifest_sources <- lapply(summary$panels, function(panel) {
  as.character(unlist(panel$sources, use.names = FALSE))
})
panels <- Map(function(panel, question, sources, required) {
  with_panel_metadata(panel, question, unique(c(required, sources)))
}, list(p_convergence, p_matched, p_transplant, p_native), panel_questions,
   panel_sources, manifest_sources)
combo <- compose_B_four_panel(panels, 'B_lrconfound', 7.2, 5.4, root)
save_one(combo, 'B_lrconfound', w = 7.2, h = 5.4)
ragg::agg_png(file.path(fig_dir, 'B_lrconfound.png'), width = 7.2, height = 5.4,
              units = 'in', res = 300, scaling = 1)
print(combo); dev.off()
cat('[done] B_lrconfound\n')
