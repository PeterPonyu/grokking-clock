#!/usr/bin/env Rscript
# New standalone figures for Paper B from already-measured (plot-only) data.
#   B_cliff      : SGDM (width x lr) cliff + target shift + measured optimizer controls
#   B_wdcollapse : continuous weight-decay collapse of the grokking delay (AdamW vs Muon)
#   B_objsharp   : on-testbed peak vs at-grok sharpness across objective x optimizer
# Reads raw per-run logs under experiments/results/. Renders 6.5in-wide PNGs at 300dpi.
# Style mirrors make_B_figs_r.R (TeX Gyre Termes, paper_theme, CB palette, save_both).

ver <- paste(R.version$major, sub('\\..*', '', R.version$minor), sep = '.')
userlib <- file.path(Sys.getenv('HOME'), 'R', 'x86_64-pc-linux-gnu-library', ver)
.libPaths(c(userlib, .libPaths()))

suppressPackageStartupMessages({
  library(jsonlite)
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(scales)
  library(patchwork)
  library(ragg)
})

`%||%` <- function(x, y) if (is.null(x) || length(x) == 0) y else x

root    <- normalizePath(file.path(getwd()))
fig_dir <- file.path(root, 'plotting', 'figs')
res_dir <- file.path(root, 'experiments', 'results')
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)
source(file.path(fig_dir, "fig_pipeline.R"))
source(file.path(fig_dir, "B_panel_contract.R"))

# ---- shared style (matches make_B_figs_r.R) -----------------------------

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

CB <- list(blue = '#1f77b4', vermillion = '#d62728', orange = '#ff7f0e',
           green = '#2ca02c', purple = '#9467bd', grey = '#7f7f7f')
OPT <- list(adamw = '#2166ac', muon = '#d73027', sgdm = '#7a3b9e')

save_one <- function(p, name, w = 6.5, h = 4.0) {
  png_path <- file.path(fig_dir, paste0(name, '.png'))
  ragg::agg_png(png_path, width = w, height = h, units = 'in', res = 300, scaling = 1)
  print(p)
  dev.off()
  emit_vector(p, name, w, h)
  cat('saved', png_path, sprintf('(%.0f KB)\n', file.size(png_path) / 1024))
}

read_last_summary <- function(path) {
  lines <- readLines(path, warn = FALSE)
  lines <- lines[nzchar(trimws(lines))]
  if (!length(lines)) return(NULL)
  txt <- lines[length(lines)]
  # Diverged runs write bare NaN/Infinity (e.g. final_mse) which strict JSON rejects;
  # replace with null so the rest of the summary still parses.
  txt <- gsub('\\bNaN\\b', 'null', txt)
  txt <- gsub('-?\\bInfinity\\b', 'null', txt)
  last <- tryCatch(jsonlite::fromJSON(txt), error = function(e) NULL)
  if (is.null(last)) return(NULL)
  last[['_summary']] %||% last
}

# =========================================================================
# B_cliff: SGDM (width x lr) trainability cliff
#   (a) SGDM pure-degree-3 success-rate heatmap showing the cliff location
#   (b) criterion robustness: cliff edge under fit >= 0.8 vs fit >= 0.6
#   (c) target structure shift: critical width for pure3 vs staircase
#   (d) optimizer control: SGDM vs AdamW vs Muon cliff behavior
# Data: experiments/sgdm_cliff/criterion_check.json and
#       experiments/results/sgdm_cliff/{adamw,muon}_pure3_*.jsonl
# =========================================================================

make_B_cliff <- function() {
  cc <- jsonlite::fromJSON(file.path(root, 'experiments', 'sgdm_cliff',
                                     'criterion_check.json'), simplifyVector = FALSE)

  widths_avail <- c(32, 64, 128, 256, 512)
  lrs_avail <- c(0.003, 0.01, 0.03, 0.1, 0.3, 1.0)

  # ---- panel (a): SGDM cliff heatmap (pure-degree-3 target) -----------
  pure_rates <- cc$profiles$pure$success_rate
  pure_df <- bind_rows(lapply(names(pure_rates), function(lr_str) {
    rates <- as.numeric(unlist(pure_rates[[lr_str]]))
    tibble(lr = as.numeric(lr_str), width = widths_avail, success_rate = rates)
  }))
  pure_df$width_f <- factor(pure_df$width, levels = widths_avail)
  pure_df$lr_f <- factor(pure_df$lr, levels = lrs_avail)

  pA <- ggplot(pure_df, aes(x = width_f, y = lr_f, fill = success_rate)) +
    geom_tile(colour = 'white', linewidth = 0.6) +
    geom_text(aes(label = sprintf('%.0f%%', 100 * success_rate)),
              size = 2.5, colour = ifelse(pure_df$success_rate > 0.55, 'white', '#1a1a1a')) +
    scale_fill_gradient(low = '#f4e8e8', high = '#7a1414',
                        limits = c(0, 1), labels = percent_format(accuracy = 1),
                        name = 'success rate') +
    labs(x = 'hidden width', y = 'learning rate', title = 'SGDM cliff (single-degree target)') +
    paper_theme(9) +
    theme(panel.grid.major = element_blank(),
          legend.position = 'none',
          axis.text.x = element_text(size = 7.5),
          axis.text.y = element_text(size = 7.5))

  # ---- panel (b): criterion robustness --------------------------------
  crit_by <- bind_rows(lapply(names(pure_rates), function(lr_str) {
    rates <- as.numeric(unlist(pure_rates[[lr_str]]))
    cw <- function(tau) {
      ok <- widths_avail[rates >= tau]
      if (length(ok)) min(ok) else NA_real_
    }
    bind_rows(
      tibble(lr = as.numeric(lr_str), crit_w = cw(0.8), criterion = 'fit ≥ 0.8'),
      tibble(lr = as.numeric(lr_str), crit_w = cw(0.6), criterion = 'fit ≥ 0.6'))
  }))
  OFFC <- 1024
  crit_by <- crit_by %>%
    mutate(crit_plot = ifelse(is.na(crit_w), OFFC, crit_w),
           criterion = factor(criterion, levels = c('fit ≥ 0.8', 'fit ≥ 0.6')))

  pB <- ggplot(crit_by, aes(lr, crit_plot, colour = criterion, shape = criterion,
                            group = criterion)) +
    geom_line(linewidth = 0.9, na.rm = TRUE) +
    geom_point(size = 2.6, na.rm = TRUE) +
    geom_hline(yintercept = OFFC * 0.78, linetype = '22', colour = '#9aa0a6', linewidth = 0.4) +
    scale_x_log10(breaks = lrs_avail,
                  labels = function(x) format(x, drop0trailing = TRUE)) +
    scale_y_log10(breaks = c(widths_avail, OFFC),
                  labels = c(as.character(widths_avail), 'never')) +
    scale_colour_manual(values = c('fit ≥ 0.8' = CB$blue, 'fit ≥ 0.6' = CB$vermillion),
                        name = NULL) +
    scale_shape_manual(values = c('fit ≥ 0.8' = 16, 'fit ≥ 0.6' = 17), name = NULL) +
    labs(x = 'learning rate', y = 'critical width',
         title = 'Criterion robustness (edge at 256, lr ≤ 0.03)') +
    paper_theme(9) +
    theme(legend.position = 'top',
          legend.key.size = unit(0.32, 'cm'),
          legend.text = element_text(size = 7.3),
          axis.text.x = element_text(size = 7.5))

  # ---- panel (c): target structure shift ------------------------------
  stair_rates <- cc$profiles$staircase$success_rate
  TAU <- 0.6
  target_crit <- bind_rows(
    lapply(names(pure_rates), function(lr_str) {
      pure_r <- as.numeric(unlist(pure_rates[[lr_str]]))
      ok <- widths_avail[pure_r >= TAU]
      tibble(lr = as.numeric(lr_str),
             crit_w = if (length(ok)) min(ok) else NA_real_,
             target = 'single-degree')
    }),
    lapply(names(stair_rates), function(lr_str) {
      stair_r <- as.numeric(unlist(stair_rates[[lr_str]]))
      ok <- widths_avail[stair_r >= TAU]
      tibble(lr = as.numeric(lr_str),
             crit_w = if (length(ok)) min(ok) else NA_real_,
             target = 'staircase')
    })
  )
  target_crit <- target_crit %>%
    mutate(crit_plot = ifelse(is.na(crit_w), OFFC, crit_w),
           target = factor(target, levels = c('single-degree', 'staircase')))

  pC <- ggplot(target_crit, aes(lr, crit_plot, colour = target, shape = target,
                                 group = target)) +
    geom_line(linewidth = 0.9, na.rm = TRUE) +
    geom_point(size = 2.6, na.rm = TRUE) +
    geom_hline(yintercept = OFFC * 0.78, linetype = '22', colour = '#9aa0a6', linewidth = 0.4) +
    scale_x_log10(breaks = lrs_avail,
                  labels = function(x) format(x, drop0trailing = TRUE)) +
    scale_y_log10(breaks = c(widths_avail, OFFC),
                  labels = c(as.character(widths_avail), 'never')) +
    scale_colour_manual(values = c('single-degree' = OPT$sgdm, 'staircase' = CB$orange),
                        name = NULL) +
    scale_shape_manual(values = c('single-degree' = 16, 'staircase' = 17), name = NULL) +
    annotate('text', x = 0.004, y = OFFC * 0.92,
             label = 'not trainable', hjust = 0, vjust = 1,
             size = 2.5, colour = '#5f6368') +
    labs(x = 'learning rate', y = 'critical width',
         title = 'Target shift (~8× for staircase at low lr)') +
    paper_theme(9) +
    theme(legend.position = 'top',
          legend.key.size = unit(0.32, 'cm'),
          legend.text = element_text(size = 7.3),
          axis.text.x = element_text(size = 7.5))

  # ---- panel (d): measured optimizer control ---------------------------
  control_dir <- file.path(res_dir, 'sgdm_cliff')
  control_files <- list.files(
    control_dir, pattern = '^(adamw|muon)_pure3_.*\\.jsonl$', full.names = TRUE)
  control_rows <- bind_rows(lapply(control_files, function(f) {
    su <- read_last_summary(f)
    if (is.null(su)) return(NULL)
    tibble(
      optimizer = su$optimizer,
      lr = if (su$optimizer == 'muon') su$muon_lr else su$lr,
      width = su$d_model,
      seed = su$seed,
      success = as.numeric(su$final_fit_corr >= TAU)
    )
  })) %>% filter(lr %in% c(0.03, 0.3), width %in% c(32, 64, 128, 256))
  if (nrow(control_rows) != 48L || anyNA(control_rows) ||
      any(count(control_rows, optimizer, lr, width)$n != 3L))
    stop('B_cliff panel (d): expected 48 AdamW/Muon control runs (3 seeds per cell)')

  sgdm_control <- pure_df %>%
    filter(lr %in% c(0.03, 0.3), width %in% c(32, 64, 128, 256)) %>%
    transmute(optimizer = 'sgdm', lr, width, success_rate)
  opt_rates <- control_rows %>%
    group_by(optimizer, lr, width) %>%
    summarise(success_rate = mean(success), .groups = 'drop') %>%
    bind_rows(sgdm_control) %>%
    mutate(
      optimizer = factor(optimizer, levels = c('sgdm', 'adamw', 'muon'),
                         labels = c('SGDM', 'AdamW', 'Muon')),
      lr_lab = factor(sprintf('lr = %g', lr), levels = c('lr = 0.03', 'lr = 0.3'))
    )

  pD <- ggplot(opt_rates, aes(width, success_rate, colour = optimizer,
                              shape = optimizer, group = optimizer)) +
    geom_line(linewidth = 0.9) +
    geom_point(size = 2.5) +
    facet_wrap(~lr_lab, nrow = 1) +
    scale_x_log10(breaks = c(32, 64, 128, 256)) +
    scale_y_continuous(limits = c(0, 1), labels = percent_format(accuracy = 1)) +
    scale_colour_manual(values = c('SGDM' = OPT$sgdm, 'AdamW' = OPT$adamw,
                                   'Muon' = OPT$muon), name = NULL) +
    scale_shape_manual(values = c('SGDM' = 16, 'AdamW' = 17, 'Muon' = 15), name = NULL) +
    labs(x = 'hidden width', y = 'success rate',
         title = 'Measured optimizer control') +
    paper_theme(9) +
    theme(legend.position = 'top',
          legend.key.size = unit(0.32, 'cm'),
          legend.text = element_text(size = 7.3),
          axis.text.x = element_text(size = 7.2),
          strip.text = element_text(size = 7.5))

  cat('B_cliff: loaded criterion_check.json\n')
  cat('Panel a: SGDM pure cliff heatmap\n')
  cat('Panel b: criterion robustness\n')
  cat('Panel c: target structure shift\n')
  cat('Panel d: measured optimizer control\n')

  combo <- compose_B_four_panel(list(pA, pB, pC, pD), 'B_cliff', 7.2, 5.6, root)
  save_one(combo, 'B_cliff', w = 7.2, h = 5.6)
}

# =========================================================================
# B_wdcollapse: continuous weight-decay collapse of the grokking delay
#   (a) per-seed delay sweep (median + scatter)
#   (b) censoring changes response (OLS vs MLE interval vs MLE full)
#   (c) memorization vs generalization time decomposition
#   (d) level-means/design-imbalance sensitivity (balanced slope refit)
# Data: experiments/results/wd_sweep/summaries.csv,
#       experiments/revision2026/B/censored_slopes.json,
#       experiments/revision2026/B/balanced_slope_refit.json
# =========================================================================

make_B_wdcollapse <- function() {
  csv_f <- file.path(res_dir, 'wd_sweep', 'summaries.csv')
  raw <- read.csv(csv_f, stringsAsFactors = FALSE)
  dat <- raw %>%
    transmute(optimizer = optimizer,
              lambda = as.numeric(weight_decay),
              delay  = as.numeric(delay_ratio),
              acc    = as.numeric(final_test_acc)) %>%
    filter(!is.na(delay))
  cat(sprintf('B_wdcollapse: loaded %d runs; min test acc = %.3f\n', nrow(dat), min(dat$acc)))

  meds <- dat %>% group_by(optimizer, lambda) %>%
    summarise(med = median(delay), .groups = 'drop')
  cat('B_wdcollapse medians:\n'); print(meds %>% pivot_wider(names_from = optimizer, values_from = med))

  # ---- panel (a): per-seed delay sweep --------------------------------
  # pseudo-log x so lambda=0 sits left of 0.001
  px <- scale_x_continuous(
    trans  = scales::pseudo_log_trans(sigma = 0.0004),
    breaks = c(0, 0.003, 0.01, 0.03, 0.1, 0.3, 1),
    labels = c('0', '0.003', '0.01', '0.03', '0.1', '0.3', '1'))

  a0 <- meds %>% filter(optimizer == 'adamw', lambda == 0) %>% pull(med)
  a1 <- meds %>% filter(optimizer == 'adamw', lambda == 1) %>% pull(med)
  m0 <- meds %>% filter(optimizer == 'muon',  lambda == 0) %>% pull(med)

  pA <- ggplot() +
    geom_jitter(data = dat, aes(x = lambda, y = delay, colour = optimizer),
                width = 0, height = 0, alpha = 0.35, size = 1.5, shape = 16) +
    geom_line(data = meds, aes(x = lambda, y = med, colour = optimizer), linewidth = 1.3) +
    geom_point(data = meds, aes(x = lambda, y = med, colour = optimizer, shape = optimizer), size = 2.8) +
    px +
    scale_y_log10() +
    scale_colour_manual(values = c(adamw = OPT$adamw, muon = OPT$muon),
                        labels = c(adamw = 'AdamW', muon = 'Muon'), name = NULL) +
    scale_shape_manual(values = c(adamw = 16, muon = 17),
                       labels = c(adamw = 'AdamW', muon = 'Muon'), name = NULL) +
    annotate('text', x = 0.0004, y = a0 * 1.32,
             label = sprintf('AdamW: %.0f → %.0f', a0, a1), hjust = 0, size = 3, colour = 'black') +
    annotate('text', x = 0.0004, y = m0 * 0.62,
             label = 'Muon: flat (≈2)', hjust = 0, size = 3, colour = 'black') +
    labs(x = expression(paste('weight decay  ', lambda)),
         y = expression(T[grok]/T[mem]),
         title = 'Per-seed delay sweep') +
    paper_theme(9) +
    theme(legend.position = 'top')

  # ---- panel (b): censoring changes response --------------------------
  cens <- jsonlite::fromJSON(file.path(root, 'experiments', 'revision2026', 'B',
                                       'censored_slopes.json'), simplifyVector = FALSE)
  headline <- cens[['fp32 defloored (headline)']]
  cens_df <- tibble(
    estimator = c('OLS (n=9)', 'MLE interval (n=9)', 'MLE full (n=9+2 cens)'),
    slope = c(headline$ols$slope,
              headline$mle_interval$slope,
              headline$mle_full$slope),
    se = c(headline$ols$se,
           headline$mle_interval$se,
           headline$mle_full$se),
    n_obs = c(headline$ols$n,
              headline$mle_interval$n_obs,
              headline$mle_full$n_obs),
    n_cens = c(0, 0, headline$mle_full$n_right_censored)
  )
  cens_df$estimator <- factor(cens_df$estimator, levels = cens_df$estimator)
  cens_df$ci_lo <- cens_df$slope - 1.96 * cens_df$se
  cens_df$ci_hi <- cens_df$slope + 1.96 * cens_df$se

  pB <- ggplot(cens_df, aes(x = estimator, y = slope)) +
    geom_hline(yintercept = 0, linetype = '22', colour = '#9aa0a6', linewidth = 0.4) +
    geom_errorbar(aes(ymin = ci_lo, ymax = ci_hi), width = 0.2, linewidth = 0.8,
                  colour = CB$blue) +
    geom_point(size = 3.2, colour = CB$blue, shape = 16) +
    geom_text(aes(label = sprintf('%.2f ± %.2f', slope, se)),
              vjust = -1.2, size = 2.8, colour = '#1a1a1a') +
    labs(x = NULL, y = 'slope estimate',
         title = 'Censoring changes response (fp32 headline)') +
    paper_theme(9) +
    theme(axis.text.x = element_text(size = 7.2, angle = 20, hjust = 1))

  # ---- panel (c): endpoint decomposition ------------------------------
  # Decay moves T_grok, not T_mem
  js_files <- list.files(file.path(res_dir, 'wd_sweep'), pattern = '\\.jsonl$',
                         full.names = TRUE)
  ep <- bind_rows(lapply(js_files, function(f) {
    su <- read_last_summary(f)
    if (is.null(su) || is.null(su$grok_step) || is.null(su$memorize_step)) return(NULL)
    tibble(opt = su$optimizer, lam = as.numeric(su$weight_decay),
           T_mem = su$memorize_step, T_grok = su$grok_step)
  })) %>% filter(!is.na(T_mem), !is.na(T_grok))
  ep_long <- ep %>%
    mutate(lam_plot = ifelse(lam == 0, 5e-4, lam)) %>%
    pivot_longer(c(T_mem, T_grok), names_to = 'qty', values_to = 'step')

  pC <- ggplot(ep_long, aes(lam_plot, step, colour = qty)) +
    geom_point(alpha = 0.5, size = 1.5) +
    facet_wrap(~ ifelse(opt == 'adamw', 'AdamW', 'Muon'), nrow = 1) +
    scale_colour_manual(values = c(T_mem = CB$grey, T_grok = CB$blue),
                        labels = c(T_mem = expression(T[mem]), T_grok = expression(T[grok])),
                        name = NULL) +
    scale_x_log10(labels = label_scientific()) +
    scale_y_log10() +
    labs(x = expression(paste('weight decay  ', lambda)), y = 'step (log)',
         title = 'Endpoint decomposition (decay moves grok, not mem)') +
    paper_theme(9) +
    theme(legend.position = 'top',
          axis.text.x = element_text(size = 7, angle = 30, hjust = 1))

  # ---- panel (d): level-means/design-imbalance sensitivity ------------
  bal <- jsonlite::fromJSON(file.path(root, 'experiments', 'revision2026', 'B',
                                      'balanced_slope_refit.json'), simplifyVector = FALSE)
  # Compare pooled (unbalanced) vs balanced level-means for n=40 (four lambda)
  pooled_40 <- bal$pooled$four_lambda_n40
  balanced_40 <- bal$balanced$four_lambda_n40
  sens_df <- tibble(
    method = c('Pooled (n=40)', 'Balanced (n=40)'),
    slope = c(pooled_40$slope, balanced_40$slope),
    se = c(pooled_40$se, balanced_40$se),
    dof = c(pooled_40$dof, balanced_40$dof)
  )
  sens_df$method <- factor(sens_df$method, levels = sens_df$method)
  sens_df$ci_lo <- sens_df$slope - qt(0.975, sens_df$dof) * sens_df$se
  sens_df$ci_hi <- sens_df$slope + qt(0.975, sens_df$dof) * sens_df$se

  pD <- ggplot(sens_df, aes(x = method, y = slope)) +
    geom_hline(yintercept = 0, linetype = '22', colour = '#9aa0a6', linewidth = 0.4) +
    geom_errorbar(aes(ymin = ci_lo, ymax = ci_hi), width = 0.18, linewidth = 0.8,
                  colour = CB$vermillion) +
    geom_point(size = 3.2, colour = CB$vermillion, shape = 17) +
    geom_text(aes(label = sprintf('%.2f ± %.2f', slope, se)),
              vjust = -1.2, size = 2.8, colour = '#1a1a1a') +
    labs(x = NULL, y = 'slope estimate',
         title = 'Design-imbalance sensitivity (four-lambda)') +
    paper_theme(9) +
    theme(axis.text.x = element_text(size = 7.8))

  cat('Panel a: per-seed delay sweep\n')
  cat('Panel b: censoring analysis (fp32 headline)\n')
  cat('Panel c: endpoint decomposition\n')
  cat('Panel d: balanced vs pooled slope\n')

  combo <- compose_B_four_panel(list(pA, pB, pC, pD), 'B_wdcollapse', 7.2, 5.4, root)
  save_one(combo, 'B_wdcollapse', w = 7.2, h = 5.4)
}

# =========================================================================
# B_objsharp: on-testbed sharpness across objective x optimizer (mod-add p=97)
#   grouped bars: peak sharpness and at-grok sharpness, per {softmax, StableMax, prob-MSE} x {AdamW, Muon}
#   StableMax-AdamW at-grok = 1 surviving (grokking) seed -> existence/spread framing
# Data: experiments/results/objective_eos/*.jsonl  (_summary fields)
# =========================================================================

make_B_objsharp <- function() {
  obj_dir <- file.path(res_dir, 'objective_eos')
  files <- list.files(obj_dir, pattern = '\\.jsonl$', full.names = TRUE)

  rows <- bind_rows(lapply(files, function(f) {
    # objective_eos writes the summary as a flat record flagged "_summary": true,
    # so the fields live at the top level (not nested under _summary).
    lines <- readLines(f, warn = FALSE); lines <- lines[nzchar(trimws(lines))]
    if (!length(lines)) return(NULL)
    txt <- gsub('\\bNaN\\b', 'null', lines[length(lines)])
    su  <- tryCatch(jsonlite::fromJSON(txt), error = function(e) NULL)
    if (is.null(su) || is.null(su[['head']])) return(NULL)
    tibble(
      head   = su[['head']],
      opt    = su[['optimizer']],
      seed   = su[['seed']],
      peak   = as.numeric(su[['sharpness_max']]    %||% NA_real_),
      atgrok = as.numeric(su[['sharpness_at_grok']] %||% NA_real_),
      acc    = as.numeric(su[['final_test_acc']]   %||% NA_real_),
      grok   = su[['grok_step']]
    )
  }))
  rows$grokked <- !sapply(rows$grok, is.null) & !is.na(rows$acc) & rows$acc > 0.9
  cat(sprintf('B_objsharp: loaded %d runs\n', nrow(rows)))

  HEAD_LAB <- c(softmax = 'softmax', stablemax = 'StableMax', mse = 'prob-MSE')
  rows <- rows %>% filter(head %in% names(HEAD_LAB)) %>%
    mutate(head_lab = factor(HEAD_LAB[head], levels = unname(HEAD_LAB)),
           opt_lab  = factor(ifelse(opt == 'adamw', 'AdamW', 'Muon'), levels = c('AdamW', 'Muon')),
           cell = paste(opt_lab, head_lab))

  # peak: all seeds; at-grok: only grokking seeds
  peak_med <- rows %>% filter(!is.na(peak)) %>%
    group_by(head_lab, opt_lab) %>%
    summarise(med = median(peak), nn = n(), .groups = 'drop') %>% mutate(metric = 'peak')
  atg_med <- rows %>% filter(grokked, !is.na(atgrok)) %>%
    group_by(head_lab, opt_lab) %>%
    summarise(med = median(atgrok), nn = n(), .groups = 'drop') %>% mutate(metric = 'at grok')

  bars <- bind_rows(peak_med, atg_med) %>%
    mutate(metric = factor(metric, levels = c('peak', 'at grok')))
  pts <- bind_rows(
    rows %>% filter(!is.na(peak))   %>% transmute(head_lab, opt_lab, metric = 'peak',    val = peak),
    rows %>% filter(grokked, !is.na(atgrok)) %>% transmute(head_lab, opt_lab, metric = 'at grok', val = atgrok)
  ) %>% mutate(metric = factor(metric, levels = c('peak', 'at grok')))

  cat('B_objsharp point values:\n'); print(bars %>% arrange(opt_lab, head_lab, metric))

  # Sharpness spans ~6 decades (peak down to near-zero at-grok), so a bar chart on a
  # log axis is misleading (bars draw from an arbitrary baseline). Use a dumbbell:
  # each objective gets a peak point and an at-grok point joined by a thin segment,
  # showing the sharpen-then-relax drop directly. Per-seed points overlaid.
  FLOOR <- 1e-5
  bars <- bars %>% mutate(med_plot = pmax(med, FLOOR))
  pts  <- pts  %>% mutate(val_plot = pmax(val, FLOOR))

  facet_panel <- function(opt_sel) {
    bsub <- bars %>% filter(opt_lab == opt_sel)
    psub <- pts  %>% filter(opt_lab == opt_sel)
    seg  <- bsub %>% select(head_lab, metric, med_plot) %>%
      tidyr::pivot_wider(names_from = metric, values_from = med_plot)
    # mark StableMax at-grok n=1 (AdamW) for existence framing
    note <- bsub %>% filter(head_lab == 'StableMax', metric == 'at grok')
    ggplot() +
      geom_segment(data = seg, aes(x = head_lab, xend = head_lab, y = peak, yend = `at grok`),
                   colour = '#9aa0a6', linewidth = 0.6) +
      geom_point(data = psub, aes(x = head_lab, y = val_plot, colour = metric),
                 size = 1.1, alpha = 0.45, shape = 16,
                 position = position_nudge(x = 0.0)) +
      geom_point(data = bsub, aes(x = head_lab, y = med_plot, colour = metric),
                 size = 3.2, shape = 18) +
      # NOTE: StableMax-AdamW at-grok rests on a single surviving (grokking) seed
      # (n=1); this caveat is stated in the caption rather than as a one-off,
      # asymmetric in-panel label (per the figure style spec).
      scale_colour_manual(values = c('peak' = CB$blue, 'at grok' = CB$orange), name = NULL) +
      scale_y_log10(labels = label_number(drop0trailing = TRUE),
                    limits = c(FLOOR, 3000),
                    breaks = c(1e-5, 1e-3, 1e-1, 10, 1000)) +
      labs(x = NULL, y = expression(lambda[max]*' (Hessian)'),
           title = as.character(opt_sel)) +
      paper_theme(9) +
      theme(axis.text.x = element_text(size = 7.8))
  }

  pA <- facet_panel('AdamW')
  pB <- facet_panel('Muon')

  # (c) sharpness-delay correlation: peak sharpness vs grok step per run (the
  #     objective-sharpness negative control — no monotone relation to claim)
  cc <- rows %>% filter(!is.na(peak), grokked) %>%
    mutate(grok_step = as.numeric(grok))
  rho <- suppressWarnings(cor.test(cc$peak, cc$grok_step, method = 'spearman',
                                   exact = FALSE))
  pC <- ggplot(cc, aes(peak, grok_step, colour = head_lab, shape = opt_lab)) +
    geom_point(size = 2.0, alpha = 0.8) +
    scale_x_log10(labels = label_number(drop0trailing = TRUE)) +
    scale_y_log10() +
    scale_colour_manual(values = c(softmax = CB$blue, StableMax = CB$vermillion,
                                   `prob-MSE` = CB$orange), name = NULL) +
    scale_shape_manual(values = c(AdamW = 16, Muon = 17), name = NULL) +
    labs(x = expression('peak' * lambda[max]), y = 'grok step (log)',
         title = sprintf('Sharpness vs delay (Spearman rho = %.2f, p = %.2f)',
                         unname(rho$estimate), rho$p.value)) +
    paper_theme(9) +
    theme(legend.position = 'top')

  # (d) per-cell seed counts: the n behind every point (StableMax-AdamW at-grok
  #     is n = 1 — existence framing, stated here rather than as a one-off label)
  nd <- bind_rows(
    rows %>% filter(!is.na(peak)) %>% count(head_lab, opt_lab, name = 'n') %>%
      mutate(metric = 'peak'),
    rows %>% filter(grokked, !is.na(atgrok)) %>% count(head_lab, opt_lab, name = 'n') %>%
      mutate(metric = 'at grok')) %>%
    mutate(metric = factor(metric, levels = c('peak', 'at grok')))
  pD <- ggplot(nd, aes(head_lab, n, fill = metric)) +
    geom_col(position = position_dodge(width = 0.72), width = 0.62,
             colour = 'white', linewidth = 0.2) +
    geom_text(aes(label = n, group = metric),
              position = position_dodge(width = 0.72), vjust = -0.4, size = 2.8) +
    scale_y_continuous(expand = expansion(mult = c(0.02, 0.18))) +
    facet_wrap(~ opt_lab, nrow = 1) +
    scale_fill_manual(values = c('peak' = CB$blue, 'at grok' = CB$orange), name = NULL) +
    labs(x = NULL, y = 'seeds',
         title = 'Seeds per cell (at-grok = grokking only)') +
    paper_theme(9) +
    theme(axis.text.x = element_text(size = 7.8, angle = 20, hjust = 1),
          legend.position = 'top')

  combo <- ((pA | pB) / (pC | pD)) +
    plot_annotation(
      tag_levels = 'a', tag_prefix = '(', tag_suffix = ')',
      theme = theme(plot.tag = element_text(face = 'bold', size = 11),
                    plot.tag.position = c(0.02, 0.98))
    ) & theme(legend.position = 'top')

  save_one(combo, 'B_objsharp', w = 7.2, h = 5.4)
}

# =========================================================================
cat('\n=== Paper B new figures ===\n\n')
errors <- character(0)

result_cliff <- tryCatch({
  make_B_cliff()
  NULL
}, error = function(e) {
  msg <- sprintf('ERROR B_cliff: %s', conditionMessage(e))
  cat(msg, '\n')
  msg
})
if (!is.null(result_cliff)) errors <- c(errors, result_cliff)

result_wdcollapse <- tryCatch({
  make_B_wdcollapse()
  NULL
}, error = function(e) {
  msg <- sprintf('ERROR B_wdcollapse: %s', conditionMessage(e))
  cat(msg, '\n')
  msg
})
if (!is.null(result_wdcollapse)) errors <- c(errors, result_wdcollapse)

result_objsharp <- tryCatch({
  make_B_objsharp()
  NULL
}, error = function(e) {
  msg <- sprintf('ERROR B_objsharp: %s', conditionMessage(e))
  cat(msg, '\n')
  msg
})
if (!is.null(result_objsharp)) errors <- c(errors, result_objsharp)

cat('\n=== Done ===\n')

if (length(errors) > 0) {
  cat('\n=== ERRORS ENCOUNTERED ===\n')
  for (err in errors) cat(err, '\n')
  quit(status = 1, save = 'no')
}
