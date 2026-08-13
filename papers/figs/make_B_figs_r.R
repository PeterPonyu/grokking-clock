#!/usr/bin/env Rscript
# Professional R/ggplot2 renderer for Paper B figures (9 panels).
# Reads the SAME data sources as the Python generators.
# Writes PNG to papers/figs/<name>.png via ragg 300dpi,
#   SVG to papers/figs/evidence_r/<name>.svg via svglite.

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
  library(svglite)
})

root    <- normalizePath(file.path(getwd()))
fig_dir <- file.path(root, 'papers', 'figs')
evid    <- file.path(root, 'papers', 'figs', 'evidence_r')
res_dir <- file.path(root, 'experiments', 'results')
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(evid,    showWarnings = FALSE, recursive = TRUE)
source(file.path(fig_dir, "fig_pipeline.R"))
source(file.path(fig_dir, "B_panel_contract.R"))

# ---- shared style -------------------------------------------------------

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

# Colourblind-safe palette (matches figstyle.py CB)
CB <- list(
  blue      = '#1f77b4',
  vermillion = '#d62728',
  orange    = '#ff7f0e',
  green     = '#2ca02c',
  purple    = '#9467bd',
  grey      = '#7f7f7f'
)
OPT <- list(adamw = '#2166ac', muon = '#d73027')
PREC <- list(fp32 = '#1f77b4', fp64 = '#ff7f0e', bf16 = '#2ca02c')
LOSS_COL <- list(ce = '#1f77b4', mse = '#d62728')

save_both <- function(p, name, w = 5.0, h = 3.6) {
  png_path <- file.path(fig_dir, paste0(name, '.png'))
  svg_path <- file.path(evid,    paste0(name, '.svg'))
  ragg::agg_png(png_path, width = w, height = h, units = 'in', res = 300, scaling = 1)
  print(p)
  dev.off()
  svglite::svglite(svg_path, width = w, height = h)
  print(p)
  dev.off()
  emit_vector(p, name, w, h)
  cat('saved', png_path, '\n')
}

# ---- helper: read JSONL -------------------------------------------------

read_jsonl <- function(path) {
  lines <- readLines(path, warn = FALSE)
  lines <- lines[nzchar(trimws(lines))]
  lapply(lines, function(l) tryCatch(jsonlite::fromJSON(l, simplifyVector = TRUE),
                                     error = function(e) NULL))
}

# Extract _meta, _summary, history from a JSONL list
parse_eos_jsonl <- function(recs) {
  meta  <- NULL; summ <- NULL; hist <- list()
  for (r in recs) {
    if (is.null(r)) next
    if (!is.null(r[['_meta']]))     meta <- r[['_meta']]
    else if (!is.null(r[['_summary']])) summ <- r[['_summary']]
    else if (!is.null(r[['step']])) hist[[length(hist)+1]] <- r
  }
  list(meta = meta, summ = summ, hist = hist)
}

# =========================================================================
# B_case: bf16 vs fp32 softmax AdamW final weight norm vs lambda
# Data: experiments/results/grok_numerics/*.jsonl  (_summary fields)
# =========================================================================

make_B_case <- function() {
  grok_dir <- file.path(res_dir, 'grok_numerics')
  files    <- list.files(grok_dir, pattern = '\\.jsonl$', full.names = TRUE)

  # ---- (a) endpoint scatter: final ||w|| vs lambda --------------------
  rows <- bind_rows(lapply(files, function(f) {
    recs <- read_jsonl(f)
    summ <- NULL
    for (r in recs) {
      if (!is.null(r) && !is.null(r[['_summary']])) { summ <- r[['_summary']]; break }
    }
    if (is.null(summ)) return(NULL)
    tibble(
      dtype    = summ[['dtype']],
      head     = summ[['head']],
      optimizer = summ[['optimizer']],
      wd       = as.numeric(summ[['weight_decay']]),
      wn       = as.numeric(summ[['final_wn_total']]),
      seed     = summ[['seed']]
    )
  }))

  cat(sprintf('B_case: loaded %d summaries\n', nrow(rows)))

  dat <- rows %>%
    filter(head == 'softmax', optimizer == 'adamw',
           dtype %in% c('bf16', 'fp32'), !is.na(wn), !is.na(wd))

  YTOP <- 80.0

  # per-seed points (clipped)
  pts  <- dat %>% filter(wn <= YTOP)
  # medians
  meds <- dat %>% group_by(dtype, wd) %>% summarise(med = median(wn), .groups = 'drop')

  # fp32 median line: exclude wd=0 from line (keep separate dot)
  meds_fp32_line <- meds %>% filter(dtype == 'fp32', wd > 0, med <= YTOP)
  meds_fp32_dot0 <- meds %>% filter(dtype == 'fp32', wd == 0, med <= YTOP)
  meds_bf16      <- meds %>% filter(dtype == 'bf16', med <= YTOP)

  # annotation values
  bf16_at_0 <- meds %>% filter(dtype == 'bf16', wd == 0) %>% pull(med)
  bf16_at_1 <- meds %>% filter(dtype == 'bf16', wd == 1) %>% pull(med)
  fp32_at_1 <- meds %>% filter(dtype == 'fp32', wd == 1) %>% pull(med)
  if (!length(bf16_at_0) || !length(bf16_at_1) || !length(fp32_at_1))
    stop("B_case: bf16/fp32 final-weight-norm median missing -- data not loaded; refusing to render with placeholder annotations")

  n_off <- nrow(dat %>% filter(dtype == 'fp32', wn > YTOP))

  pA <- ggplot() +
    # bf16 scatter
    geom_point(data = pts %>% filter(dtype == 'bf16'),
               aes(x = wd, y = wn), colour = CB$green, alpha = 0.55, size = 1.8, shape = 16) +
    # fp32 scatter (clipped)
    geom_point(data = pts %>% filter(dtype == 'fp32'),
               aes(x = wd, y = wn), colour = CB$blue, alpha = 0.55, size = 1.8, shape = 15) +
    # bf16 median line
    geom_line(data = meds_bf16, aes(x = wd, y = med), colour = CB$green, linewidth = 1.4) +
    geom_point(data = meds_bf16, aes(x = wd, y = med), colour = CB$green, size = 3, shape = 16) +
    # fp32 median line (wd > 0 only)
    geom_line(data = meds_fp32_line, aes(x = wd, y = med), colour = CB$blue, linewidth = 1.4) +
    geom_point(data = meds_fp32_line, aes(x = wd, y = med), colour = CB$blue, size = 3, shape = 15) +
    geom_point(data = meds_fp32_dot0, aes(x = wd, y = med), colour = CB$blue, size = 3.5, shape = 15) +
    # Annotations
    annotate('text', x = 0.02, y = 66,
             label = sprintf('bf16 flat: %.0f→%.0f', bf16_at_0, bf16_at_1),
             hjust = 0, vjust = 1, size = 3, colour = 'black') +
    annotate('text', x = 0.02, y = 10,
             label = sprintf('fp32 falls to %.0f%s', fp32_at_1,
                             if (n_off > 0) sprintf('\n(%d seeds off-scale)', n_off) else ''),
             hjust = 0, vjust = 0, size = 2.8, colour = 'black', lineheight = 0.95) +
    scale_x_continuous(trans = scales::pseudo_log_trans(sigma = 0.005),
                       breaks = c(0, 0.01, 0.1, 1), labels = c('0', '0.01', '0.1', '1')) +
    scale_y_continuous(limits = c(0, YTOP)) +
    labs(
      x = expression(paste('weight decay  ', lambda)),
      y = expression(paste('final  ||w||'[2], ' (total)')),
      title = 'Final weight norm vs λ'
    ) +
    # manual legend via annotate (avoids "Ignoring unknown labels" from unused aes scales)
    annotate('point', x = 0.0012, y = 78.5, colour = CB$green, size = 2.6, shape = 16) +
    annotate('text',  x = 0.0028, y = 78.5, label = 'bf16 median', hjust = 0, size = 2.6, colour = CB$green) +
    annotate('point', x = 0.0012, y = 72.0, colour = CB$blue, size = 2.6, shape = 15) +
    annotate('text',  x = 0.0028, y = 72.0, label = 'fp32 median (λ>0)', hjust = 0, size = 2.6, colour = CB$blue) +
    paper_theme(9) +
    theme(legend.position = 'none')

  # ---- (b) master-weight rescue: bf16 with fp32 master weights restores decay
  mw_dir <- file.path(res_dir, 'grok_numerics_masterweight')
  mw_rows <- bind_rows(lapply(list.files(mw_dir, pattern = '\\.jsonl$',
                                         full.names = TRUE), function(f) {
    recs <- read_jsonl(f)
    summ <- NULL
    for (r in recs) {
      if (!is.null(r) && !is.null(r[['_summary']])) { summ <- r[['_summary']]; break }
    }
    if (is.null(summ)) return(NULL)
    tibble(dtype = summ[['dtype']], wd = as.numeric(summ[['weight_decay']]),
           wn = as.numeric(summ[['final_wn_total']]), seed = summ[['seed']])
  }))
  rescue <- bind_rows(
    dat %>% mutate(arm = ifelse(dtype == 'bf16', 'bf16 (no master)', 'fp32')),
    mw_rows %>% filter(!is.na(wn)) %>% mutate(arm = 'bf16 + fp32 master'))
  arm_cols <- c('bf16 (no master)' = CB$green, 'fp32' = CB$blue,
                'bf16 + fp32 master' = CB$orange)
  resc_med <- rescue %>% group_by(arm, wd) %>%
    summarise(med = median(wn), .groups = 'drop')
  pB <- ggplot(resc_med, aes(wd, med, colour = arm, group = arm)) +
    geom_line(linewidth = 1.2) + geom_point(size = 2.6) +
    scale_colour_manual(values = arm_cols, name = NULL) +
    scale_x_continuous(trans = scales::pseudo_log_trans(sigma = 0.005),
                       breaks = c(0, 0.01, 0.1, 1), labels = c('0', '0.01', '0.1', '1')) +
    coord_cartesian(ylim = c(0, YTOP)) +
    labs(x = expression(paste('weight decay  ', lambda)),
         y = expression(paste('final  ||w||'[2], ' (total)')),
         title = 'fp32 master weights restore decay') +
    paper_theme(9) +
    theme(legend.position = 'top')

  # ---- (c) measured fraction of decay updates that survives bf16 rounding
  decay_f <- file.path(
    root, 'repos', 'grokking-clock', 'experiments', 'revision2026', 'B',
    'sb25_bf16_decay_deletion.json')
  if (!file.exists(decay_f))
    stop('B_case panel (c): FineWeb bf16 decay-deletion aggregate is missing')

  decay <- jsonlite::fromJSON(decay_f, simplifyVector = FALSE)
  repr_dat <- bind_rows(lapply(decay$cells, function(cell) {
    zero_frac <- as.numeric(unlist(cell$zero_frac_final_per_seed, use.names = FALSE))
    tibble(
      arm = cell$arm,
      wd = as.numeric(cell$lam),
      seed = seq_along(zero_frac) - 1L,
      representable = 1 - zero_frac
    )
  }))
  if (!identical(as.integer(decay$n_runs), 30L) || nrow(repr_dat) != 30L ||
      anyNA(repr_dat) || any(repr_dat$representable < 0 | repr_dat$representable > 1) ||
      !setequal(repr_dat$arm, c('bf16pure', 'bf16master')))
    stop('B_case panel (c): malformed FineWeb decay-deletion aggregate')

  repr_cols <- c(bf16pure = CB$green, bf16master = CB$orange)
  repr_labels <- c(bf16pure = 'pure bf16', bf16master = 'bf16 + fp32 master')
  pC <- ggplot(repr_dat, aes(x = wd, y = representable, colour = arm, group = arm)) +
    geom_point(aes(group = interaction(arm, seed)), alpha = 0.45, size = 1.7,
               position = position_jitter(width = 0.015, height = 0, seed = 19)) +
    stat_summary(fun = median, geom = 'line', linewidth = 1.3) +
    stat_summary(fun = median, geom = 'point', size = 2.7) +
    scale_colour_manual(values = repr_cols, labels = repr_labels, name = NULL) +
    scale_x_log10(breaks = c(0.03, 0.1, 0.3, 1, 3)) +
    scale_y_continuous(labels = scales::percent_format(), limits = c(0, 1.02)) +
    labs(x = expression(paste('weight decay  ', lambda)),
         y = 'measured representable fraction',
         title = 'Effective decay in FineWeb pretraining') +
    paper_theme(9) +
    theme(legend.position = 'top')

  # ---- (d) seed outcomes: per-seed final norms at lambda=1 across three arms
  strip <- rescue %>% filter(wd == 1)
  pD <- ggplot(strip, aes(arm, wn, colour = arm)) +
    stat_summary(fun = median, geom = 'crossbar', width = 0.45, colour = '#1a1a1a') +
    geom_point(position = position_jitter(width = 0.06, height = 0, seed = 17),
               size = 2.2, alpha = 0.85, show.legend = FALSE) +
    scale_colour_manual(values = arm_cols, guide = 'none') +
    coord_cartesian(ylim = c(0, YTOP)) +
    labs(x = NULL, y = expression(paste('final  ||w||'[2], ' (total)')),
         title = 'Seed consistency at λ = 1') +
    paper_theme(9) +
    # legend dedup: identical colours/labels to (b)'s collected legend
    theme(axis.text.x = element_text(angle = 35, hjust = 1, size = 7),
          legend.position = 'none')

  combo <- compose_B_four_panel(list(pA, pB, pC, pD), 'B_case', 7.2, 5.6, root)

  save_both(combo, 'B_case', w = 7.2, h = 5.6)
}

# =========================================================================
# B_eos: 2-panel  (a) lambda_max trajectories  (b) sharpness ratio bar chart
# Data: experiments/results/eos_tiny/*.jsonl + eos_tiny_ultragoal_replicates/*.jsonl
#       experiments/results/figures-018/eos_sharpness_verdict.json
# =========================================================================

make_B_eos <- function() {
  eos_dir   <- file.path(res_dir, 'eos_tiny')
  repl_dir  <- file.path(res_dir, 'eos_tiny_ultragoal_replicates')
  verdict_f <- file.path(res_dir, 'figures-018', 'eos_sharpness_verdict.json')

  # load all eos_tiny runs
  all_files <- c(
    list.files(eos_dir,  pattern = '\\.jsonl$', full.names = TRUE),
    list.files(repl_dir, pattern = '\\.jsonl$', full.names = TRUE)
  )
  all_runs <- lapply(all_files, function(f) {
    recs <- read_jsonl(f)
    p    <- parse_eos_jsonl(recs)
    if (is.null(p$meta) || length(p$hist) < 4) return(NULL)
    p
  })
  all_runs <- Filter(Negate(is.null), all_runs)
  cat(sprintf('B_eos: loaded %d eos runs\n', length(all_runs)))

  # Panel A: base subset lr=0.002, L2, k=3, temp=1.0
  base_runs <- Filter(function(r)
    isTRUE(r$meta$lr == 0.002) && isTRUE(r$meta$n_layers == 2) &&
    isTRUE((r$meta$k %||% 3) == 3) && isTRUE((r$meta$attn_temp %||% 1.0) == 1.0),
    all_runs)
  large_ce  <- Filter(function(r)
    isTRUE(r$meta$lr == 0.05) && isTRUE(r$meta$n_layers == 2) &&
    isTRUE((r$meta$k %||% 3) == 3) && isTRUE((r$meta$attn_temp %||% 1.0) == 1.0) &&
    isTRUE((r$meta$loss_type %||% 'ce') == 'ce'),
    all_runs)
  large_mse <- Filter(function(r)
    isTRUE(r$meta$lr == 0.05) && isTRUE(r$meta$n_layers == 2) &&
    isTRUE((r$meta$k %||% 3) == 3) && isTRUE((r$meta$attn_temp %||% 1.0) == 1.0) &&
    isTRUE((r$meta$loss_type %||% 'ce') == 'mse'),
    all_runs)

  cat(sprintf('  base=%d  large_ce=%d  large_mse=%d\n', length(base_runs), length(large_ce), length(large_mse)))

  # Build trajectory tibble for panel A — include run_id for proper grouping
  traj_rows <- bind_rows(lapply(seq_along(base_runs), function(i) {
    r  <- base_runs[[i]]
    lt <- r$meta$loss_type %||% 'ce'
    bind_rows(lapply(r$hist, function(h) tibble(run_id = i, loss = lt, step = h$step, lambda_max = h$lambda_max)))
  }))
  # large-lr trajectories (dotted overlay)
  large_all <- c(
    lapply(large_ce,  function(r) list(run = r, lt = 'ce')),
    lapply(large_mse, function(r) list(run = r, lt = 'mse'))
  )
  traj_large <- if (length(large_all)) {
    bind_rows(lapply(seq_along(large_all), function(i) {
      r  <- large_all[[i]]$run
      lt <- large_all[[i]]$lt
      bind_rows(lapply(r$hist, function(h)
        tibble(run_id = 1000L + i, loss = lt, step = h$step, lambda_max = h$lambda_max)))
    }))
  } else tibble(run_id = integer(), loss = character(), step = numeric(), lambda_max = numeric())

  pA <- ggplot() +
    geom_line(data = traj_rows,
              aes(x = step, y = lambda_max, colour = loss, group = run_id),
              alpha = 0.5, linewidth = 0.8) +
    geom_hline(yintercept = 2 / 0.002, colour = '#111', linetype = 'dashed', linewidth = 0.9) +
    geom_hline(yintercept = 2 / 0.05,  colour = '#888', linetype = 'dotted', linewidth = 0.8) +
    {if (nrow(traj_large) > 0)
      geom_line(data = traj_large,
                aes(x = step, y = lambda_max, colour = loss, group = run_id),
                alpha = 0.35, linewidth = 0.6, linetype = 'dotted')} +
    scale_colour_manual(values = c(ce = LOSS_COL$ce, mse = LOSS_COL$mse),
                        labels = c(ce = 'CE', mse = 'MSE'), name = 'loss') +
    annotate('text', x = max(traj_rows$step, na.rm = TRUE) * 0.12, y = 2/0.002 * 1.15,
             label = '— 2/η (η=0.002)', hjust = 0, size = 2.8, colour = '#111') +
    annotate('text', x = max(traj_rows$step, na.rm = TRUE) * 0.12, y = 2/0.002 * 0.72,
             label = '··· 2/η (η=0.05)', hjust = 0, size = 2.8, colour = '#1a1a1a') +
    labs(x = 'training step', y = expression(lambda[max]*' (Hessian)'),
         title = 'λ<sub>max</sub> trajectories') +
    paper_theme(9)

  # Panel B: sharpness ratio bar chart from figures-018 verdict JSON
  verdict <- jsonlite::fromJSON(verdict_f)
  cells   <- verdict$by_cell
  cell_df <- tibble(
    cell  = names(cells),
    ratio = sapply(cells, function(x) x$ratio_max_to_2eta_med),
    opt   = ifelse(grepl('^adamw', names(cells)), 'AdamW', 'Muon')
  ) %>%
    mutate(
      label = gsub('adamw_', 'AdamW\n', cell) %>%
              gsub('muon_', 'Muon\n', .) %>%
              gsub('softmax', 'Softmax', .) %>%
              gsub('mse', 'MSE', .) %>%
              gsub('stablemax', 'StableMax', .)
    )

  cat('Panel B data:\n')
  print(cell_df %>% select(cell, ratio))

  # Ratios span 0.006-0.191 (all far below the 2/eta clamp at ratio=1). The y=1 reference
  # line previously inflated the range and crushed every bar into the bottom ~18%; replace
  # it with a tight axis and a text note so the 29x spread across cells is legible.
  pB <- ggplot(cell_df, aes(x = reorder(label, -ratio), y = ratio, fill = opt)) +
    geom_col(alpha = 0.82, colour = '#1f2937', linewidth = 0.25) +
    geom_text(aes(label = sprintf('%.3f', ratio)), vjust = -0.35, size = 2.8) +
    scale_fill_manual(values = c(AdamW = OPT$adamw, Muon = OPT$muon), name = 'optimizer') +
    scale_y_continuous(limits = c(0, 0.22), expand = expansion(mult = c(0, 0.02))) +
    annotate('text', x = nrow(cell_df) * 0.98, y = 0.21,
             label = 'all ≪ 2/η clamp (ratio=1)', hjust = 1, size = 2.9, colour = '#111') +
    labs(x = NULL, y = expression(lambda[max] / (2/eta) * ' median'),
         title = 'Sharpness ratio per cell') +
    paper_theme(9) +
    theme(axis.text.x = element_text(size = 7, angle = 50, hjust = 1))

  # Panel C: optimizer-objective interaction: per-run peak ratios split by BOTH
  run_ratios <- bind_rows(lapply(all_runs, function(r) {
    lmax <- sapply(r$hist, function(h) h$lambda_max)
    lmax <- lmax[is.finite(lmax)]
    if (!length(lmax)) return(NULL)
    opt <- r$meta$optimizer %||% 'adamw'
    tibble(loss = r$meta$loss_type %||% 'ce',
           optimizer = opt,
           lr   = r$meta$lr,
           ratio = max(lmax) / (2 / r$meta$lr))
  }))
  run_ratios <- run_ratios %>%
    mutate(opt_lab = ifelse(optimizer == 'adamw', 'AdamW', 'Muon'),
           loss_lab = toupper(loss),
           cell = paste0(opt_lab, '\n', loss_lab))

  pC <- ggplot(run_ratios, aes(cell, ratio, colour = loss)) +
    stat_summary(fun = median, geom = 'crossbar', width = 0.45, colour = '#1a1a1a') +
    geom_point(position = position_jitter(width = 0.07, height = 0, seed = 19),
               size = 1.8, alpha = 0.75, show.legend = FALSE) +
    scale_colour_manual(values = c(ce = LOSS_COL$ce, mse = LOSS_COL$mse),
                        labels = c(ce = 'CE', mse = 'MSE'), guide = 'none') +
    labs(x = NULL, y = expression('peak' * lambda[max] / (2/eta)),
         title = 'Optimizer-objective split') +
    paper_theme(9) +
    theme(axis.text.x = element_text(size = 7, angle = 45, hjust = 1))

  # Panel D: learning-rate sensitivity: finite-sharpness readout rate by lr and loss
  #          (from the 84-cell dense sweep or lr-neighbor experiments)
  dense_f <- file.path(res_dir, 'figures-deepcheck', 'b_eos_dense_summary.json')
  if (file.exists(dense_f)) {
    dense <- jsonlite::fromJSON(dense_f)
    d_df <- as.data.frame(dense$rows) %>%
      mutate(finite_rate = finite / n, loss_lab = toupper(loss))
    pD <- ggplot(d_df, aes(factor(lr), finite_rate, fill = loss_lab)) +
      geom_col(position = position_dodge(width = 0.75), width = 0.68, colour = NA) +
      # loss colours are already legended by (a)'s 'loss' guide: suppress the
      # duplicate so (d)'s title keeps its row clear
      scale_fill_manual(values = c(CE = LOSS_COL$ce, MSE = LOSS_COL$mse), name = NULL,
                        guide = 'none') +
      coord_cartesian(ylim = c(0, 1.05)) +
      labs(x = 'learning rate', y = 'finite sharpness rate',
           title = sprintf('Learning-rate sensitivity (%d cells)', dense$n_cells)) +
      paper_theme(9) +
      theme(axis.text.x = element_text(size = 7.5, angle = 35, hjust = 1),
            legend.position = 'top')
  } else {
    # Fallback: per-lr trajectory count if dense summary missing
    lr_counts <- traj_rows %>% group_by(lr, loss) %>% summarise(n = n_distinct(run_id), .groups = 'drop')
    pD <- ggplot(lr_counts, aes(factor(lr), n, fill = loss)) +
      geom_col(position = position_dodge(width = 0.75), width = 0.68) +
      scale_fill_manual(values = c(ce = LOSS_COL$ce, mse = LOSS_COL$mse), name = NULL,
                        guide = 'none') +
      labs(x = 'learning rate', y = 'run count',
           title = 'Learning-rate coverage') +
      paper_theme(9) +
      theme(axis.text.x = element_text(size = 7.5, angle = 35, hjust = 1))
  }

  combo <- compose_B_four_panel(list(pA, pB, pC, pD), 'B_eos', 7.2, 5.6, root)
  save_both(combo, 'B_eos', w = 7.2, h = 5.6)
}

`%||%` <- function(x, y) if (is.null(x) || length(x) == 0) y else x

# =========================================================================
# B_eos_traj: 2x3 grid of lambda_max trajectories per learning rate
# Data: same eos_tiny files (analyze_eos.py fig_eos_lambda_traj.png)
# =========================================================================

make_B_eos_traj <- function() {
  eos_dir <- file.path(res_dir, 'eos_tiny')
  repl_dir <- file.path(res_dir, 'eos_tiny_ultragoal_replicates')
  all_files <- c(
    list.files(eos_dir,  pattern = '\\.jsonl$', full.names = TRUE),
    list.files(repl_dir, pattern = '\\.jsonl$', full.names = TRUE)
  )

  all_runs <- lapply(all_files, function(f) {
    recs <- read_jsonl(f)
    p    <- parse_eos_jsonl(recs)
    if (is.null(p$meta) || length(p$hist) < 4) return(NULL)
    p
  })
  all_runs <- Filter(Negate(is.null), all_runs)

  # base subset: k=3, temp=1.0, n_layers=2 (as in the Python fig_eos_lambda_traj.png)
  base_runs <- Filter(function(r)
    isTRUE((r$meta$k %||% 3) == 3) && isTRUE((r$meta$attn_temp %||% 1.0) == 1.0) &&
    isTRUE(r$meta$n_layers == 2),
    all_runs)

  # Collect trajectories
  traj_df <- bind_rows(lapply(seq_along(base_runs), function(i) {
    r  <- base_runs[[i]]
    lt <- r$meta$loss_type %||% 'ce'
    lr <- r$meta$lr
    bind_rows(lapply(r$hist, function(h)
      tibble(run_id = i, lr = lr, loss = lt, step = h$step, lambda_max = h$lambda_max)
    ))
  }))
  # Force both loss levels present everywhere so every panel's colour guide is
  # identical -> patchwork guides='collect' merges to ONE shared legend.
  traj_df$loss <- factor(traj_df$loss, levels = c('ce', 'mse'))

  lrs <- sort(unique(traj_df$lr))
  cat(sprintf('B_eos_traj: %d LRs across %d base runs\n', length(lrs), length(base_runs)))

  # Build one ggplot per lr value, composed via patchwork. Only the reference
  # panel (which contains BOTH loss arms) emits the legend; the rest suppress it,
  # so guides='collect' yields exactly ONE shared 'loss' legend.
  make_lr_panel <- function(lr_val, show_leg) {
    sub_df  <- traj_df %>% filter(lr == lr_val)
    ref_y   <- 2 / lr_val
    subtitle <- sprintf('η=%g  (2/η=%.0f)', lr_val, ref_y)
    p <- ggplot(sub_df, aes(x = step, y = lambda_max, colour = loss, group = run_id)) +
      geom_line(alpha = 0.55, linewidth = 0.7, show.legend = show_leg) +
      geom_hline(yintercept = ref_y, colour = '#111', linetype = 'dashed', linewidth = 0.8) +
      scale_colour_manual(values = c(ce = LOSS_COL$ce, mse = LOSS_COL$mse),
                          labels = c(ce = 'CE', mse = 'MSE'), name = 'loss',
                          drop = FALSE) +
      labs(x = 'training step',
           y = expression(lambda[max]*'(Hessian)'),
           subtitle = subtitle) +
      paper_theme(8) +
      theme(legend.position  = 'top',
            legend.key.size  = unit(0.35, 'cm'),
            legend.text      = element_text(size = 8),
            legend.title     = element_text(size = 8),
            plot.subtitle    = element_text(size = 8, colour = '#1a1a1a'),
            axis.text        = element_text(size = 8),
            axis.title       = element_text(size = 8))
    # Panels where the MSE arm is non-finite carry no red curve; annotate so the
    # (now shared) legend's MSE entry is not read as a missing series.
    has_mse <- any(sub_df$loss == 'mse' & is.finite(sub_df$lambda_max))
    if (!has_mse) {
      yr <- range(sub_df$lambda_max, na.rm = TRUE)
      p <- p + annotate('text',
                        x = max(sub_df$step, na.rm = TRUE) * 0.58,
                        y = yr[2] - 0.06 * diff(yr),
                        label = 'MSE non-finite at this η',
                        size = 2.4, colour = LOSS_COL$mse, hjust = 0.5, fontface = 'italic')
    }
    p
  }

  # reference legend panel = the smallest-η panel, which carries both loss arms
  leg_lr <- lrs[which.max(sapply(lrs, function(v)
    length(unique(traj_df$loss[traj_df$lr == v & is.finite(traj_df$lambda_max)]))))]
  panels <- lapply(lrs, function(v) make_lr_panel(v, show_leg = (v == leg_lr)))

  combo <- wrap_plots(panels, ncol = ceiling(length(lrs) / 2)) +
    plot_layout(guides = 'collect') +
    plot_annotation(
      tag_levels  = 'a', tag_prefix = '(', tag_suffix = ')',
      theme = theme(
        plot.tag          = element_text(face = 'bold', size = 11),
        plot.tag.position = c(0.02, 0.98),
        legend.position   = 'top'
      )
    )

  save_both(combo, 'B_eos_traj', w = 5.0, h = 5.6)
}

# =========================================================================
# B_eos_sharpen: sharpening rate vs depth and difficulty (analyze_eos.py P2)
# Data: experiments/results/eos_tiny/*.jsonl
# =========================================================================

make_B_eos_sharpen <- function() {
  eos_dir <- file.path(res_dir, 'eos_tiny')
  files   <- list.files(eos_dir, pattern = '\\.jsonl$', full.names = TRUE)

  all_runs <- lapply(files, function(f) {
    recs <- read_jsonl(f)
    p    <- parse_eos_jsonl(recs)
    if (is.null(p$meta) || length(p$hist) < 4) return(NULL)
    p
  })
  all_runs <- Filter(Negate(is.null), all_runs)
  cat(sprintf('B_eos_sharpen: %d runs\n', length(all_runs)))

  # Compute sharpening rate per run (replicating Python metrics())
  sharpen_df <- bind_rows(lapply(all_runs, function(r) {
    lt    <- r$meta$loss_type %||% 'ce'
    depth <- r$meta$n_layers
    k     <- r$meta$k %||% 3

    steps <- sapply(r$hist, function(h) h$step)
    lam   <- sapply(r$hist, function(h) h$lambda_max)
    ratio <- sapply(r$hist, function(h) h$ratio)

    cross_idx <- which(ratio >= 0.9)[1]
    end_idx   <- if (!is.na(cross_idx) && cross_idx > 1) cross_idx else length(lam)
    if (end_idx > 1) {
      dlam <- diff(lam[1:end_idx]) / diff(steps[1:end_idx])
      sharpen_rate <- max(dlam, na.rm = TRUE)
    } else {
      sharpen_rate <- 0.0
    }

    tibble(loss = lt, n_layers = depth, k = k, lr = r$meta$lr,
           sharpen_rate = sharpen_rate)
  }))

  # Panel A: sharpen rate vs n_layers
  depth_df <- sharpen_df %>%
    group_by(loss, n_layers) %>%
    summarise(mean_rate = mean(sharpen_rate, na.rm = TRUE),
              se = sd(sharpen_rate, na.rm = TRUE) / sqrt(n()), .groups = 'drop')

  pA <- ggplot(depth_df, aes(x = factor(n_layers), y = mean_rate, colour = loss, group = loss)) +
    geom_errorbar(aes(ymin = mean_rate - se, ymax = mean_rate + se), width = 0.12, linewidth = 0.7) +
    geom_line(linewidth = 1.0) +
    geom_point(size = 3) +
    scale_colour_manual(values = c(ce = LOSS_COL$ce, mse = LOSS_COL$mse),
                        labels = c(ce = 'CE', mse = 'MSE'), name = 'loss') +
    scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(0, 0.08))) +
    labs(x = 'depth (n_layers)', y = 'dλ/dstep (max)',
         title = 'vs depth') +
    paper_theme(9)

  # Panel B: sharpen rate vs parity k
  k_df <- sharpen_df %>%
    group_by(loss, k) %>%
    summarise(mean_rate = mean(sharpen_rate, na.rm = TRUE),
              se = sd(sharpen_rate, na.rm = TRUE) / sqrt(n()), .groups = 'drop')

  pB <- ggplot(k_df, aes(x = factor(k), y = mean_rate, colour = loss, group = loss)) +
    geom_errorbar(aes(ymin = mean_rate - se, ymax = mean_rate + se), width = 0.12, linewidth = 0.7) +
    geom_line(linewidth = 1.0) +
    geom_point(size = 3) +
    scale_colour_manual(values = c(ce = LOSS_COL$ce, mse = LOSS_COL$mse),
                        labels = c(ce = 'CE', mse = 'MSE'), name = 'loss') +
    scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(0, 0.08))) +
    labs(x = 'difficulty (parity k)', y = 'dλ/dstep (max)',
         title = 'vs task difficulty') +
    paper_theme(9)

  # Panel C: per-run rate distribution by loss (the data behind the means)
  pC <- ggplot(sharpen_df, aes(loss, sharpen_rate, colour = loss)) +
    stat_summary(fun = median, geom = 'crossbar', width = 0.45, colour = '#1a1a1a') +
    geom_point(position = position_jitter(width = 0.07, height = 0, seed = 21),
               size = 1.8, alpha = 0.75, show.legend = FALSE) +
    scale_colour_manual(values = c(ce = LOSS_COL$ce, mse = LOSS_COL$mse),
                        labels = c(ce = 'CE', mse = 'MSE'), guide = 'none') +
    scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(0, 0.08))) +
    labs(x = NULL, y = 'dλ/dstep (max)',
         title = 'Per-run rates') +
    paper_theme(9)

  # Panel D: rate vs learning rate by loss
  lr_df <- sharpen_df %>%
    group_by(loss, lr) %>%
    summarise(mean_rate = mean(sharpen_rate, na.rm = TRUE),
              se = sd(sharpen_rate, na.rm = TRUE) / sqrt(n()), .groups = 'drop')
  pD <- ggplot(lr_df, aes(x = factor(lr), y = mean_rate, colour = loss, group = loss)) +
    geom_errorbar(aes(ymin = mean_rate - se, ymax = mean_rate + se), width = 0.12, linewidth = 0.7) +
    geom_line(linewidth = 1.0) +
    geom_point(size = 3) +
    scale_colour_manual(values = c(ce = LOSS_COL$ce, mse = LOSS_COL$mse),
                        labels = c(ce = 'CE', mse = 'MSE'), name = 'loss') +
    scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(0, 0.08))) +
    labs(x = 'learning rate', y = 'dλ/dstep (max)',
         title = 'vs learning rate') +
    paper_theme(9) +
    theme(axis.text.x = element_text(size = 7.5, angle = 35, hjust = 1))

  combo <- ((pA | pB) / (pC | pD)) +
    plot_annotation(
      tag_levels = 'a', tag_prefix = '(', tag_suffix = ')',
      theme = theme(plot.tag = element_text(face = 'bold', size = 11),
                    plot.tag.position = c(0.02, 0.98))
    )

  save_both(combo, 'B_eos_sharpen', w = 7.2, h = 5.4)
}

# =========================================================================
# B_numerics: 3-panel (a) delay vs lambda (b) lambda=0 corner (c) NLM alignment
# Data: experiments/results/grok_numerics/*.jsonl  (via numerics_verdicts.json + raw JSONL)
# =========================================================================

make_B_numerics <- function() {
  grok_dir  <- file.path(res_dir, 'grok_numerics')
  verdict_f <- file.path(res_dir, 'figures-009', 'numerics_verdicts.json')
  files     <- list.files(grok_dir, pattern = '\\.jsonl$', full.names = TRUE)

  # Read all summaries with per-seed metrics
  rows <- bind_rows(lapply(files, function(f) {
    recs <- read_jsonl(f)
    summ <- NULL
    hist_rows <- list()
    for (r in recs) {
      if (is.null(r)) next
      if (!is.null(r[['_summary']])) summ <- r[['_summary']]
      else if (!is.null(r[['step']])) hist_rows[[length(hist_rows)+1]] <- r
    }
    if (is.null(summ)) return(NULL)

    # Compute peak_nlm_cos in window [memorize_step, grok_step]
    mem  <- summ[['memorize_step']] %||% NA
    grok <- summ[['grok_step']] %||% NA
    delay <- if (!is.na(mem) && !is.na(grok)) grok - mem else NA_real_

    cos_vals <- sapply(hist_rows, function(h) h[['grad_nlm_cos']] %||% NA_real_)
    steps_v  <- sapply(hist_rows, function(h) h[['step']])
    lo <- if (!is.na(mem)) mem else 0
    hi <- if (!is.na(grok)) grok else (if (length(steps_v)) max(steps_v) else 0)
    win <- cos_vals[steps_v >= lo & steps_v <= hi]
    peak_cos <- if (length(win) && any(is.finite(win))) max(win[is.finite(win)]) else NA_real_

    tibble(
      dtype     = summ[['dtype']],
      head      = summ[['head']],
      optimizer = summ[['optimizer']],
      wd        = as.numeric(summ[['weight_decay']]),
      seed      = summ[['seed']],
      delay     = delay,
      delay_ratio = summ[['delay_ratio']] %||% NA_real_,
      peak_cos  = peak_cos,
      train_fail = summ[['final_train_acc']] < 0.5
    )
  }))

  cat(sprintf('B_numerics: loaded %d summaries\n', nrow(rows)))

  # Panel A: delay vs lambda (adamw x softmax, lambda >= 0.01)
  pA_dat <- rows %>%
    filter(optimizer == 'adamw', head == 'softmax', wd >= 0.01, !is.na(delay))

  pA <- ggplot(pA_dat, aes(x = wd, y = delay, colour = dtype)) +
    geom_point(alpha = 0.75, size = 2.2) +
    scale_x_log10(labels = label_number()) +
    scale_y_log10() +
    scale_colour_manual(values = c(fp32 = PREC$fp32, fp64 = PREC$fp64, bf16 = PREC$bf16),
                        name = 'dtype') +
    labs(x = expression(lambda*' (weight decay)'), y = 'delay (steps)',
         title = 'Delay vs λ') +
    paper_theme(9)

  # Panel B: slope intervals by dtype (from balanced/censored refits)
  cs <- jsonlite::fromJSON(file.path(root, 'experiments', 'revision2026', 'B',
                                     'censored_slopes.json'), simplifyVector = FALSE)
  bs <- jsonlite::fromJSON(file.path(root, 'experiments', 'revision2026', 'B',
                                     'balanced_slope_refit.json'), simplifyVector = FALSE)
  slope_rows <- list()
  add_slope <- function(label, est, se, col) {
    slope_rows[[length(slope_rows) + 1]] <<-
      data.frame(label = label, est = est, lo = est - 1.96 * se, hi = est + 1.96 * se,
                 col = col, stringsAsFactors = FALSE)
  }
  f32 <- cs[['fp32 defloored (headline)']]$mle_full
  b16 <- cs[['bf16 defloored (pure-bf16 path)']]$mle_full
  add_slope('fp32', f32$slope, f32$se, PREC$fp32)
  if (!is.null(bs$balanced$all_n43$slope)) {
    add_slope('fp32 (balanced)', bs$balanced$all_n43$slope, bs$balanced$all_n43$se, PREC$fp32)
  }
  add_slope('bf16', b16$slope, b16$se, PREC$bf16)
  sd_df <- bind_rows(slope_rows)
  sd_df$label <- factor(sd_df$label, levels = rev(sd_df$label))

  pB <- ggplot(sd_df, aes(label, est, colour = col)) +
    geom_hline(yintercept = 0, linetype = 'dotted', colour = '#888') +
    geom_hline(yintercept = -1, linetype = 'dashed', colour = '#888') +
    geom_pointrange(aes(ymin = lo, ymax = hi), linewidth = 0.9, size = 0.8,
                    show.legend = FALSE) +
    geom_text(aes(label = sprintf('%.2f', est)), vjust = -1.0, size = 2.6,
              show.legend = FALSE) +
    scale_colour_identity() +
    scale_y_continuous(breaks = c(-1, -0.5, 0, 0.25)) +
    coord_flip() +
    annotate('text', x = 0.65, y = -1, label = 'theoretical -1', hjust = 0,
             vjust = 1.4, size = 2.4, colour = 'black') +
    labs(x = NULL, y = 'delay-λ slope (95% CI)',
         title = 'Slope intervals by dtype') +
    paper_theme(9)

  # Panel C: bf16 rounding removes effective decay (NLM alignment or norm trajectory evidence)
  pC_dat <- rows %>%
    filter(head == 'softmax', wd == 0.0, !is.na(peak_cos)) %>%
    mutate(delay_plot = coalesce(delay, 3e4),
           delay_plot = ifelse(delay_plot == 0, 50, delay_plot))

  MUON_LAB <- 'Muon: delay 0'
  pC <- ggplot() +
    geom_point(data = pC_dat %>% filter(optimizer == 'adamw'),
               aes(x = peak_cos, y = delay_plot, colour = dtype),
               alpha = 0.75, size = 2.2, shape = 16) +
    geom_point(data = pC_dat %>% filter(optimizer == 'muon'),
               aes(x = peak_cos, y = delay_plot, shape = MUON_LAB),
               colour = '#111', alpha = 0.75, size = 2.5, stroke = 1.0) +
    geom_hline(yintercept = 60, colour = '#888', linetype = 'dotted', linewidth = 0.5) +
    annotate('text', x = 0.02, y = 50, label = 'instant-grok floor',
             hjust = 0, vjust = -0.5, size = 2.4, colour = 'black') +
    scale_y_log10(limits = c(40, 4e4)) +
    scale_colour_manual(values = c(fp32 = PREC$fp32, fp64 = PREC$fp64, bf16 = PREC$bf16),
                        name = 'dtype', guide = 'none') +
    scale_shape_manual(values = setNames(4, MUON_LAB), name = NULL) +
    labs(x = 'peak grad-NLM cosine', y = 'delay (steps, log)',
         title = 'High NLM alignment does not set delay') +
    paper_theme(9) +
    theme(legend.position = 'bottom', legend.box = 'vertical',
          legend.spacing.y = unit(0.02, 'cm'), legend.key.size = unit(0.4, 'cm'),
          legend.text = element_text(size = 7.5), legend.title = element_text(size = 7.5),
          plot.margin = margin(5.5, 10, 5.5, 6))

  # Panel D: scale transfer (compare p=97 vs p=251 at matched lambda)
  scale_dir <- file.path(res_dir, 'grok_numerics_scaleup')
  scale_files <- list.files(scale_dir, pattern = '\\.jsonl$', full.names = TRUE)
  scale_rows <- bind_rows(lapply(scale_files, function(f) {
    bn <- basename(f)
    m  <- regmatches(bn, regexpr('^(fp32|bf16)_wd([0-9p]+)_s(\\d+)', bn))
    if (!length(m)) return(NULL)
    parts <- strsplit(m, '_')[[1]]
    dt <- parts[1]; wd_str <- sub('p', '.', sub('wd', '', parts[2]))
    wd_val <- as.numeric(wd_str)
    lines <- readLines(f, warn = FALSE)
    lines <- lines[nzchar(trimws(lines))]
    if (!length(lines)) return(NULL)
    last <- tryCatch(jsonlite::fromJSON(lines[length(lines)]), error = function(e) NULL)
    if (is.null(last)) return(NULL)
    su <- last[['_summary']] %||% last
    tibble(dtype = dt, wd = wd_val, delay = su[['grok_step']] %||% NA_real_,
           wn = su[['final_wn_total']] %||% NA_real_)
  }))
  # compare p=97 (base) vs p=251 (scale) at wd=0.01
  base_p97 <- rows %>% filter(dtype == 'fp32', wd == 0.01, !is.na(delay))
  scale_p251 <- scale_rows %>% filter(dtype == 'fp32', wd == 0.01, !is.na(delay))
  transfer_df <- bind_rows(
    base_p97 %>% mutate(scale = 'p=97 (base)'),
    scale_p251 %>% mutate(scale = 'p=251 (4.4× larger)')
  )
  pD <- ggplot(transfer_df, aes(scale, delay, colour = scale)) +
    stat_summary(fun = median, geom = 'crossbar', width = 0.45, colour = '#1a1a1a') +
    geom_point(position = position_jitter(width = 0.07, height = 0, seed = 33),
               size = 2.0, alpha = 0.8, show.legend = FALSE) +
    scale_colour_manual(values = c('p=97 (base)' = PREC$fp32,
                                   'p=251 (4.4× larger)' = CB$orange),
                        guide = 'none') +
    scale_y_log10() +
    labs(x = NULL, y = 'delay (steps, log)',
         title = 'Scale transfer at λ=0.01') +
    paper_theme(9) +
    theme(axis.text.x = element_text(size = 7.5, angle = 25, hjust = 1))

  combo <- compose_B_four_panel(list(pA, pB, pC, pD), 'B_numerics', 7.2, 5.4, root)

  suppressWarnings(save_both(combo, 'B_numerics', w = 7.2, h = 5.4))
}

# =========================================================================
# B_objective: 2-panel stacked (a) AdamW delay ratio vs wd per objective
#                               (b) lambda=0 corner AdamW vs Muon
# Data: experiments/results/objective_family/*.jsonl
# =========================================================================

make_B_objective <- function() {
  obj_dir <- file.path(res_dir, 'objective_family')
  files   <- list.files(obj_dir, pattern = '\\.jsonl$', full.names = TRUE)

  HEADS       <- c('softmax', 'stablemax', 'mse', 'logit_mse')
  HEAD_LABEL  <- c(softmax = 'softmax', stablemax = 'StableMax', mse = 'prob-MSE', logit_mse = 'logit-MSE')
  HEAD_COLOR  <- c(softmax = CB$blue, stablemax = CB$vermillion, mse = CB$orange, logit_mse = CB$green)

  rows <- bind_rows(lapply(files, function(f) {
    meta <- summ <- NULL
    recs <- read_jsonl(f)
    for (r in recs) {
      if (is.null(r)) next
      if (!is.null(r[['_meta']]))     meta <- r[['_meta']]
      if (!is.null(r[['_summary']])) summ <- r[['_summary']]
    }
    if (is.null(meta) || is.null(summ)) return(NULL)
    tibble(optimizer = meta$optimizer, head = meta$head, wd = as.numeric(meta$weight_decay),
           dtype = meta$dtype, delay_ratio = summ$delay_ratio %||% NA_real_)
  })) %>% filter(dtype == 'fp32')

  cat(sprintf('B_objective: loaded %d fp32 rows\n', nrow(rows)))

  wds <- sort(unique(rows$wd[rows$optimizer == 'adamw']))

  # (a) AdamW median delay ratio vs lambda per objective
  adamw_traj <- rows %>%
    filter(optimizer == 'adamw', !is.na(delay_ratio)) %>%
    group_by(head, wd) %>%
    summarise(med = median(delay_ratio, na.rm = TRUE), .groups = 'drop') %>%
    filter(head %in% HEADS) %>%
    mutate(head_label = HEAD_LABEL[head])

  cat('Panel (a) data:\n')
  print(adamw_traj %>% filter(!is.na(med)))

  pA <- ggplot(adamw_traj, aes(x = wd, y = med, colour = head, group = head)) +
    geom_line(linewidth = 1.4, na.rm = TRUE) +
    geom_point(size = 3, na.rm = TRUE) +
    scale_x_continuous(trans  = scales::pseudo_log_trans(sigma = 0.005),
                       breaks = c(0, 0.01, 0.1, 1), labels = c('0', '0.01', '0.1', '1')) +
    scale_y_log10() +
    scale_colour_manual(values = HEAD_COLOR, labels = HEAD_LABEL, name = 'objective') +
    labs(x = expression(paste('weight decay  ', lambda)),
         y = expression(T[grok]/T[mem]*' delay ratio'),
         title = 'AdamW: delay ratio vs λ') +
    guides(colour = guide_legend(nrow = 2)) +
    paper_theme(9) +
    theme(legend.position = 'bottom')

  # (b) seed intervals: per-seed delay ratios at lambda=0 by objective (AdamW)
  seeds0 <- rows %>%
    filter(wd == 0.0, optimizer == 'adamw', head %in% HEADS, !is.na(delay_ratio)) %>%
    mutate(head_label = factor(HEAD_LABEL[head], levels = HEAD_LABEL))
  pB <- ggplot(seeds0, aes(head_label, delay_ratio, colour = head)) +
    stat_summary(fun = median, geom = 'crossbar', width = 0.45, colour = '#1a1a1a') +
    geom_point(position = position_jitter(width = 0.06, height = 0, seed = 23),
               size = 2.0, alpha = 0.85, show.legend = FALSE) +
    scale_colour_manual(values = HEAD_COLOR, guide = 'none') +
    scale_y_log10() +
    labs(x = NULL,
         y = expression(T[grok]/T[mem]*' at '*lambda*'=0'),
         title = 'Seed intervals (AdamW)') +
    paper_theme(9) +
    theme(axis.text.x = element_text(angle = 15, hjust = 1))

  # (c) probability-MSE boundary: where does prob-MSE have finite lambda_c?
  # From the trajectories: prob-MSE grok delay rises above instant at lambda ≈ 0.03,
  # while CE/StableMax/logit-MSE stay at delay~1 across the full lambda range.
  boundary_dat <- adamw_traj %>%
    filter(!is.na(med)) %>%
    group_by(head) %>%
    summarise(
      lambda_c = if (any(med > 1.5)) min(wd[med > 1.5]) else 0.0,
      .groups = 'drop'
    ) %>%
    mutate(head_label = factor(HEAD_LABEL[head], levels = HEAD_LABEL))

  pC <- ggplot(boundary_dat, aes(x = head_label, y = lambda_c, fill = head)) +
    geom_col(width = 0.62, colour = '#1f2937', linewidth = 0.2, show.legend = FALSE) +
    geom_text(aes(label = ifelse(lambda_c > 0, sprintf('%.2f', lambda_c), '0')),
              vjust = -0.35, size = 2.6) +
    scale_fill_manual(values = HEAD_COLOR, guide = 'none') +
    scale_x_discrete(labels = c('softmax' = 'CE',
                                'StableMax' = 'StableMax',
                                'prob-MSE' = 'prob-\nMSE',
                                'logit-MSE' = 'logit-\nMSE')) +
    # Headroom for the 0.03 value label; callout sits in the open left gutter
    # rather than stacking above the Prob-MSE bar.
    scale_y_continuous(limits = c(0, 0.048), expand = expansion(mult = c(0, 0.08)),
                       labels = number_format(accuracy = 0.01)) +
    annotate('text', x = 1.05, y = 0.038,
             label = 'finite λc only\nfor prob-MSE', size = 2.35, colour = '#333',
             hjust = 0, lineheight = 0.95) +
    labs(x = NULL, y = expression('critical '*lambda[c]),
         title = 'Probability-MSE boundary') +
    paper_theme(9) +
    theme(axis.text.x = element_text(size = 7.2, angle = 0, hjust = 0.5, lineheight = 0.9))

  # (d) Muon erases the objective dependence: delay ratio vs lambda per
  #     objective under Muon sits at the instant-grok floor at every lambda
  muon_traj <- rows %>%
    filter(optimizer == 'muon', !is.na(delay_ratio)) %>%
    group_by(head, wd) %>%
    summarise(med = median(delay_ratio, na.rm = TRUE), .groups = 'drop') %>%
    filter(head %in% HEADS) %>%
    mutate(head_label = HEAD_LABEL[head])
  pD <- ggplot(muon_traj, aes(x = wd, y = med, colour = head, group = head)) +
    geom_hline(yintercept = 1, linetype = 'dotted', colour = '#888', linewidth = 0.6) +
    geom_line(linewidth = 1.4, na.rm = TRUE) +
    geom_point(size = 3, na.rm = TRUE) +
    scale_x_continuous(trans  = scales::pseudo_log_trans(sigma = 0.005),
                       breaks = c(0, 0.01, 0.1, 1), labels = c('0', '0.01', '0.1', '1')) +
    scale_colour_manual(values = HEAD_COLOR, labels = HEAD_LABEL, name = 'objective') +
    coord_cartesian(ylim = c(0, NA)) +
    labs(x = expression(paste('weight decay  ', lambda)),
         y = expression(T[grok]/T[mem]*' delay ratio'),
         title = 'Muon: objective-invariant (delay = 1)') +
    guides(colour = guide_legend(nrow = 2)) +
    paper_theme(9) +
    theme(legend.position = 'bottom')

  combo <- compose_B_four_panel(list(pA, pB, pC, pD), 'B_objective', 7.2, 5.4, root)

  save_both(combo, 'B_objective', w = 7.2, h = 5.4)
}

# =========================================================================
# B_eos_bridge: CE stays finite; MSE loses sharpness readout
# Data: experiments/results/ultragoal_20260619_redteam/b_eos_bridge/summaries.json
# =========================================================================

make_B_eos_bridge <- function() {
  bridge_f <- file.path(res_dir, 'ultragoal_20260619_redteam', 'b_eos_bridge', 'summaries.json')
  # Replace bare NaN/Infinity before parsing (jsonlite strict-mode rejects them)
  txt <- paste(readLines(bridge_f, warn = FALSE), collapse = '\n')
  txt <- gsub('\\bNaN\\b',       'null', txt)
  txt <- gsub('\\bInfinity\\b',  'null', txt)
  txt <- gsub('\\b-Infinity\\b', 'null', txt)
  raw <- jsonlite::fromJSON(txt, simplifyVector = FALSE)

  df <- bind_rows(lapply(raw, function(x) {
    ratio <- x[['final_ratio']] %||% NA_real_
    tibble(
      lr        = x[['lr']],
      loss_type = toupper(x[['loss_type']] %||% 'CE'),
      final_ratio = as.numeric(ratio),
      final_test_acc = as.numeric(x[['final_test_acc']] %||% NA_real_)
    )
  })) %>%
    mutate(is_finite = is.finite(final_ratio), lr = factor(lr))

  cat('B_eos_bridge data:\n')
  agg <- df %>% group_by(lr, loss_type) %>%
    summarise(n = n(), finite = sum(is_finite), finite_rate = finite/n,
              mean_acc = mean(final_test_acc, na.rm = TRUE), .groups = 'drop')
  print(agg)

  # Zero-rate bars are zero-height (invisible) and could read as "missing data"
  # rather than a measured zero. Draw a thin visible floor stub at the dodged
  # bar position for any rate == 0 so measured-zero is distinguished from absent.
  zero_stub <- agg %>% filter(finite_rate == 0) %>% mutate(stub = 0.012)

  p1 <- ggplot(agg, aes(x = lr, y = finite_rate, fill = loss_type)) +
    geom_col(position = position_dodge(width = 0.7), width = 0.58,
             colour = '#1f2937', linewidth = 0.2) +
    geom_col(data = zero_stub, aes(y = stub),
             position = position_dodge(width = 0.7), width = 0.58,
             colour = '#1f2937', linewidth = 0.2) +
    geom_text(aes(label = paste0(finite, '/', n)),
              position = position_dodge(width = 0.7), vjust = -0.35, size = 2.8) +
    scale_fill_manual(values = c(CE = '#2563eb', MSE = '#dc2626'), name = 'loss') +
    scale_y_continuous(labels = percent_format(accuracy = 1), limits = c(0, 1.16),
                       breaks = seq(0, 1, 0.25)) +
    labs(x = 'learning rate η', y = 'finite / total',
         title = 'Finite sharpness readout') +
    paper_theme(9)

  p2 <- ggplot(agg, aes(x = lr, y = mean_acc, fill = loss_type)) +
    geom_col(position = position_dodge(width = 0.7), width = 0.58,
             colour = '#1f2937', linewidth = 0.2) +
    geom_hline(yintercept = 0.5, linetype = '22', colour = '#4b5563', linewidth = 0.45) +
    scale_fill_manual(values = c(CE = '#2563eb', MSE = '#dc2626'), name = 'loss') +
    scale_y_continuous(labels = percent_format(accuracy = 1), limits = c(0, 0.75)) +
    labs(x = 'learning rate η', y = 'mean test accuracy',
         title = 'Final test accuracy') +
    paper_theme(9)

  # (c) per-run final ratios by loss (finite runs only; log scale)
  fin <- df %>% filter(is_finite)
  p3 <- ggplot(fin, aes(loss_type, final_ratio, colour = loss_type)) +
    geom_hline(yintercept = 1, linetype = 'dashed', colour = '#4b5563', linewidth = 0.5) +
    stat_summary(fun = median, geom = 'crossbar', width = 0.45, colour = '#1a1a1a') +
    geom_point(position = position_jitter(width = 0.07, height = 0, seed = 27),
               size = 1.9, alpha = 0.8, show.legend = FALSE) +
    scale_colour_manual(values = c(CE = '#2563eb', MSE = '#dc2626'), guide = 'none') +
    scale_y_log10() +
    labs(x = NULL, y = expression('final' * lambda[max] / (2/eta) * ' (log)'),
         title = 'Per-run ratios (finite runs)') +
    paper_theme(9)

  # (d) readout-loss map: which (lr, loss) cells go non-finite
  map_df <- agg %>% mutate(stat = paste0(finite, '/', n))
  p4 <- ggplot(map_df, aes(lr, loss_type, fill = finite_rate)) +
    geom_tile(colour = 'white', linewidth = 0.7) +
    geom_text(aes(label = stat), size = 3.0, colour = '#111827') +
    scale_fill_gradient(low = '#fef2f2', high = '#2563eb', limits = c(0, 1),
                        name = 'finite rate') +
    labs(x = 'learning rate η', y = NULL,
         title = 'Readout-loss boundary') +
    paper_theme(9) +
    theme(legend.position = 'right')

  combo <- ((p1 | p2) / (p3 | p4)) +
    plot_annotation(
      tag_levels = 'a', tag_prefix = '(', tag_suffix = ')',
      theme = theme(plot.tag = element_text(face = 'bold', size = 11),
                    plot.tag.position = c(0.02, 0.98))
    )

  save_both(combo, 'B_eos_bridge', w = 7.2, h = 5.2)
}

# =========================================================================
# B_regimemap: (a) precision delay slopes  (b) objective lambda_c bar chart
# Data: experiments/results/figures-009/numerics_verdicts.json
# =========================================================================

make_B_regimemap <- function() {
  verdict_f <- file.path(res_dir, 'figures-009', 'numerics_verdicts.json')
  v9 <- jsonlite::fromJSON(verdict_f)
  slopes <- v9$p1_slope_defloored

  fp32_slope <- slopes$fp32$slope;  fp32_se <- slopes$fp32$slope_se
  fp64_slope <- slopes$fp64$slope;  fp64_se <- slopes$fp64$slope_se
  bf16_slope <- slopes$bf16$slope;  bf16_se <- slopes$bf16$slope_se

  cat(sprintf('B_regimemap slopes (defloored): fp32=%.4f fp64=%.4f bf16=%.2e\n',
              fp32_slope, fp64_slope, bf16_slope))

  slope_df <- tibble(
    dtype = factor(c('fp32', 'bf16', 'fp64'), levels = c('fp32', 'bf16', 'fp64')),
    slope = c(fp32_slope, bf16_slope, fp64_slope),
    se    = c(fp32_se,   bf16_se,   fp64_se),
    ann   = c('half-realized\nnorm clock', 'artifact\n(underflow)', 'low-λ trap')
  )
  # fp64 is excluded/incomparable (see caption): draw it as a hollow, dashed-outline
  # bar so it is visually flagged rather than reading as a fourth comparable slope.
  slope_df$excl <- slope_df$dtype == 'fp64'

  pA <- ggplot(slope_df, aes(x = dtype, y = slope, fill = dtype)) +
    geom_col(data = function(d) d[!d$excl, ],
             alpha = 0.9, colour = '#1f2937', linewidth = 0.25) +
    geom_col(data = function(d) d[d$excl, ],
             fill = 'white', colour = PREC$fp64, linewidth = 0.8, linetype = '3141') +
    geom_errorbar(aes(ymin = slope - se, ymax = slope + se), width = 0.15, linewidth = 0.45, colour = '#444444') +
    geom_hline(yintercept = 0, colour = '#111', linewidth = 0.6, linetype = 'dashed', alpha = 0.5) +
    # value labels at a single fixed y below every error bar (symmetric across
    # all three bars); the interpretive phrases ('ann') move to the caption.
    geom_text(aes(label = sprintf('%+.2f±%.2f', slope, se)),
              y = min(slope_df$slope - slope_df$se) - 0.12,
              vjust = 1, size = 2.7, colour = 'black') +
    annotate('text', x = 3, y = -0.11, label = 'excluded\n(incomparable)',
             size = 2.2, colour = PREC$fp64, lineheight = 0.9, fontface = 'italic') +
    scale_fill_manual(values = c(fp32 = PREC$fp32, fp64 = PREC$fp64, bf16 = PREC$bf16),
                      guide = 'none') +
    scale_y_continuous(limits = c(min(slope_df$slope - slope_df$se) - 0.40, 0.2)) +
    labs(x = NULL, y = 'delay-λ log-log slope', title = 'Precision slopes') +
    paper_theme(9)

  # (b) objective lambda_c: derive from objective_family trajectories, not hardcoded table
  # Load objective data here instead of relying on make_B_objective's scope
  obj_dir <- file.path(res_dir, 'objective_family')
  obj_files <- list.files(obj_dir, pattern = '\\.jsonl$', full.names = TRUE)
  HEADS <- c('softmax', 'stablemax', 'mse', 'logit_mse')
  HEAD_LABEL <- c(softmax = 'softmax', stablemax = 'StableMax', mse = 'prob-MSE', logit_mse = 'logit-MSE')

  obj_rows <- bind_rows(lapply(obj_files, function(f) {
    meta <- summ <- NULL
    recs <- read_jsonl(f)
    for (r in recs) {
      if (is.null(r)) next
      if (!is.null(r[['_meta']]))     meta <- r[['_meta']]
      if (!is.null(r[['_summary']])) summ <- r[['_summary']]
    }
    if (is.null(meta) || is.null(summ)) return(NULL)
    tibble(optimizer = meta$optimizer, head = meta$head, wd = as.numeric(meta$weight_decay),
           dtype = meta$dtype, delay_ratio = summ$delay_ratio %||% NA_real_)
  })) %>% filter(dtype == 'fp32')

  adamw_traj <- obj_rows %>%
    filter(optimizer == 'adamw', !is.na(delay_ratio)) %>%
    group_by(head, wd) %>%
    summarise(med = median(delay_ratio, na.rm = TRUE), .groups = 'drop') %>%
    filter(head %in% HEADS)

  muon_traj <- obj_rows %>%
    filter(optimizer == 'muon', !is.na(delay_ratio)) %>%
    group_by(head, wd) %>%
    summarise(med = median(delay_ratio, na.rm = TRUE), .groups = 'drop') %>%
    filter(head %in% HEADS)

  # (b) objective lambda_c: derive from objective_family trajectories, not hardcoded table
  obj_lc <- adamw_traj %>%
    filter(!is.na(med)) %>%
    group_by(head) %>%
    summarise(lc = if (any(med > 1.5)) min(wd[med > 1.5]) else 0.0, .groups = 'drop') %>%
    mutate(obj = case_when(
      head == 'softmax' ~ 'CE',
      head == 'stablemax' ~ 'StableMax',
      head == 'logit_mse' ~ 'Logit-MSE',
      head == 'mse' ~ 'Prob-MSE',
      TRUE ~ as.character(head)
    )) %>%
    select(obj, adamw = lc)

  # Add Muon lambda_c (should be 0 everywhere from muon_traj if available)
  muon_lc <- muon_traj %>%
    filter(!is.na(med)) %>%
    group_by(head) %>%
    summarise(lc = if (any(med > 1.5)) min(wd[med > 1.5]) else 0.0, .groups = 'drop') %>%
    mutate(obj = case_when(
      head == 'softmax' ~ 'CE',
      head == 'stablemax' ~ 'StableMax',
      head == 'logit_mse' ~ 'Logit-MSE',
      head == 'mse' ~ 'Prob-MSE',
      TRUE ~ as.character(head)
    )) %>%
    select(obj, muon = lc)

  obj_df <- obj_lc %>%
    left_join(muon_lc, by = 'obj') %>%
    mutate(muon = coalesce(muon, 0.0)) %>%
    pivot_longer(c(adamw, muon), names_to = 'optimizer', values_to = 'lc') %>%
    mutate(obj = factor(obj, levels = c('CE', 'StableMax', 'Logit-MSE', 'Prob-MSE')))

  cat('B_regimemap lambda_c (derived):\n')
  print(obj_df %>% filter(optimizer == 'adamw'))

  # Every Muon cell has lc = 0 (invisible bars); draw a red baseline tick per
  # category so the legend's Muon entry maps to a visible zero-height marker.
  # Do NOT add a second "Muon = 0" text callout — ticks + legend already convey it.
  muon_marks <- tibble(x = seq_len(nlevels(obj_df$obj)) + 0.175)
  adamw_lc_max <- max(obj_df$lc[obj_df$optimizer == 'adamw'], na.rm = TRUE)

  pB <- ggplot(obj_df, aes(x = obj, y = lc, fill = optimizer)) +
    geom_col(position = position_dodge(width = 0.7), width = 0.62,
             colour = '#1f2937', linewidth = 0.2) +
    geom_segment(data = muon_marks, inherit.aes = FALSE,
                 aes(x = x - 0.15, xend = x + 0.15, y = 0, yend = 0),
                 colour = OPT$muon, linewidth = 1.2) +
    {if (is.finite(adamw_lc_max) && adamw_lc_max > 0.02)
      annotate('segment',
               x = 3.55, xend = 3.95, y = adamw_lc_max * 0.55, yend = adamw_lc_max * 0.92,
               arrow = arrow(length = unit(0.10, 'in')), colour = '#333')} +
    {if (is.finite(adamw_lc_max) && adamw_lc_max > 0.02)
      annotate('text', x = 1.05, y = adamw_lc_max * 1.05,
               label = sprintf('AdamW Prob-MSE\nfinite λc≈%.2f', adamw_lc_max),
               size = 2.5, colour = '#333', hjust = 0, lineheight = 0.95)} +
    scale_x_discrete(labels = c('CE' = 'CE',
                                'StableMax' = 'Stable-\nMax',
                                'Logit-MSE' = 'Logit-\nMSE',
                                'Prob-MSE' = 'Prob-\nMSE')) +
    scale_fill_manual(values = c(adamw = OPT$adamw, muon = OPT$muon),
                      labels = c(adamw = 'AdamW', muon = 'Muon'),
                      name = 'optimizer') +
    scale_y_continuous(limits = c(-0.002, max(adamw_lc_max * 1.35, 0.04)),
                       expand = expansion(mult = c(0, 0.02)),
                       labels = number_format(accuracy = 0.01)) +
    labs(x = NULL, y = expression('critical weight decay  '*lambda[c]),
         title = 'Objective λc') +
    paper_theme(9) +
    theme(axis.text.x = element_text(size = 7.2, angle = 0, hjust = 0.5, lineheight = 0.9))

  # (c) optimizer partition: median grok delay on mod-add at lambda = 0 by
  #     optimizer (the Muon-trivializes-the-clock corner of the map)
  gn_dir <- file.path(res_dir, 'grok_numerics')
  gn_rows <- bind_rows(lapply(list.files(gn_dir, pattern = '\\.jsonl$',
                                         full.names = TRUE), function(f) {
    recs <- read_jsonl(f)
    summ <- NULL
    for (r in recs) {
      if (!is.null(r) && !is.null(r[['_summary']])) { summ <- r[['_summary']]; break }
    }
    if (is.null(summ)) return(NULL)
    tibble(optimizer = summ[['optimizer']], dtype = summ[['dtype']],
           wd = as.numeric(summ[['weight_decay']]),
           delay = (summ[['grok_step']] %||% NA_real_) - (summ[['memorize_step']] %||% NA_real_))
  })) %>% filter(dtype == 'fp32', wd == 0, !is.na(delay))
  pC <- ggplot(gn_rows, aes(optimizer, delay, colour = optimizer)) +
    stat_summary(fun = median, geom = 'crossbar', width = 0.45, colour = '#1a1a1a') +
    geom_point(position = position_jitter(width = 0.07, height = 0, seed = 29),
               size = 2.0, alpha = 0.8, show.legend = FALSE) +
    scale_colour_manual(values = c(adamw = OPT$adamw, muon = OPT$muon),
                        labels = c(adamw = 'AdamW', muon = 'Muon'), guide = 'none') +
    scale_y_log10() +
    labs(x = NULL, y = 'delay (steps, log)',
         title = 'Optimizer partition at λ = 0') +
    paper_theme(9)

  # (d) EoS corner: dense-sweep finite-readout rate by loss (84 cells)
  dense <- jsonlite::fromJSON(file.path(res_dir, 'figures-deepcheck',
                                        'b_eos_dense_summary.json'))
  d_df <- as.data.frame(dense$rows) %>%
    mutate(loss_lab = toupper(loss), finite_rate = finite / n) %>%
    group_by(loss_lab) %>%
    summarise(rate = mean(finite_rate), .groups = 'drop')
  pD <- ggplot(d_df, aes(loss_lab, rate, fill = loss_lab)) +
    geom_col(width = 0.55, colour = '#1f2937', linewidth = 0.2) +
    geom_text(aes(label = percent(rate, accuracy = 1)), vjust = -0.4, size = 2.8) +
    scale_fill_manual(values = c(CE = '#2563eb', MSE = '#dc2626'), guide = 'none') +
    coord_cartesian(ylim = c(0, 1.1)) +
    labs(x = NULL, y = 'finite sharpness rate',
         title = 'EoS corner (dense sweep)') +
    paper_theme(9)

  combo <- compose_B_four_panel(list(pA, pB, pC, pD), 'B_regimemap', 7.2, 5.2, root)

  save_both(combo, 'B_regimemap', w = 7.2, h = 5.2)
}

# =========================================================================
# B_scale: precision x wd at p=251/d=256 (make_scale_figs.py b())
# Data: experiments/results/grok_numerics_scaleup/*.jsonl
# =========================================================================

make_B_scale <- function() {
  scaleup_dir <- file.path(res_dir, 'grok_numerics_scaleup')
  files       <- list.files(scaleup_dir, pattern = '\\.jsonl$', full.names = TRUE)

  rows <- bind_rows(lapply(files, function(f) {
    bn <- basename(f)
    m  <- regmatches(bn, regexpr('^(fp32|bf16)_wd([0-9p]+)_s(\\d+)', bn))
    if (!length(m)) return(NULL)
    parts <- strsplit(m, '_')[[1]]
    dt <- parts[1]
    wd <- as.numeric(sub('p', '.', sub('wd', '', parts[2])))
    lines <- readLines(f, warn = FALSE)
    lines <- lines[nzchar(trimws(lines))]
    if (!length(lines)) return(NULL)
    last <- tryCatch(jsonlite::fromJSON(lines[length(lines)]), error = function(e) NULL)
    if (is.null(last)) return(NULL)
    su <- last[['_summary']] %||% last
    tibble(dtype = dt, wd = wd, grok_step = su[['grok_step']] %||% NA_real_,
           wn = su[['final_wn_total']] %||% NA_real_)
  }))

  cat(sprintf('B_scale: loaded %d scale-up rows\n', nrow(rows)))
  cat('Data summary:\n')
  print(rows %>% group_by(dtype, wd) %>%
          summarise(med_grok = median(grok_step, na.rm = TRUE),
                    med_wn   = median(wn, na.rm = TRUE), n = n(), .groups = 'drop'))

  meds <- rows %>%
    group_by(dtype, wd) %>%
    summarise(med_grok = median(grok_step, na.rm = TRUE),
              med_wn   = median(wn, na.rm = TRUE), .groups = 'drop')

  # Use pseudo-log so wd=0 is visible without -Inf warnings
  pseudo_log_x <- scale_x_continuous(
    trans   = scales::pseudo_log_trans(sigma = 0.005),
    breaks  = c(0, 0.01, 0.03, 0.1, 0.3, 1),
    labels  = c('0', '0.01', '0.03', '0.1', '0.3', '1')
  )

  pA <- ggplot(meds, aes(x = wd, y = med_grok, colour = dtype, linetype = dtype)) +
    geom_line(linewidth = 1.2, na.rm = TRUE) +
    geom_point(aes(shape = dtype), size = 3, na.rm = TRUE) +
    pseudo_log_x +
    scale_colour_manual(values = c(fp32 = PREC$fp32, bf16 = PREC$bf16), name = 'dtype') +
    scale_linetype_manual(values = c(fp32 = 'solid', bf16 = 'dashed'), name = 'dtype') +
    scale_shape_manual(values = c(fp32 = 16, bf16 = 15), name = 'dtype') +
    labs(x = expression('weight decay '*lambda), y = 'median grok step',
         title = 'Delay vs λ') +
    paper_theme(9)

  pB <- ggplot(meds, aes(x = wd, y = med_wn, colour = dtype, linetype = dtype)) +
    geom_line(linewidth = 1.2, na.rm = TRUE) +
    geom_point(aes(shape = dtype), size = 3, na.rm = TRUE) +
    pseudo_log_x +
    scale_colour_manual(values = c(fp32 = PREC$fp32, bf16 = PREC$bf16), name = 'dtype') +
    scale_linetype_manual(values = c(fp32 = 'solid', bf16 = 'dashed'), name = 'dtype') +
    scale_shape_manual(values = c(fp32 = 16, bf16 = 15), name = 'dtype') +
    scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(0, 0.08))) +
    labs(x = expression('weight decay '*lambda), y = expression('median final ||w||'),
         title = 'Final weight norm') +
    paper_theme(9) +
    theme(legend.position = 'none')

  # (c) per-seed grok steps at each wd (the distribution behind the medians)
  pC <- ggplot(rows %>% filter(!is.na(grok_step)),
               aes(factor(wd), grok_step, colour = dtype)) +
    stat_summary(fun = median, geom = 'crossbar', width = 0.5, colour = '#1a1a1a',
                 position = position_dodge(width = 0.7)) +
    geom_point(position = position_jitterdodge(jitter.width = 0.08, dodge.width = 0.7,
                                               seed = 31),
               size = 1.8, alpha = 0.8) +
    scale_colour_manual(values = c(fp32 = PREC$fp32, bf16 = PREC$bf16), name = 'dtype') +
    scale_y_log10() +
    labs(x = expression('weight decay '*lambda), y = 'grok step (log)',
         title = 'Per-seed delay') +
    paper_theme(9) +
    theme(axis.text.x = element_text(size = 7.5, angle = 35, hjust = 1))

  # (d) bf16 lambda-independence at seed level: final norm spread per wd is
  #     kernel nondeterminism, not a decay effect (flat across lambda)
  pD <- ggplot(rows %>% filter(!is.na(wn)),
               aes(factor(wd), wn, colour = dtype)) +
    stat_summary(fun = median, geom = 'crossbar', width = 0.5, colour = '#1a1a1a',
                 position = position_dodge(width = 0.7)) +
    geom_point(position = position_jitterdodge(jitter.width = 0.08, dodge.width = 0.7,
                                               seed = 31),
               size = 1.8, alpha = 0.8) +
    scale_colour_manual(values = c(fp32 = PREC$fp32, bf16 = PREC$bf16), name = 'dtype') +
    labs(x = expression('weight decay '*lambda), y = expression('final ' * group('|', w, '|')),
         title = 'Per-seed final norm') +
    paper_theme(9) +
    theme(axis.text.x = element_text(size = 7.5, angle = 35, hjust = 1))

  combo <- compose_B_four_panel(list(pA, pB, pC, pD), 'B_scale', 7.2, 5.2, root) &
    theme(legend.position = 'top')

  save_both(combo, 'B_scale', w = 7.2, h = 5.2)
}

# =========================================================================
# Run all figures
# =========================================================================

# =========================================================================
# Run all figures
# =========================================================================

cat('\n=== Paper B R figure renderer ===\n\n')

exit_code <- 0

safe_make <- function(fn_name, fn) {
  tryCatch({
    fn()
    cat(sprintf('[OK] %s\n', fn_name))
  }, error = function(e) {
    cat(sprintf('[ERROR] %s: %s\n', fn_name, conditionMessage(e)))
    exit_code <<- 1
  })
}

safe_make('B_case', make_B_case)
safe_make('B_eos', make_B_eos)
safe_make('B_eos_traj', make_B_eos_traj)
safe_make('B_eos_sharpen', make_B_eos_sharpen)
safe_make('B_numerics', make_B_numerics)
safe_make('B_objective', make_B_objective)
safe_make('B_eos_bridge', make_B_eos_bridge)
safe_make('B_regimemap', make_B_regimemap)
safe_make('B_scale', make_B_scale)

cat('\n=== Done ===\n')

# Verify output sizes
figs <- c('B_case', 'B_eos', 'B_eos_traj', 'B_eos_sharpen', 'B_numerics',
          'B_objective', 'B_eos_bridge', 'B_regimemap', 'B_scale')
cat('\n=== File size verification ===\n')
for (fig in figs) {
  p <- file.path(fig_dir, paste0(fig, '.png'))
  if (file.exists(p)) {
    sz <- file.size(p)
    status <- if (sz > 20000) 'OK' else 'SMALL'
    cat(sprintf('  [%s] %s: %.0f KB\n', status, fig, sz / 1024))
  } else {
    cat(sprintf('  [MISSING] %s\n', fig))
    exit_code <- 1
  }
}

if (exit_code != 0) {
  cat('\n=== FAILURES DETECTED ===\n')
  quit(status = exit_code)
}
