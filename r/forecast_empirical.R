# Causal rolling-origin forecasts.
args <- commandArgs(trailingOnly = TRUE)
.libPaths(c(args[8], .libPaths()))
suppressPackageStartupMessages(library(forecast))
input <- read.csv(args[1], check.names = FALSE)
output <- args[2]
name <- args[3]
period <- as.integer(args[4])
fit_window <- as.integer(args[5])
refit_every <- as.integer(args[6])
base_seed <- as.integer(args[7])
max_origins <- as.integer(args[9])
initial_training_length <- if (length(args) == 10L) as.integer(args[10]) else fit_window
y <- input$y
origins <- seq.int(initial_training_length + 1L, length(y))
if (max_origins > 0) origins <- head(origins, max_origins)
# Preserve the original per-model seed offsets.
model_ids <- c(rw_drift = 2L, theta = 4L, auto_ets = 6L,
               tbats = 7L, stlm_ar = 8L, nnar = 9L)
model_id <- unname(model_ids[name])
always_fit <- name %in% c("rw_drift", "theta", "stlm_ar")
fit <- NULL
block_start <- origins[1]
rows <- vector("list", length(origins))
started <- proc.time()[[3]]

for (i in seq_along(origins)) {
  t <- origins[i]
  scheduled <- (t - origins[1]) %% refit_every == 0L
  if (scheduled) block_start <- t
  # Re-filter from the same initial sample within each parameter-fit block.
  history_start <- max(1L, if (always_fit) t - fit_window else block_start - fit_window)
  history <- ts(y[seq.int(history_start, t - 1L)],
                start = 1 + (history_start - 1) / period, frequency = period)
  seed <- as.integer((base_seed + model_id * 100003 + t) %% .Machine$integer.max)
  set.seed(seed)
  refitted <- always_fit || scheduled || is.null(fit)
  elapsed_start <- proc.time()[[3]]
  if (name == "rw_drift") {
    fc <- rwf(history, h = 1, drift = TRUE)
  } else if (name == "theta") {
    fc <- thetaf(history, h = 1)
  } else if (name == "stlm_ar") {
    fit <- stlm(history, modelfunction = stats::ar)
    fc <- forecast(fit, h = 1)
  } else {
    if (refitted) {
      fit <- switch(name,
        auto_ets = ets(history),
        tbats = tbats(history, use.parallel = FALSE),
        nnar = forecast::nnetar(history, parallel = FALSE))
      current <- fit
    } else {
      current <- switch(name,
        auto_ets = ets(history, model = fit, use.initial.values = TRUE),
        tbats = tbats(history, model = fit, use.parallel = FALSE),
        nnar = forecast::nnetar(history, model = fit, parallel = FALSE))
    }
    fc <- forecast(current, h = 1)
  }
  prediction <- as.numeric(fc$mean)[1]
  rows[[i]] <- data.frame(
    target_index = t - 1L, origin_index = t - 2L,
    timestamp = input$timestamp[t], model = name,
    prediction_raw = prediction, prediction = max(0, prediction),
    parameter_refit = refitted, seed = seed,
    history_start_index = history_start - 1L,
    model_spec = fc$method,
    elapsed_seconds = proc.time()[[3]] - elapsed_start,
    stringsAsFactors = FALSE)
  if (i %% refit_every == 0L || i == length(origins)) {
    cat(sprintf("%s: %d/%d origins, %.1fs\n", name, i, length(origins), proc.time()[[3]] - started))
    flush.console()
  }
}
write.csv(do.call(rbind, rows), output, row.names = FALSE)
