# Generate R-parity fixtures for glassdelta.
#
# Usage (from the repository root, with metafor installed):
#
#   Rscript tests/rparity/make_fixtures.R
#
# Writes tests/fixtures/metafor_pubbias.csv with columns `case`, `key`, `value`. Cases that
# metafor refuses to fit are recorded with key `error`. The tests in tests/test_rparity.py read
# this file, so CI does not need R.

suppressMessages(library(metafor))

rows <- list()
add <- function(case, ...) {
  vals <- list(...)
  for (k in names(vals)) {
    rows[[length(rows) + 1]] <<- data.frame(
      case = case, key = k, value = format(vals[[k]], digits = 15), stringsAsFactors = FALSE
    )
  }
}

add("meta", metafor_version = as.character(packageVersion("metafor")))

# A simulated funnel (true effect 0.2) with imprecise, non-significant studies suppressed.
sel_yi <- c(0.396, 0.198, 0.571, 0.221, 0.211, 0.576, 0.628, 1.19, 0.312, 0.054, 0.24, 0.188,
            0.393, 0.509, 0.679)
sel_sei <- c(0.185, 0.052, 0.42, 0.186, 0.175, 0.277, 0.498, 0.495, 0.147, 0.122, 0.07, 0.066,
             0.282, 0.463, 0.333)

datasets <- list(
  bcg_rr = escalc("RR", ai = tpos, bi = tneg, ci = cpos, di = cneg, data = dat.bcg),
  bcg_or = escalc("OR", ai = tpos, bi = tneg, ci = cpos, di = cneg, data = dat.bcg),
  sel    = data.frame(yi = sel_yi, vi = sel_sei^2)
)

for (d in names(datasets)) {
  dat <- datasets[[d]]

  rl <- regtest(rma(yi, vi, data = dat), model = "lm")
  add(paste("egger_lm", d, sep = "|"),
      stat = rl$zval, pval = rl$pval, limit = rl$est, lo = rl$ci.lb, hi = rl$ci.ub)

  for (meth in c("REML", "FE", "DL", "ML", "PM")) {
    res <- rma(yi, vi, data = dat, method = meth)

    rt <- regtest(res)
    add(paste("egger", d, meth, sep = "|"),
        stat = rt$zval, pval = rt$pval, limit = rt$est, lo = rt$ci.lb, hi = rt$ci.ub,
        tau2 = rt$fit$tau2)

    if (meth %in% c("REML", "DL")) {
      rk <- regtest(rma(yi, vi, data = dat, method = meth, test = "knha"))
      add(paste("egger_hk", d, meth, sep = "|"),
          stat = rk$zval, pval = rk$pval, limit = rk$est, lo = rk$ci.lb, hi = rk$ci.ub,
          tau2 = rk$fit$tau2)
    }

    for (side in c("left", "right")) {
      for (est in c("L0", "R0", "Q0")) {
        case <- paste("trimfill", d, meth, side, est, sep = "|")
        tf <- tryCatch(
          suppressWarnings(trimfill(res, side = side, estimator = est)),
          error = function(e) NULL
        )
        if (is.null(tf)) {
          add(case, error = TRUE)
        } else {
          add(case, k0 = tf$k0, se_k0 = tf$se.k0, estimate = c(tf$beta), tau2 = tf$tau2)
        }
      }
    }
  }
}

out <- do.call(rbind, rows)
dir.create("tests/fixtures", showWarnings = FALSE)
write.csv(out, "tests/fixtures/metafor_pubbias.csv", row.names = FALSE)
cat("Wrote", nrow(out), "rows to tests/fixtures/metafor_pubbias.csv\n")
