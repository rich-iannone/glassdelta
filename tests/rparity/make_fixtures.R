# Generate R-parity fixtures for glassdelta.
#
# Usage (from the repository root, with metafor installed):
#
#   Rscript tests/rparity/make_fixtures.R
#
# metafor >= 5.2-1 is needed. On R versions for which CRAN no longer builds current binaries,
# install it from source (it needs no compilation):
#
#   install.packages("metafor", type = "source")
#
# Writes one CSV per estimator family to tests/fixtures/, with columns `case`, `key`, `value`.
# Cases that metafor refuses to fit are recorded with key `error`. Datasets that are not rebuilt
# from raw data in Python are written to tests/fixtures/metafor_data.csv (`dataset`, `yi`, `vi`,
# `x`). The tests in tests/test_rparity.py read these files, so CI does not need R.
#
# Every fit uses tight convergence settings, so that the fixtures hold the exact solutions rather
# than metafor's default stopping points (a τ² change of 1e-5; uniroot tolerance ~1.2e-4).

suppressMessages(library(metafor))

TIGHT <- list(threshold = 1e-12, tol = 1e-12, maxiter = 1000)
# metafor's threshold is an absolute change in τ²; for raw-unit data with τ² ~ 1e5, 1e-12 is
# below double precision, so scale it to the data.
tight_for <- function(dat) modifyList(TIGHT, list(threshold = 1e-12 * max(1, var(dat$yi))))

rows <- list()
add <- function(case, ...) {
  vals <- list(...)
  for (k in names(vals)) {
    rows[[length(rows) + 1]] <<- data.frame(
      case = case, key = k, value = format(vals[[k]], digits = 15), stringsAsFactors = FALSE
    )
  }
}
write_fixture <- function(name) {
  out <- do.call(rbind, rows)
  path <- file.path("tests/fixtures", paste0("metafor_", name, ".csv"))
  write.csv(out, path, row.names = FALSE)
  cat("Wrote", nrow(out), "rows to", path, "\n")
  rows <<- list()
}
dir.create("tests/fixtures", showWarnings = FALSE)

# A simulated funnel (true effect 0.2) with imprecise, non-significant studies suppressed.
sel_yi <- c(0.396, 0.198, 0.571, 0.221, 0.211, 0.576, 0.628, 1.19, 0.312, 0.054, 0.24, 0.188,
            0.393, 0.509, 0.679)
sel_sei <- c(0.185, 0.052, 0.42, 0.186, 0.175, 0.277, 0.498, 0.495, 0.147, 0.122, 0.07, 0.066,
             0.282, 0.463, 0.333)

bcg_rr <- escalc("RR", ai = tpos, bi = tneg, ci = cpos, di = cneg, data = dat.bcg)

# ── Publication bias: regtest() and trimfill() ───────────────────────────────

add("meta", metafor_version = as.character(packageVersion("metafor")))

datasets <- list(
  bcg_rr = bcg_rr,
  bcg_or = escalc("OR", ai = tpos, bi = tneg, ci = cpos, di = cneg, data = dat.bcg),
  sel    = data.frame(yi = sel_yi, vi = sel_sei^2)
)

for (d in names(datasets)) {
  dat <- datasets[[d]]

  rl <- regtest(rma(yi, vi, data = dat, control = TIGHT), model = "lm")
  add(paste("egger_lm", d, sep = "|"),
      stat = rl$zval, pval = rl$pval, limit = rl$est, lo = rl$ci.lb, hi = rl$ci.ub)

  for (meth in c("REML", "FE", "DL", "ML", "PM", "EB", "SJ")) {
    res <- rma(yi, vi, data = dat, method = meth, control = TIGHT)

    rt <- regtest(res)
    add(paste("egger", d, meth, sep = "|"),
        stat = rt$zval, pval = rt$pval, limit = rt$est, lo = rt$ci.lb, hi = rt$ci.ub,
        tau2 = rt$fit$tau2)

    if (meth %in% c("REML", "DL")) {
      rk <- regtest(rma(yi, vi, data = dat, method = meth, test = "knha", control = TIGHT))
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
          # trimfill() refits the filled data without passing on `control`, so that fit stops at
          # metafor's default threshold. Refit metafor's filled data with the tight settings.
          fit <- suppressWarnings(rma(tf$yi, tf$vi, method = meth, control = TIGHT))
          add(case, k0 = tf$k0, se_k0 = tf$se.k0, estimate = c(fit$beta), tau2 = fit$tau2)
        }
      }
    }
  }
}

write_fixture("pubbias")

# ── τ² estimators: rma() and confint() ───────────────────────────────────────

normand <- escalc("MD", m1i = m1i, sd1i = sd1i, n1i = n1i, m2i = m2i, sd2i = sd2i, n2i = n2i,
                  data = dat.normand1999)
molloy <- escalc("ZCOR", ri = ri, ni = ni, data = dat.molloy2014)

tau2_data <- list(
  # Log risk ratios, k = 13; moderator: absolute latitude.
  bcg_rr  = data.frame(yi = bcg_rr$yi, vi = bcg_rr$vi, x = dat.bcg$ablat),
  # Raw mean differences in days (k = 9): τ² is in the hundreds. Moderator: study number, an
  # arbitrary covariate.
  normand = data.frame(yi = normand$yi, vi = normand$vi, x = dat.normand1999$study),
  # Fisher-z correlations (k = 16): small τ²; moderator: mean age.
  molloy  = data.frame(yi = molloy$yi, vi = molloy$vi, x = dat.molloy2014$meanage),
  # Raw-unit outcomes with τ² ~ 1e5, far above glassdelta's former cap of max(100, 10·k·max vi).
  rawunit = data.frame(yi = c(1200, 850, 1430, 990, 1610, 700),
                       vi = c(4, 9, 6.25, 16, 2.25, 12), x = 1:6),
  # BCG trials 5, 7, 9, 11: the REML likelihood has a local maximum, and its global maximum is
  # at τ² = 0.
  bimodal = data.frame(yi = bcg_rr$yi[c(5, 7, 9, 11)], vi = bcg_rr$vi[c(5, 7, 9, 11)],
                       x = dat.bcg$ablat[c(5, 7, 9, 11)]),
  # The trim-and-fill dataset above; τ² = 0 under REML and ML.
  sel     = data.frame(yi = sel_yi, vi = sel_sei^2, x = seq_along(sel_yi))
)

data_rows <- do.call(rbind, lapply(names(tau2_data), function(d) {
  data.frame(dataset = d, yi = format(c(tau2_data[[d]]$yi), digits = 17),
             vi = format(c(tau2_data[[d]]$vi), digits = 17), x = tau2_data[[d]]$x)
}))
write.csv(data_rows, "tests/fixtures/metafor_data.csv", row.names = FALSE)
cat("Wrote", nrow(data_rows), "rows to tests/fixtures/metafor_data.csv\n")

add("meta", metafor_version = as.character(packageVersion("metafor")))

for (d in names(tau2_data)) {
  dat <- tau2_data[[d]]
  ctl <- tight_for(dat)
  for (meth in c("DL", "REML", "ML", "PM", "EB", "SJ")) {
    res <- suppressWarnings(rma(yi, vi, data = dat, method = meth, control = ctl))
    hk <- suppressWarnings(rma(yi, vi, data = dat, method = meth, test = "knha", control = ctl))
    add(paste("tau2", d, meth, sep = "|"),
        tau2 = res$tau2, estimate = c(res$beta), se = res$se, se_hk = hk$se)

    if (d != "bimodal") {  # k = 4 leaves too few degrees of freedom for a slope plus τ²
      rm <- suppressWarnings(rma(yi, vi, mods = ~ x, data = dat, method = meth, control = ctl))
      add(paste("tau2_mods", d, meth, sep = "|"),
          tau2 = rm$tau2, b0 = rm$beta[1], b1 = rm$beta[2])
    }
  }

  # The Q-profile CI does not depend on the τ² estimator.
  ci <- confint(rma(yi, vi, data = dat, control = ctl), control = list(tol = 1e-12))
  add(paste("tau2_ci", d, sep = "|"),
      tau2_lo = ci$random["tau^2", "ci.lb"], tau2_hi = ci$random["tau^2", "ci.ub"],
      i2_lo = ci$random["I^2(%)", "ci.lb"], i2_hi = ci$random["I^2(%)", "ci.ub"])
}

write_fixture("tau2")
