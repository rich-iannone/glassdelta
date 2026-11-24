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

# ── Effect sizes: escalc() ───────────────────────────────────────────────────
#
# One row per study, in tests/fixtures/metafor_es.csv: `case` (glassdelta measure|dataset),
# `study`, the input columns (metafor names; empty when unused) and metafor's `yi` and `vi`.
# escalc() runs at its defaults: add = 1/2, to = "only0", vtype = "LS", correct = TRUE.

es_rows <- list()
add_es <- function(measure, dataset, inputs, metafor_measure = measure) {
  args <- c(list(measure = metafor_measure), as.list(inputs))
  es <- suppressWarnings(do.call(escalc, args))  # e.g. "unusually large SMD values"
  out <- data.frame(case = paste(measure, dataset, sep = "|"), study = seq_len(nrow(inputs)))
  for (col in names(inputs)) out[[col]] <- sprintf("%.17g", inputs[[col]])
  out$yi <- sprintf("%.17g", c(es$yi))
  out$vi <- sprintf("%.17g", c(es$vi))
  es_rows[[length(es_rows) + 1]] <<- out
}

two_by_two <- list(
  bcg   = with(dat.bcg, data.frame(ai = tpos, bi = tneg, ci = cpos, di = cneg)),
  # Zero cells, including a double-zero study (metafor keeps it: drop00 = FALSE).
  zeros = data.frame(ai = c(0, 3, 12, 0, 5), bi = c(20, 17, 8, 25, 0),
                     ci = c(4, 0, 10, 0, 7), di = c(16, 20, 10, 25, 13))
)
for (d in names(two_by_two)) {
  for (meas in c("OR", "RR", "RD", "PETO")) add_es(meas, d, two_by_two[[d]])
}

means <- list(
  normand = with(dat.normand1999, data.frame(m1i, sd1i, n1i, m2i, sd2i, n2i)),
  curtis  = with(dat.curtis1998, data.frame(m1i, sd1i, n1i, m2i, sd2i, n2i))
)
for (d in names(means)) {
  for (meas in c("SMD", "MD", "ROM", "CVR")) add_es(meas, d, means[[d]])
  add_es("VR", d, means[[d]][c("sd1i", "n1i", "sd2i", "n2i")])
}
# A single mean; glassdelta takes the standard error rather than the SD and n.
mn <- with(dat.normand1999, data.frame(mi = m1i, sdi = sd1i, ni = n1i))
add_es("MN", "normand", mn)

cors <- with(dat.molloy2014, data.frame(ri, ni))
for (meas in c("COR", "ZCOR")) add_es(meas, "molloy", cors)

props <- list(
  pritz = with(dat.pritz1997, data.frame(xi, ni)),
  # xi = 0 and xi = ni, where PLO needs a continuity correction.
  edge  = data.frame(xi = c(0, 5, 20, 1), ni = c(20, 20, 20, 40))
)
for (d in names(props)) {
  for (meas in c("PLO", "PFT")) add_es(meas, d, props[[d]])
  add_es("PRAW", d, props[[d]], metafor_measure = "PR")
}

rates <- list(
  hart  = with(dat.hart1999, data.frame(x1i, t1i, x2i, t2i)),
  zeros = data.frame(x1i = c(0, 4, 9), t1i = c(100, 120, 90),
                     x2i = c(3, 0, 6), t2i = c(110, 100, 95))
)
for (d in names(rates)) {
  add_es("IRR", d, rates[[d]])
  # glassdelta's IR is the log incidence rate, which is metafor's IRLN.
  add_es("IR", d, with(rates[[d]], data.frame(xi = x1i, ti = t1i)), metafor_measure = "IRLN")
}

# Pre-post data for the treatment groups in Morris (2008), as in the escalc() examples.
morris <- data.frame(m_pre = c(30.6, 23.5, 0.5, 53.4, 35.6), m_post = c(38.5, 26.8, 0.7, 75.9, 36.0),
                     sd_pre = c(15.0, 3.1, 0.1, 14.5, 4.7), sd_post = c(11.6, 4.1, 0.1, 4.4, 4.6),
                     ni = c(20, 50, 9, 10, 14), ri = c(0.47, 0.64, 0.77, 0.89, 0.44))
# Post minus pre, standardized by the pre-test SD (SMCR) or by the SD of the change scores (SMCC).
add_es("SMCR", "morris", with(morris, data.frame(m1i = m_post, m2i = m_pre, sd1i = sd_pre, ni, ri)))
add_es("SMCC", "morris", with(morris, data.frame(m1i = m_post, m2i = m_pre, sd1i = sd_post,
                                                 sd2i = sd_pre, ni, ri)))

input_cols <- unique(unlist(lapply(es_rows, function(r) setdiff(names(r), c("case", "study", "yi", "vi")))))
es_out <- do.call(rbind, lapply(es_rows, function(r) {
  for (col in setdiff(input_cols, names(r))) r[[col]] <- ""
  r[c("case", "study", input_cols, "yi", "vi")]
}))
write.csv(es_out, "tests/fixtures/metafor_es.csv", row.names = FALSE)
cat("Wrote", nrow(es_out), "rows to tests/fixtures/metafor_es.csv\n")
