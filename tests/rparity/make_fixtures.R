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
# `x`), and the datasets glassdelta bundles to tests/fixtures/metafor_dat_*.csv, as they are. The
# tests in tests/test_rparity.py read these files, so CI does not need R.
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

  # Other predictors. The sample sizes are the `ni` attribute that escalc() attaches (none for
  # `sel`, so its sample-size predictors error). Fits: the classic lm test, three τ² methods, and
  # REML with the Knapp-Hartung adjustment.
  for (pred in c("vi", "ni", "ninv", "sqrtni", "sqrtninv")) {
    for (fit in c("lm", "REML", "FE", "DL", "REML-knha")) {
      case <- paste("egger_pred", d, pred, fit, sep = "|")
      meth <- sub("-knha", "", fit)
      res <- rma(yi, vi, data = dat, method = if (fit == "lm") "REML" else meth,
                 test = if (grepl("knha", fit)) "knha" else "z", control = TIGHT)
      rt <- tryCatch(regtest(res, model = if (fit == "lm") "lm" else "rma", predictor = pred),
                     error = function(e) NULL)
      if (is.null(rt)) {
        add(case, error = TRUE)
        next
      }
      if (fit == "lm") {
        cf <- coef(summary(rt$fit))
        add(case, stat = rt$zval, pval = rt$pval, bias = cf[2, 1], se = cf[2, 2], tau2 = 0)
      } else {
        add(case, stat = rt$zval, pval = rt$pval, bias = rt$fit$beta[2], se = rt$fit$se[2],
            tau2 = rt$fit$tau2)
      }
      if (!is.null(rt$est)) add(case, limit = rt$est, lo = rt$ci.lb, hi = rt$ci.ub)
    }
  }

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

    # "auto" leaves `side` out, so trimfill() chooses it from the slope of yi on sqrt(vi).
    for (side in c("left", "right", "auto")) {
      for (est in c("L0", "R0", "Q0")) {
        case <- paste("trimfill", d, meth, side, est, sep = "|")
        tf <- tryCatch(
          suppressWarnings(if (side == "auto") trimfill(res, estimator = est)
                           else trimfill(res, side = side, estimator = est)),
          error = function(e) NULL
        )
        if (is.null(tf)) {
          add(case, error = TRUE)
        } else {
          # trimfill() refits the filled data without passing on `control`, so that fit stops at
          # metafor's default threshold. Refit metafor's filled data with the tight settings.
          fit <- suppressWarnings(rma(tf$yi, tf$vi, method = meth, control = TIGHT))
          add(case, k0 = tf$k0, se_k0 = tf$se.k0, estimate = c(fit$beta), tau2 = fit$tau2,
              side = tf$side)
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

# Datasets used only by the selection-model fixtures below.
sel_data <- list(
  # Lung cancer in nonsmokers exposed to spousal smoking: log odds ratios, k = 37.
  hackshaw = data.frame(yi = dat.hackshaw1998$yi, vi = dat.hackshaw1998$vi,
                        x = seq_len(nrow(dat.hackshaw1998)))
)

# Hard cases for the τ² estimators only (found by tests/test_properties.py). Fisher scoring
# oscillates on the first two (REML and ML respectively); metafor needs `stepadj = 0.5` for them.
# On the third, one sampling variance is 1e9 times smaller than the others.
tau2_hard <- list(
  fs_cycle_reml = data.frame(yi = c(0, 0, 0, 0, 0, 1), vi = c(1, 1, 1, 1, 1, 0.125), x = 1:6),
  fs_cycle_ml   = data.frame(yi = c(0, 0, 0, 2, 0, 0, 0, 0), vi = c(1, 1, 1, 0.25, 1, 1, 1, 1),
                             x = 1:8),
  tiny_vi       = data.frame(yi = c(0.5, 0, 1), vi = c(1e-9, 1, 1), x = 1:3)
)

# Large, very significant log odds ratios (z from 4.9 to 9.8), for puniform() only.
pu_extra <- list(
  large_or = local({
    es <- escalc("OR", ai = c(100, 95, 90, 85, 80), bi = c(10, 15, 20, 25, 30),
                 ci = c(10, 15, 20, 25, 30), di = c(100, 95, 90, 85, 80))
    data.frame(yi = c(es$yi), vi = es$vi, x = 1:5)
  })
)

all_data <- c(tau2_data, sel_data)
data_rows <- do.call(rbind, lapply(names(c(all_data, tau2_hard, pu_extra)), function(d) {
  dat <- c(all_data, tau2_hard, pu_extra)[[d]]
  data.frame(dataset = d, yi = format(c(dat$yi), digits = 17),
             vi = format(c(dat$vi), digits = 17), x = dat$x)
}))
write.csv(data_rows, "tests/fixtures/metafor_data.csv", row.names = FALSE)
cat("Wrote", nrow(data_rows), "rows to tests/fixtures/metafor_data.csv\n")

add("meta", metafor_version = as.character(packageVersion("metafor")))

for (d in names(c(tau2_data, tau2_hard))) {
  dat <- c(tau2_data, tau2_hard)[[d]]
  ctl <- tight_for(dat)
  if (d %in% names(tau2_hard)) ctl <- modifyList(ctl, list(stepadj = 0.5, maxiter = 10000))
  for (meth in c("DL", "REML", "ML", "PM", "EB", "SJ")) {
    res <- suppressWarnings(rma(yi, vi, data = dat, method = meth, control = ctl))
    hk <- suppressWarnings(rma(yi, vi, data = dat, method = meth, test = "knha", control = ctl))
    add(paste("tau2", d, meth, sep = "|"),
        tau2 = res$tau2, estimate = c(res$beta), se = res$se, se_hk = hk$se)

    # k = 4 (bimodal) or 3 (tiny_vi) leaves too few degrees of freedom for a slope plus τ².
    if (!d %in% c("bimodal", "tiny_vi")) {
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

# ── Selection models: selmodel(type = "stepfun") ─────────────────────────────
#
# optim()'s default reltol (~1.5e-8) and finite-difference step (1e-3) leave the estimates good to
# only ~1e-6, so tighten both; the estimates are then stable to ~1e-9 and the SEs to ~1e-8.
# Cases where an interval is empty (and its weight runs to a bound) are left to the unit tests,
# except `sel|greater|4step`, where the weight of the last interval goes to 0.

add("meta", metafor_version = as.character(packageVersion("metafor")))

sel_cases <- list(
  list(d = "hackshaw", alt = "greater",   name = "3psm",  steps = 0.025),
  list(d = "hackshaw", alt = "greater",   name = "4step", steps = c(0.025, 0.10, 0.50)),
  list(d = "hackshaw", alt = "two.sided", name = "3psm",  steps = 0.05),
  list(d = "bcg_rr",   alt = "two.sided", name = "3psm",  steps = 0.05),
  list(d = "bcg_rr",   alt = "less",      name = "3psm",  steps = 0.025),
  list(d = "sel",      alt = "greater",   name = "3psm",  steps = 0.025),
  list(d = "sel",      alt = "greater",   name = "4step", steps = c(0.025, 0.10, 0.50)),
  list(d = "sel",      alt = "two.sided", name = "3psm",  steps = 0.05)
)

for (sc in sel_cases) {
  dat <- all_data[[sc$d]]
  n_par <- 2 + length(sc$steps) + 1
  ctl <- list(reltol = 1e-15, ndeps = rep(1e-6, n_par), maxit = 100000)
  for (meth in c("REML", "FE")) {
    res <- rma(yi, vi, data = dat, method = meth, control = TIGHT)
    sm <- suppressWarnings(selmodel(res, type = "stepfun", steps = sc$steps,
                                    alternative = sc$alt, control = ctl))
    vals <- list(estimate = c(sm$beta), se = sm$se, tau2 = sm$tau2, se_tau2 = sm$se.tau2,
                 ll = sm$ll, ll0 = sm$ll0, lrt = sm$LRT, lrt_df = sm$LRTdf, lrt_pval = sm$LRTp,
                 lrt_tau2 = sm$LRT.tau2, n = paste(sm$ptable$k, collapse = ";"))
    for (j in seq_along(sm$delta)) {
      vals[[paste0("delta", j)]] <- sm$delta[j]
      vals[[paste0("se_delta", j)]] <- sm$se.delta[j]
    }
    do.call(add, c(list(paste("selmodel", sc$d, sc$alt, sc$name, meth, sep = "|")), vals))
  }
}

write_fixture("selmodel")

# ── p-uniform: puniform::puniform() ──────────────────────────────────────────
#
# puniform >= 0.2.7 is needed (0.2.8 changed only hybrid(), puni_star() and the snapshot
# functions). Its source build needs gfortran; without one, install the CRAN binary:
#
#   install.packages("puniform", type = "binary")
#
# puniform() finds its roots with an internal bisect() whose tolerance is 1e-4, so the P, LNP and
# LN1MINP estimates and CIs are good to only ~5e-5. Run them with a 1e-13 tolerance instead.
# method = "ML" uses optimize() and uniroot() at their default tolerances, and those can't be
# passed in. So refit it here, with the package's own likelihood (puniform:::ml) and LR test: the
# estimate solves the score equation of that likelihood, and the CI bounds solve the LR equation.

suppressMessages(library(puniform))
pu_ns <- asNamespace("puniform")
pu_bisect <- get("bisect", envir = pu_ns)
assignInNamespace("bisect", function(func, lo, hi, tol = 1e-4, verbose = FALSE, ...) {
  pu_bisect(func, lo, hi, tol = 1e-13, verbose = verbose, ...)
}, ns = "puniform")

pu_ml_refit <- function(r, yi, vi, alpha, side) {
  es <- puniform:::escompute(yi = yi, vi = vi, alpha = alpha / 2, side = side, measure = "SPE")
  sub <- es[es$pval < alpha / 2, ]
  ll <- function(d) puniform:::ml(d, yi = sub$yi, vi = sub$vi, zcv = sub$zcv)
  score <- function(d) {  # derivative of puniform:::ml
    s <- sqrt(sub$vi)
    u <- sub$zcv - d / s
    sum((sub$yi / s - d / s - exp(dnorm(u, log = TRUE) - pnorm(u, lower.tail = FALSE,
                                                               log.p = TRUE))) / s)
  }
  # puniform() works on the right-sided scale, so flip a left-sided fit back to it.
  sgn <- if (side == "left") -1 else 1
  est0 <- sgn * r$est
  est <- uniroot(score, est0 + c(-0.1, 0.1), tol = 1e-14)$root
  stopifnot(abs(est - est0) < 1e-4, ll(est) >= ll(est0))
  lr <- function(d) puniform:::LR_test(d.alt = est, d.null = d, yi = sub$yi, vi = sub$vi,
                                       zcv = sub$zcv) - qchisq(0.95, df = 1)
  b <- sort(sgn * c(r$ci.lb, r$ci.ub))
  lb <- uniroot(lr, c(b[1] - 0.05, est), tol = 1e-14)$root
  ub <- uniroot(lr, c(est, b[2] + 0.05), tol = 1e-14)$root
  est_fe <- sum(es$yi / es$vi) / sum(1 / es$vi)
  L0 <- puniform:::LR_test(d.alt = est, d.null = 0, yi = sub$yi, vi = sub$vi, zcv = sub$zcv)
  Lpb <- puniform:::LR_test(d.alt = est, d.null = est_fe, yi = sub$yi, vi = sub$vi, zcv = sub$zcv)
  ci <- sort(sgn * c(lb, ub))
  modifyList(r, list(est = sgn * est, ci.lb = ci[1], ci.ub = ci[2],
                     L.0 = L0, pval.0 = pchisq(L0, df = 1, lower.tail = FALSE),
                     L.pb = Lpb, pval.pb = pchisq(Lpb, df = 1, lower.tail = FALSE)))
}

add("meta", puniform_version = as.character(packageVersion("puniform")))

pu_cases <- list(
  list(d = "hackshaw", side = "right", alpha = 0.05),
  list(d = "hackshaw", side = "right", alpha = 0.10),
  list(d = "bcg_rr",   side = "left",  alpha = 0.05),
  list(d = "sel",      side = "right", alpha = 0.05),
  list(d = "molloy",   side = "right", alpha = 0.05),
  list(d = "molloy",   side = "right", alpha = 0.10),
  list(d = "large_or", side = "right", alpha = 0.05)
)

for (pc in pu_cases) {
  dat <- c(all_data, pu_extra)[[pc$d]]
  for (meth in c("P", "LNP", "LN1MINP", "ML")) {
    r <- puniform(yi = dat$yi, vi = dat$vi, alpha = pc$alpha, side = pc$side, method = meth)
    # Every case is in the range where puniform() computes tail probabilities exactly, rather
    # than through its asymptotic approximation (approx_puni).
    stopifnot(r$approx.est == 0, r$approx.ci.lb == 0, r$approx.0.imp == 0, r$approx.pb == 0)
    if (meth == "ML") r <- pu_ml_refit(r, dat$yi, dat$vi, pc$alpha, pc$side)
    add(paste("puniform", pc$d, pc$side, pc$alpha, meth, sep = "|"),
        estimate = r$est, ci_lb = r$ci.lb, ci_ub = r$ci.ub, ksig = r$ksig,
        L0 = r$L.0, pval0 = r$pval.0, Lpb = r$L.pb, pvalpb = r$pval.pb,
        est_fe = r$est.fe, se_fe = r$se.fe, ci_lb_fe = r$ci.lb.fe, ci_ub_fe = r$ci.ub.fe)
  }
}

assignInNamespace("bisect", pu_bisect, ns = "puniform")
write_fixture("puniform")

# ── Robust variance estimation: robumeta::robu() ─────────────────────────────
#
# robumeta >= 2.1 and clubSandwich >= 0.5.10 (CRAN binaries are fine). robu() is closed form, and
# every case is checked here against clubSandwich's coef_test(): with small = TRUE against CR2 with
# Satterthwaite df, and with small = FALSE (CR0 scaled by N / (N - p), df = N - p) against CR1p
# with test = "naive-tp".
# The datasets go to tests/fixtures/robumeta_data.csv (`dataset`, `study`, `yi`, `vi`, `x1`...).

suppressMessages({library(robumeta); library(clubSandwich)})

corr_only1 <- transform(corrdat, only1 = as.numeric(studyid == 1))
rve_data <- list(
  # Correlated effects: 172 effects in 39 studies.
  corr       = list(d = corrdat, study = "studyid", y = "effectsize", v = "var",
                    x = c("males", "college", "binge")),
  # A covariate that is nonzero in one study only, so that study's I - H_jj is singular and CR2
  # needs a generalized inverse.
  corr_only1 = list(d = corr_only1, study = "studyid", y = "effectsize", v = "var",
                    x = c("males", "only1")),
  # Hierarchical effects: 68 effects in 15 studies.
  hier       = list(d = hierdat, study = "studyid", y = "effectsize", v = "var",
                    x = c("binge", "followup", "sreport", "age")),
  # Intercept only: 179 effects in 66 studies.
  hedges     = list(d = hedgesdat, study = "study", y = "effectsize", v = "vareffsize",
                    x = character(0)),
  # 300 effects in 28 studies.
  sm         = list(d = corrdat.sm, study = "studynum", y = "effect.size", v = "var.eff.size",
                    x = c("personal", "perwhite", "wave")),
  # Intercept only, 9 studies with character labels.
  osw        = list(d = oswald2013.ex1, study = "Study", y = "effect.size", v = "var.eff.size",
                    x = character(0))
)

rve_rows <- do.call(rbind, lapply(names(rve_data), function(n) {
  r <- rve_data[[n]]
  out <- data.frame(dataset = n, study = as.character(r$d[[r$study]]),
                    yi = sprintf("%.17g", r$d[[r$y]]), vi = sprintf("%.17g", r$d[[r$v]]))
  for (j in 1:4) {
    out[[paste0("x", j)]] <- if (j <= length(r$x)) sprintf("%.17g", r$d[[r$x[j]]]) else ""
  }
  out
}))
write.csv(rve_rows, "tests/fixtures/robumeta_data.csv", row.names = FALSE)
cat("Wrote", nrow(rve_rows), "rows to tests/fixtures/robumeta_data.csv\n")

add("meta", robumeta_version = as.character(packageVersion("robumeta")),
    clubSandwich_version = as.character(packageVersion("clubSandwich")))

rve_cases <- list(
  list(d = "corr",       model = "CORR", rho = 0.8, small = TRUE),
  list(d = "corr",       model = "CORR", rho = 0.8, small = FALSE),
  list(d = "corr",       model = "CORR", rho = 0,   small = TRUE),
  list(d = "corr",       model = "CORR", rho = 1,   small = TRUE),
  list(d = "corr",       model = "HIER", rho = 0.8, small = TRUE),
  list(d = "corr_only1", model = "CORR", rho = 0.8, small = TRUE),
  list(d = "hier",       model = "HIER", rho = 0.8, small = TRUE),
  list(d = "hier",       model = "HIER", rho = 0.8, small = FALSE),
  list(d = "hier",       model = "CORR", rho = 0.8, small = TRUE),
  list(d = "hedges",     model = "CORR", rho = 0.8, small = TRUE),
  list(d = "hedges",     model = "CORR", rho = 0.8, small = FALSE),
  list(d = "sm",         model = "CORR", rho = 0.8, small = TRUE),
  list(d = "sm",         model = "HIER", rho = 0.8, small = TRUE),
  list(d = "osw",        model = "CORR", rho = 0.8, small = TRUE)
)

for (rc in rve_cases) {
  r <- rve_data[[rc$d]]
  dat <- data.frame(y = r$d[[r$y]], v = r$d[[r$v]], s = r$d[[r$study]], r$d[r$x])
  form <- reformulate(if (length(r$x)) r$x else "1", response = "y")
  f <- robu(form, data = dat, studynum = s, var.eff.size = v, modelweights = rc$model,
            rho = rc$rho, small = rc$small)
  tab <- f$reg_table
  if (rc$small) {
    ct <- coef_test(f, vcov = "CR2", test = "Satterthwaite")
    stopifnot(isTRUE(all.equal(tab$SE, ct$SE, tolerance = 1e-10)),
              isTRUE(all.equal(tab$dfs, ct$df_Satt, tolerance = 1e-10)))
  } else {
    ct <- coef_test(f, vcov = "CR1p", test = "naive-tp")
    stopifnot(isTRUE(all.equal(tab$SE, ct$SE, tolerance = 1e-10)),
              isTRUE(all.equal(tab$dfs, ct$df_t, tolerance = 1e-10)))
  }
  vals <- list(p = nrow(tab), n_clusters = f$N, k = f$M, tau2 = c(f$mod_info$tau.sq),
               omega2 = if (rc$model == "HIER") c(f$mod_info$omega.sq) else NA,
               i2 = if (rc$model == "CORR") c(f$mod_info$I.2) else NA)
  for (j in seq_len(nrow(tab))) {
    vals[[paste0("b", j)]] <- tab$b.r[j]
    vals[[paste0("se", j)]] <- tab$SE[j]
    vals[[paste0("df", j)]] <- tab$dfs[j]
    vals[[paste0("pval", j)]] <- tab$prob[j]
    vals[[paste0("ci_lb", j)]] <- tab$CI.L[j]
    vals[[paste0("ci_ub", j)]] <- tab$CI.U[j]
  }
  case <- paste("rve", rc$d, rc$model, rc$rho, if (rc$small) "small" else "nosmall", sep = "|")
  do.call(add, c(list(case), vals))
}

write_fixture("rve")

# ── Fail-safe N: fsn() ───────────────────────────────────────────────────────
#
# Closed form. Datasets: bcg_or above, those in metafor_data.csv, and `null` below (not
# significant, so Rosenthal's and Rosenberg's N are 0). Orwin's default target est/2 always gives
# N = k up to rounding error, which checks the near-integer rounding. The other Orwin cases pass
# `target_in` explicitly: 0.3 times the unweighted mean (weighted = FALSE), -0.37 times the
# weighted mean (opposite sign, which fsn() flips) and twice the weighted mean (beyond it, N = 0).

add("meta", metafor_version = as.character(packageVersion("metafor")))

fsn_null <- data.frame(yi = c(0.12, -0.20, 0.05, -0.08, 0.15, 0.02),
                       vi = c(0.04, 0.05, 0.03, 0.06, 0.04, 0.05))
fsn_data <- c(list(bcg_or = datasets$bcg_or), all_data, list(null = fsn_null))
for (d in names(fsn_data)) {
  dat <- fsn_data[[d]]
  for (a in c(0.05, 0.01)) {
    f <- fsn(dat$yi, dat$vi, type = "Rosenthal", alpha = a)
    add(paste("fsn_rosenthal", d, a, sep = "|"), fsnum = f$fsnum, pval = f$pval)
    f <- fsn(dat$yi, dat$vi, type = "Rosenberg", alpha = a)
    add(paste("fsn_rosenberg", d, a, sep = "|"), fsnum = f$fsnum, pval = f$pval, est = f$est)
  }
  f <- fsn(dat$yi, dat$vi, type = "Orwin")
  add(paste("fsn_orwin", d, "default", sep = "|"), fsnum = f$fsnum, est = f$est, target = f$target)
  est <- f$est
  t_in <- 0.3 * mean(dat$yi)
  f <- fsn(dat$yi, dat$vi, type = "Orwin", target = t_in, weighted = FALSE)
  add(paste("fsn_orwin", d, "unweighted", sep = "|"),
      target_in = t_in, fsnum = f$fsnum, est = f$est, target = f$target)
  for (nm in c("flipped", "beyond")) {
    t_in <- if (nm == "flipped") -0.37 * est else 2 * est
    f <- fsn(dat$yi, dat$vi, type = "Orwin", target = t_in)
    add(paste("fsn_orwin", d, nm, sep = "|"),
        target_in = t_in, fsnum = f$fsnum, est = f$est, target = f$target)
  }
}
write_fixture("fsn")

# ── Equivalence (TOST) ───────────────────────────────────────────────────────
#
# metafor has no TOST function, so the reference is rma() itself. The (1 − 2α) CI is rma()'s CI
# at level 100(1 − 2α). The one-sided p-values come from the z or t(k − 1) statistic, and are
# checked against rma()'s own test of the shifted data yi − bound. The bounds are est − 2.5·se
# and est + 3·se ("inside"), or est − 1.2·se and est + 4·se ("outside"), to 3 significant digits.

add("meta", metafor_version = as.character(packageVersion("metafor")))

one_sided <- function(fit, greater) {  # one-sided p-value of rma()'s test of θ = 0
  p <- fit$pval / 2
  if ((fit$zval > 0) == greater) p else 1 - p
}

equiv_data <- c(list(bcg_or = datasets$bcg_or), all_data)
for (d in names(equiv_data)) {
  dat <- equiv_data[[d]]
  ctl <- tight_for(dat)
  for (meth in c("FE", "DL", "REML")) {
    for (test in c("z", "knha")) {
      for (a in c(0.05, 0.025)) {
        fit <- suppressWarnings(rma(yi, vi, data = dat, method = meth, test = test,
                                    level = 100 * (1 - 2 * a), control = ctl))
        est <- c(fit$beta)
        df <- if (test == "knha") fit$ddf else Inf
        for (b in c("inside", "outside")) {
          mult <- if (b == "inside") c(2.5, 3) else c(1.2, 4)
          lower <- signif(est - mult[1] * fit$se, 3)
          upper <- signif(est + mult[2] * fit$se, 3)
          stat_lo <- (est - lower) / fit$se
          stat_hi <- (est - upper) / fit$se
          p_lo <- pt(stat_lo, df, lower.tail = FALSE)
          p_hi <- pt(stat_hi, df)
          f_lo <- suppressWarnings(rma(yi - lower, vi, data = dat, method = meth, test = test,
                                       control = ctl))
          f_hi <- suppressWarnings(rma(yi - upper, vi, data = dat, method = meth, test = test,
                                       control = ctl))
          stopifnot(isTRUE(all.equal(p_lo, one_sided(f_lo, TRUE), tolerance = 1e-6)),
                    isTRUE(all.equal(p_hi, one_sided(f_hi, FALSE), tolerance = 1e-6)))
          add(paste("equiv", d, meth, test, a, b, sep = "|"),
              lower = lower, upper = upper, est = est, se = fit$se, df = df,
              stat_lo = stat_lo, stat_hi = stat_hi, p_lo = p_lo, p_hi = p_hi,
              ci_lb = fit$ci.lb, ci_ub = fit$ci.ub,
              equivalent = as.integer(max(p_lo, p_hi) < a))
        }
      }
    }
  }
}
write_fixture("equiv")

# ── Profile-likelihood CI for μ ──────────────────────────────────────────────
#
# metafor has no profile-likelihood CI for μ (and rma() can't fit a model without an intercept),
# so this is an independent implementation of Hardy & Thompson (1996). At each fixed μ, the ML
# log-likelihood is maximized over τ² ∈ [0, max (yᵢ − μ)²] (a grid uniform in τ, then optimize()).
# The CI is where that profile drops by qchisq(level, 1) / 2 from its maximum, found by uniroot().
# The maximum is anchored at rma(method = "ML"): its estimate is the maximizer, and the profile
# there must equal its logLik(). FE cases are rma(method = "FE"), whose profile is the Wald CI.

add("meta", metafor_version = as.character(packageVersion("metafor")))

ml_ll <- function(tau2, yi, vi, mu) -0.5 * sum(log(2 * pi * (vi + tau2)) + (yi - mu)^2 / (vi + tau2))
prof_ll <- function(mu, yi, vi) {
  r2max <- max((yi - mu)^2)
  grid <- r2max * seq(0, 1, length.out = 101)^2
  vals <- vapply(grid, ml_ll, numeric(1), yi = yi, vi = vi, mu = mu)
  i <- which.max(vals)
  if (r2max == 0) return(vals[i])
  opt <- optimize(ml_ll, grid[c(max(1, i - 1), min(101, i + 1))], yi = yi, vi = vi, mu = mu,
                  maximum = TRUE, tol = 1e-14 * r2max)
  max(opt$objective, vals[i])
}
prof_root <- function(f, est, dir, step) {
  h <- step
  while (f(est + dir * h) >= 0) h <- 2 * h
  uniroot(f, sort(c(est, est + dir * h)), tol = 1e-13 * step, maxiter = 1000)$root
}

for (d in names(equiv_data)) {
  dat <- equiv_data[[d]]
  ctl <- tight_for(dat)
  fit <- suppressWarnings(rma(yi, vi, data = dat, method = "ML", control = ctl))
  est <- c(fit$beta)
  llmax <- prof_ll(est, dat$yi, dat$vi)
  stopifnot(isTRUE(all.equal(llmax, c(logLik(fit)), tolerance = 1e-10)))
  for (lev in c(0.95, 0.90)) {
    f <- function(mu) prof_ll(mu, dat$yi, dat$vi) - (llmax - qchisq(lev, 1) / 2)
    z <- qnorm(1 - (1 - lev) / 2)
    add(paste("profile", d, lev, sep = "|"),
        est = est, se = fit$se, tau2 = fit$tau2, ll = llmax,
        ci_lb = prof_root(f, est, -1, z * fit$se), ci_ub = prof_root(f, est, 1, z * fit$se),
        wald_lb = est - z * fit$se, wald_ub = est + z * fit$se)
    fe <- rma(yi, vi, data = dat, method = "FE", level = 100 * lev)
    add(paste("profile_fe", d, lev, sep = "|"), est = c(fe$beta), ci_lb = fe$ci.lb, ci_ub = fe$ci.ub)
  }
}
write_fixture("profile")

# ── LFK index: metasens::lfkindex() ──────────────────────────────────────────
#
# Closed form (Furuya-Kanamori, Barendregt & Doi, 2018). metasens needs `meta`; both install as
# CRAN binaries. Datasets: those of the TOST fixtures, `ties` (tied yi with different vi, which
# checks that the sort is stable) and `k2`. Per-study values are in sorted order, as `ord` (the
# 1-based original index), `z` (signed z-score) and `pct` (percentile).

suppressMessages(library(metasens))
add("meta", metasens_version = as.character(packageVersion("metasens")))

lfk_data <- c(equiv_data, list(
  ties = data.frame(yi = c(0.2, 0.2, 0.5, 0.1, 0.2, 0.35),
                    vi = c(0.04, 0.01, 0.02, 0.03, 0.05, 0.02)),
  k2   = data.frame(yi = c(-0.3, 0.4), vi = c(0.05, 0.02))
))
for (d in names(lfk_data)) {
  dat <- lfk_data[[d]]
  l <- lfkindex(dat$yi, sqrt(dat$vi))
  vals <- list(lfk = l$lfkindex, interp = l$interpretation)
  ord <- order(dat$yi)
  for (j in seq_along(ord)) {
    vals[[paste0("ord", j)]] <- ord[j]
    vals[[paste0("z", j)]] <- l$zscore[j]
    vals[[paste0("pct", j)]] <- l$percentile[j]
  }
  do.call(add, c(list(paste("lfk", d, sep = "|")), vals))
}
write_fixture("lfk")

# ── Pooled estimate: rma() and predict() ─────────────────────────────────────
#
# The CI, p-value, I², H² and Q of rma(), and the prediction interval of predict() for each
# `pi.type`. Includes test = "knha" for FE, where metafor scales the variance by Q / (k − 1).
# FE fits have no prediction interval in glassdelta, so none is stored for them.

add("meta", metafor_version = as.character(packageVersion("metafor")))

for (d in names(lfk_data)) {
  dat <- lfk_data[[d]]
  ctl <- tight_for(dat)
  for (meth in c("FE", "DL", "REML", "PM")) {
    for (test in c("z", "knha")) {
      for (level in c(95, 90)) {
        fit <- suppressWarnings(rma(yi, vi, data = dat, method = meth, test = test,
                                    level = level, control = ctl))
        vals <- list(est = c(fit$beta), se = fit$se, ci_lb = fit$ci.lb, ci_ub = fit$ci.ub,
                     pval = fit$pval, tau2 = fit$tau2, I2 = fit$I2, H2 = fit$H2, QE = fit$QE)
        if (meth != "FE") {
          for (pt in c("default", "simple", "riley", "t")) {
            pr <- predict(fit, pi.type = pt)
            vals[[paste0("pi_lb_", pt)]] <- pr$pi.lb
            vals[[paste0("pi_ub_", pt)]] <- pr$pi.ub
          }
        }
        do.call(add, c(list(paste("pool", d, meth, test, level, sep = "|")), vals))
      }
    }
  }
}
write_fixture("meta")

# ── Missing values: na.action = "na.omit" ────────────────────────────────────
#
# metafor drops the studies with a missing yi or vi (with a warning) before fitting. BCG log risk
# ratios with yi of study 3 and vi of study 7 set to NA, and BCG counts with a missing tpos in
# study 3 for rma.mh().

add("meta", metafor_version = as.character(packageVersion("metafor")))

bcg_na <- bcg_rr
bcg_na$yi[3] <- NA
bcg_na$vi[7] <- NA
for (meth in c("FE", "DL", "REML", "PM")) {
  for (test in c("z", "knha")) {
    fit <- suppressWarnings(rma(yi, vi, data = bcg_na, method = meth, test = test,
                                control = tight_for(bcg_rr)))
    add(paste("na_pool", meth, test, sep = "|"), k = fit$k, est = c(fit$beta), se = fit$se,
        ci_lb = fit$ci.lb, ci_ub = fit$ci.ub, pval = fit$pval, tau2 = fit$tau2, I2 = fit$I2,
        QE = fit$QE)
  }
}
fit <- suppressWarnings(rma(yi, vi, data = bcg_na, control = tight_for(bcg_rr)))
eg <- regtest(fit)
add("na_regtest", stat = eg$zval, pval = eg$pval)
rk <- suppressWarnings(ranktest(yi, vi, data = bcg_na))
add("na_ranktest", tau = c(rk$tau), pval = rk$pval)
fs <- suppressWarnings(fsn(yi, vi, data = bcg_na))
add("na_fsn", fsnum = fs$fsnum, pval = fs$pval)
tf <- trimfill(fit)
add("na_trimfill", k0 = tf$k0, est = c(tf$beta), tau2 = tf$tau2)

bcg_mh_na <- dat.bcg
bcg_mh_na$tpos[3] <- NA
for (meas in c("OR", "RR", "RD")) {
  mh <- suppressWarnings(rma.mh(ai = tpos, bi = tneg, ci = cpos, di = cneg, data = bcg_mh_na,
                                measure = meas))
  add(paste("na_mh", meas, sep = "|"), k = mh$k, est = c(mh$beta), se = mh$se, QE = mh$QE)
}
write_fixture("na")

# ── GOSH: gosh() ─────────────────────────────────────────────────────────────
#
# Every subset of a few small datasets. Subsets are keyed by their bitmask (study i ↦ bit i − 1),
# which is the order in which glassdelta enumerates them.

add("meta", metafor_version = as.character(packageVersion("metafor")))

gosh_data <- c(tau2_data[c("bimodal", "rawunit", "normand")], lfk_data["ties"])
for (d in names(gosh_data)) {
  dat <- gosh_data[[d]]
  ctl <- tight_for(dat)
  for (meth in c("FE", "DL", "REML")) {
    g <- suppressWarnings(gosh(rma(yi, vi, data = dat, method = meth, control = ctl),
                               progbar = FALSE))
    mask <- c(g$incl %*% 2^(seq_len(ncol(g$incl)) - 1))
    vals <- list()
    for (j in order(mask)) {
      vals[[paste0("est", mask[j])]] <- g$res$estimate[j]
      vals[[paste0("i2_", mask[j])]] <- g$res$I2[j]
    }
    do.call(add, c(list(paste("gosh", d, meth, sep = "|")), vals))
  }
}
write_fixture("gosh")

# ── Meta-regression: rma(mods = ) ────────────────────────────────────────────
#
# Moderators `x` (~ x) and `x2` (~ x + x²), and none (`1`, ~ 1, where QM tests the intercept and
# R² is NULL, written as NaN), for each τ² estimator, with test = "z" and "knha".
# Coefficient j (0 is the intercept) has keys b{j}, se{j}, stat{j}, pval{j}, ci_lb{j}, ci_ub{j}.
# Under knha, QM is the F statistic. R² is in percent. Study i (from 1) has the fitted value
# fitted{i}, the standardized residual rstd{i} (`rstandard()`, as `plot.rma.uni()` and
# `qqnorm.rma.uni()` plot it) and its normal quantile qq{i} (`qqnorm()`'s x).

add("meta", metafor_version = as.character(packageVersion("metafor")))

for (d in setdiff(names(tau2_data), "bimodal")) {  # see the tau2_mods cases
  dat <- tau2_data[[d]]
  ctl <- tight_for(dat)
  for (meth in c("FE", "DL", "REML", "ML", "PM", "SJ")) {
    for (test in c("z", "knha")) {
      for (mods in c("1", "x", "x2")) {
        f <- switch(mods, "1" = ~ 1, x = ~ x, x2 = ~ x + I(x^2))
        fit <- suppressWarnings(rma(yi, vi, mods = f, data = dat, method = meth, test = test,
                                    control = ctl))
        vals <- list(tau2 = fit$tau2, QM = fit$QM, QMp = fit$QMp, QE = fit$QE, QEp = fit$QEp,
                     I2 = fit$I2, H2 = fit$H2, R2 = if (is.null(fit$R2)) NaN else fit$R2)
        for (j in seq_along(fit$beta)) {
          vals[[paste0("b", j - 1)]] <- fit$beta[j]
          vals[[paste0("se", j - 1)]] <- fit$se[j]
          vals[[paste0("stat", j - 1)]] <- fit$zval[j]
          vals[[paste0("pval", j - 1)]] <- fit$pval[j]
          vals[[paste0("ci_lb", j - 1)]] <- fit$ci.lb[j]
          vals[[paste0("ci_ub", j - 1)]] <- fit$ci.ub[j]
        }
        z <- rstandard(fit)$z
        qq <- qqnorm(z, plot.it = FALSE)$x
        for (i in seq_along(z)) {
          vals[[paste0("fitted", i)]] <- fitted(fit)[i]
          vals[[paste0("rstd", i)]] <- z[i]
          vals[[paste0("qq", i)]] <- qq[i]
        }
        do.call(add, c(list(paste("metareg", d, meth, test, mods, sep = "|")), vals))
      }
    }
  }
}

# Case metareg_factor|levels|method: BCG log odds ratios on ~ ablat + alloc, with `alloc` a
# character vector ("sorted": factor() sorts the levels, so "alternate" is the reference) or a
# factor with the levels c("systematic", "random", "alternate") ("declared"). name{j} is the
# coefficient name.
bcg_alloc <- escalc("OR", ai = tpos, bi = tneg, ci = cpos, di = cneg, data = dat.bcg)
alloc_data <- list(
  sorted = bcg_alloc,
  declared = transform(bcg_alloc, alloc = factor(alloc, levels = c("systematic", "random",
                                                                   "alternate")))
)
for (lev in names(alloc_data)) {
  for (meth in c("FE", "REML")) {
    fit <- rma(yi, vi, mods = ~ ablat + alloc, data = alloc_data[[lev]], method = meth,
               control = TIGHT)
    vals <- list(tau2 = fit$tau2, QM = fit$QM, QE = fit$QE)
    for (j in seq_along(fit$beta)) {
      vals[[paste0("name", j - 1)]] <- rownames(fit$beta)[j]
      vals[[paste0("b", j - 1)]] <- fit$beta[j]
      vals[[paste0("se", j - 1)]] <- fit$se[j]
    }
    do.call(add, c(list(paste("metareg_factor", lev, meth, sep = "|")), vals))
  }
}
write_fixture("metareg")

# ── Subgroups: test of subgroup differences ──────────────────────────────────
#
# metafor has no subgroup function. With a separate τ² in each subgroup, its recommended test of
# subgroup differences is the Wald-type QM of a fixed-effects meta-regression of the subgroup
# estimates (with their standard errors, Hartung-Knapp adjusted under knha) on the subgroup. This
# is also the default of meta's subgroup analysis (tau.common = FALSE), and each RE case is checked
# against it. `halves` splits at the median of x, and `thirds` by the rank of x (ties in order).

suppressMessages(library(meta))
add("meta", metafor_version = as.character(packageVersion("metafor")),
    meta_version = as.character(packageVersion("meta")))

for (d in names(tau2_data)) {
  dat <- tau2_data[[d]]
  # A subgroup's τ² can exceed metafor's default upper bound for PM (100) on raw-unit data.
  ctl <- modifyList(tight_for(dat), list(tau2.max = max(100, 100 * var(dat$yi))))
  k <- nrow(dat)
  splits <- list(halves = ifelse(dat$x > median(dat$x), "hi", "lo"))
  if (k >= 6) splits$thirds <- paste0("t", ceiling(3 * rank(dat$x, ties.method = "first") / k))
  for (s in names(splits)) {
    g <- splits[[s]]
    for (meth in c("FE", "DL", "REML", "PM")) {
      for (test in c("z", "knha")) {
        fits <- lapply(split(seq_len(k), g), function(i) {
          suppressWarnings(rma(yi, vi, data = dat[i, ], method = meth, test = test,
                               control = ctl))
        })
        est <- sapply(fits, function(f) c(f$beta))
        se <- sapply(fits, function(f) f$se)
        qb <- rma(est, sei = se, mods = ~ factor(names(est)), method = "FE")
        if (meth != "FE") {
          mg <- suppressWarnings(metagen(dat$yi, sqrt(dat$vi), method.tau = meth, common = FALSE,
                                         method.random.ci = if (test == "knha") "HK" else "classic",
                                         subgroup = g, control = ctl))
          stopifnot(isTRUE(all.equal(qb$QM, mg$Q.b.random, tolerance = 1e-4)))
        }
        add(paste("subgroup", d, s, meth, test, sep = "|"), QM = qb$QM, QMp = qb$QMp)
      }
    }
  }
}
write_fixture("subgroup")

# ── Influence diagnostics: influence() and baujat() ──────────────────────────
#
# Study i (from 1) has keys rstudent{i}, dffits{i}, cook{i}, covr{i}, tau2del{i}, QEdel{i},
# hat{i}, weight{i}, dfbs{i} and inf{i} (1 if metafor marks the study as influential) from
# influence(), and baujat_x{i} and baujat_y{i} from baujat(). The leave-one-out refits inherit
# the model's control settings.

add("meta", metafor_version = as.character(packageVersion("metafor")))

pdf(NULL)  # baujat() always draws
for (d in names(tau2_data)) {
  dat <- tau2_data[[d]]
  ctl <- modifyList(tight_for(dat), list(tau2.max = max(100, 100 * var(dat$yi))))
  for (meth in c("FE", "DL", "REML", "ML", "PM", "SJ")) {
    for (test in c("z", "knha")) {
      fit <- suppressWarnings(rma(yi, vi, data = dat, method = meth, test = test,
                                  control = ctl))
      inf <- influence(fit)
      b <- baujat(fit)
      vals <- list()
      for (i in seq_len(fit$k)) {
        vals[[paste0("rstudent", i)]] <- inf$inf$rstudent[i]
        vals[[paste0("dffits", i)]] <- inf$inf$dffits[i]
        vals[[paste0("cook", i)]] <- inf$inf$cook.d[i]
        vals[[paste0("covr", i)]] <- inf$inf$cov.r[i]
        vals[[paste0("tau2del", i)]] <- inf$inf$tau2.del[i]
        vals[[paste0("QEdel", i)]] <- inf$inf$QE.del[i]
        vals[[paste0("hat", i)]] <- inf$inf$hat[i]
        vals[[paste0("weight", i)]] <- inf$inf$weight[i]
        vals[[paste0("dfbs", i)]] <- inf$dfbs$intrcpt[i]
        vals[[paste0("inf", i)]] <- as.numeric(inf$is.infl[i])
        vals[[paste0("baujat_x", i)]] <- b$x[i]
        vals[[paste0("baujat_y", i)]] <- b$y[i]
      }
      do.call(add, c(list(paste("influence", d, meth, test, sep = "|")), vals))
    }
  }
}
invisible(dev.off())
write_fixture("influence")

# ── Rank correlation test: ranktest() ────────────────────────────────────────
#
# Kendall's τ between the standardized deviations from the FE estimate and the sampling
# variances. metafor asks cor.test() for the exact p-value, which R gives only without ties; `ties`
# and `vties` (four distinct variances among ten studies) get the normal approximation.

add("meta", metafor_version = as.character(packageVersion("metafor")))

rank_data <- c(lfk_data, list(
  vties = data.frame(yi = c(0.12, -0.05, 0.31, 0.44, 0.08, 0.27, 0.6, -0.1, 0.35, 0.19),
                     vi = c(0.02, 0.04, 0.02, 0.06, 0.04, 0.02, 0.08, 0.06, 0.04, 0.02))
))
for (d in names(rank_data)) {
  dat <- rank_data[[d]]
  r <- ranktest(dat$yi, dat$vi)
  add(paste("ranktest", d, sep = "|"), tau = r$tau, pval = r$pval)
}
write_fixture("ranktest")

# ── Leave-one-out and cumulative: leave1out() and cumul() ────────────────────
#
# Row i (from 1) has keys est{i}, se{i}, pval{i}, ci_lb{i}, ci_ub{i}, Q{i}, Qp{i}, I2{i}, H2{i}
# and, for RE, tau2{i}. A fit to one study has τ² = 0 and uses the z test even under knha, as
# rma() does when k = 1. cumul() orders by `order` (a sort key): `data` keeps the data order and
# `rev` reverses it; ord{i} is the 1-based study added at step i.

add("meta", metafor_version = as.character(packageVersion("metafor")))

sens_rows <- function(r, re) {
  vals <- list()
  stat <- if (is.null(r$zval)) r$tval else r$zval
  stopifnot(!is.null(stat))
  for (i in seq_along(r$estimate)) {
    vals[[paste0("est", i)]] <- r$estimate[i]
    vals[[paste0("se", i)]] <- r$se[i]
    vals[[paste0("pval", i)]] <- r$pval[i]
    vals[[paste0("ci_lb", i)]] <- r$ci.lb[i]
    vals[[paste0("ci_ub", i)]] <- r$ci.ub[i]
    vals[[paste0("Q", i)]] <- r$Q[i]
    vals[[paste0("Qp", i)]] <- r$Qp[i]
    vals[[paste0("I2", i)]] <- r$I2[i]
    vals[[paste0("H2", i)]] <- r$H2[i]
    if (re) vals[[paste0("tau2", i)]] <- r$tau2[i]
  }
  vals
}

for (d in names(lfk_data)) {
  dat <- lfk_data[[d]]
  k <- nrow(dat)
  ctl <- modifyList(tight_for(dat), list(tau2.max = max(100, 100 * var(dat$yi))))
  for (meth in c("FE", "DL", "REML", "PM")) {
    for (test in c("z", "knha")) {
      fit <- suppressWarnings(rma(yi, vi, data = dat, method = meth, test = test,
                                  control = ctl))
      l <- suppressWarnings(leave1out(fit))
      do.call(add, c(list(paste("leave1out", d, meth, test, sep = "|")),
                     sens_rows(l, meth != "FE")))
      for (o in c("data", "rev")) {
        key <- if (o == "data") seq_len(k) else rev(seq_len(k))
        cu <- suppressWarnings(cumul(fit, order = key))
        vals <- sens_rows(cu, meth != "FE")
        for (i in seq_len(k)) vals[[paste0("ord", i)]] <- order(key)[i]
        do.call(add, c(list(paste("cumul", d, meth, test, o, sep = "|")), vals))
      }
    }
  }
}
write_fixture("sens")

# ── Mantel-Haenszel: rma.mh() ────────────────────────────────────────────────
#
# Case mh|dataset|measure|variant, where the variant changes one argument from rma.mh()'s
# defaults: add0 (add = 0), keep00 (drop00 = FALSE), nocorrect (correct = FALSE) or level90.
# Keys est/se/ci_lb/ci_ub are on the log scale for OR and RR; NA is written as NaN. The tables
# go to tests/fixtures/metafor_mh_data.csv (`dataset`, `ai`, `bi`, `ci`, `di`).

add("meta", metafor_version = as.character(packageVersion("metafor")))

nissen_table <- function(event) with(dat.nissen2007, data.frame(
  ai = get(paste0("treat.", event)), bi = treat.total - get(paste0("treat.", event)),
  ci = get(paste0("cont.", event)), di = cont.total - get(paste0("cont.", event))
))
mh_data <- list(
  bcg = with(dat.bcg, data.frame(ai = tpos, bi = tneg, ci = cpos, di = cneg)),
  nissen_mi = nissen_table("infarction"),     # sparse, with double-zero studies
  nissen_death = nissen_table("death"),
  zero_ctrl = data.frame(ai = c(3, 1, 0, 4), bi = c(47, 49, 50, 46), ci = c(0, 0, 0, 0),
                         di = c(50, 50, 50, 50))  # no control events: OR and RR are NA
)
nan_na <- function(x) if (is.null(x) || is.na(x)) NaN else x
mh_variants <- list(
  default = list(), add0 = list(add = 0), keep00 = list(drop00 = FALSE),
  nocorrect = list(correct = FALSE), level90 = list(level = 90)
)
for (d in names(mh_data)) {
  tab <- mh_data[[d]]
  for (meas in c("OR", "RR", "RD")) {
    for (v in names(mh_variants)) {
      args <- c(list(ai = tab$ai, bi = tab$bi, ci = tab$ci, di = tab$di, measure = meas),
                mh_variants[[v]])
      fit <- suppressWarnings(do.call(rma.mh, args))
      add(paste("mh", d, meas, v, sep = "|"),
          est = nan_na(fit$beta[1]), se = nan_na(fit$se), zval = nan_na(fit$zval),
          pval = nan_na(fit$pval), ci_lb = nan_na(fit$ci.lb), ci_ub = nan_na(fit$ci.ub),
          QE = nan_na(fit$QE), QEp = nan_na(fit$QEp), I2 = nan_na(fit$I2), H2 = nan_na(fit$H2),
          k = fit$k, k_yi = fit$k.yi, MH = nan_na(fit$MH), MHp = nan_na(fit$MHp),
          TA = nan_na(fit$TA), TAp = nan_na(fit$TAp), k_pos = nan_na(fit$k.pos))
    }
  }
}
write_fixture("mh")
mh_rows <- do.call(rbind, lapply(names(mh_data), function(d) cbind(dataset = d, mh_data[[d]])))
write.csv(mh_rows, "tests/fixtures/metafor_mh_data.csv", row.names = FALSE)
cat("Wrote", nrow(mh_rows), "rows to tests/fixtures/metafor_mh_data.csv\n")

# ── L'Abbé plot: labbe() ─────────────────────────────────────────────────────
#
# Case labbe|dataset|measure|model, for rma() (REML or EE, from the counts), rma.mh() or
# rma.mh(add = 0) (MH0; 2×2 tables only). Keys x_i, y_i, cex_i and id_i (1-based) are
# labbe()'s return for the i-th study plotted, n the number plotted, est the pooled estimate,
# and xlo/xhi the ends of the effect line (labbe()'s x.vals, which it does not return). The
# 2×2 tables are those of metafor_mh_data.csv; the IRR data are the IRR|hart and IRR|zeros
# cases of metafor_es.csv. A model whose estimate is NA has key `error`.

add("meta", metafor_version = as.character(packageVersion("metafor")))

labbe_sets <- c(
  lapply(mh_data, function(tab) list(data = tab, measures = c("OR", "RR", "RD"))),
  list(
    hart = list(data = with(dat.hart1999, data.frame(x1i, t1i, x2i, t2i)), measures = "IRR"),
    rate_zeros = list(data = data.frame(x1i = c(0, 4, 9), t1i = c(100, 120, 90),
                                        x2i = c(3, 0, 6), t2i = c(110, 100, 95)),
                      measures = "IRR")
  )
)
labbe_fit <- function(tab, meas, model) {
  counts <- if (meas == "IRR") tab[c("x1i", "t1i", "x2i", "t2i")] else tab[c("ai", "bi", "ci", "di")]
  args <- c(as.list(counts), list(measure = meas))
  if (model %in% c("REML", "EE")) {
    do.call(rma, c(args, list(method = model, control = TIGHT)))
  } else {
    do.call(rma.mh, c(args, if (model == "MH0") list(add = 0)))
  }
}
for (d in names(labbe_sets)) {
  tab <- labbe_sets[[d]]$data
  for (meas in labbe_sets[[d]]$measures) {
    # glassdelta's meta_mh() takes 2×2 tables only, so the IRR data have no MH cases.
    models <- if (meas == "IRR") c("REML", "EE") else c("REML", "EE", "MH", "MH0")
    for (model in models) {
      case <- paste("labbe", d, meas, model, sep = "|")
      fit <- suppressWarnings(labbe_fit(tab, meas, model))
      b <- fit$beta[1]
      if (is.na(b)) {
        add(case, error = "NA estimate")
        next
      }
      pdf(NULL)
      sav <- suppressWarnings(labbe(fit))
      dev.off()
      lo <- min(c(sav$x, sav$y))
      hi <- max(c(sav$x, sav$y))
      xv <- switch(meas,
        RD = c(ifelse(b > 0, 0, -b), ifelse(b > 0, 1 - b, 1)),
        OR = c(lo - (hi - lo), hi + (hi - lo)),
        c(lo - (hi - lo), ifelse(b > 0, -b, 0))
      )
      vals <- list(est = b, n = nrow(sav), xlo = xv[1], xhi = xv[2])
      for (i in seq_len(nrow(sav))) {
        vals[[paste0("x_", i)]] <- sav$x[i]
        vals[[paste0("y_", i)]] <- sav$y[i]
        vals[[paste0("cex_", i)]] <- sav$cex[i]
        vals[[paste0("id_", i)]] <- sav$ids[i]
      }
      do.call(add, c(list(case), vals))
    }
  }
}
write_fixture("labbe")

# ── Three-level model: rma.mv(random = ~ 1 | cluster/obs) ────────────────────
#
# Case meta3|dataset|method|test, with test z or knha. nlminb optimizes the variance components
# on the log scale, so both datasets have interior solutions (metafor cannot reach τ² = 0). It
# stops short of the exact optimum (its optimizers disagree in σ² at ~1e-7), so `ll` records the
# log-likelihood that the tests compare against. rel.tol = 1e-12 fails for assink2016 REML, which
# falls back to 1e-10. I2_* are Viechtbauer's multilevel I², from the P matrix of the
# fixed-effects weights. The data go to tests/fixtures/metafor_meta3_data.csv (`dataset`,
# `cluster`, `yi`, `vi`).

add("meta", metafor_version = as.character(packageVersion("metafor")))

meta3_data <- list(
  konstantopoulos2011 = with(dat.konstantopoulos2011,
                             data.frame(cluster = district, yi = yi, vi = vi)),
  assink2016 = with(dat.assink2016, data.frame(cluster = study, yi = yi, vi = vi))
)
for (d in names(meta3_data)) {
  dat <- meta3_data[[d]]
  dat$obs <- seq_len(nrow(dat))
  W <- diag(1 / dat$vi)
  X <- matrix(1, nrow(dat))
  P <- W - W %*% X %*% solve(t(X) %*% W %*% X) %*% t(X) %*% W
  for (meth in c("REML", "ML")) {
    for (test in c("z", "knha")) {
      fit_mv <- function(rel_tol) suppressWarnings(rma.mv(
        yi, vi, random = ~ 1 | cluster/obs, data = dat, method = meth, test = test,
        control = list(rel.tol = rel_tol, iter.max = 10000, eval.max = 10000)
      ))
      fit <- tryCatch(fit_mv(1e-12), error = function(e) fit_mv(1e-10))
      i2 <- 100 * fit$sigma2 / (sum(fit$sigma2) + (fit$k - fit$p) / sum(diag(P)))
      add(paste("meta3", d, meth, test, sep = "|"),
          est = fit$beta[1], se = fit$se, zval = fit$zval, pval = fit$pval, ci_lb = fit$ci.lb,
          ci_ub = fit$ci.ub, sigma2_between = fit$sigma2[1], sigma2_within = fit$sigma2[2],
          I2_between = i2[1], I2_within = i2[2], QE = fit$QE, QEp = fit$QEp,
          ll = as.numeric(logLik(fit)), k = fit$k, n_clusters = fit$s.nlevels[1])
    }
  }
}
write_fixture("meta3")
meta3_rows <- do.call(rbind, lapply(names(meta3_data),
                                    function(d) cbind(dataset = d, meta3_data[[d]])))
write.csv(meta3_rows, "tests/fixtures/metafor_meta3_data.csv", row.names = FALSE)
cat("Wrote", nrow(meta3_rows), "rows to tests/fixtures/metafor_meta3_data.csv\n")

# ── Multivariate model: rma.mv(struct = "UN") ────────────────────────────────
#
# Case mvmeta|dataset|method: rma.mv(yi, V, mods = ~ outcome - 1, random = ~ outcome | study,
# struct = "UN"), with V block-diagonal from each study's covariance matrix. T_a_b is the
# between-study covariance matrix (fit$G). As for meta3, nlminb stops short of the exact
# optimum, and rel.tol = 1e-12 fails for some fits, which fall back to 1e-10 (`rel_tol`
# records which), so `ll` is recorded for the tests to compare against. berkey1998 is
# dat.berkey1998 (k = 5, p = 2, full covariances); guide_diag and guide_rho are the user guide's
# example (k = 8, p = 2) with diagonal covariances and a within-study correlation of 0.5 (T has
# ρ = 1 and T = 0, both boundaries); sim3 is simulated (k = 15, p = 3, seed 23). The data go to
# tests/fixtures/metafor_mvmeta_data.csv (`dataset`, `study`, `outcome`, `yi`, and the study's
# covariance-matrix row `v1`–`v3`).

mv_long <- function(Y, S) {
  do.call(rbind, lapply(seq_len(nrow(Y)), function(i) {
    d <- data.frame(study = i, outcome = seq_len(ncol(Y)), yi = Y[i, ])
    for (j in 1:3) d[[paste0("v", j)]] <- if (j <= ncol(Y)) S[[i]][, j] else NA
    d
  }))
}
mv_cov2 <- function(v, r) {
  c12 <- r * sqrt(v[1] * v[2])
  matrix(c(v[1], c12, c12, v[2]), 2)
}
guide_y <- matrix(c(0.10, 0.25, -0.15, 0.05, 0.30, 0.45, 0.00, 0.20,
                    0.25, 0.35, -0.05, 0.10, 0.40, 0.55, 0.15, 0.30), ncol = 2, byrow = TRUE)
guide_v <- matrix(c(0.02, 0.03, 0.04, 0.05, 0.03, 0.04, 0.05, 0.06,
                    0.02, 0.03, 0.04, 0.05, 0.03, 0.04, 0.02, 0.03), ncol = 2, byrow = TRUE)
berkey_y <- matrix(dat.berkey1998$yi, ncol = 2, byrow = TRUE)
berkey_s <- lapply(1:5, function(i) {
  as.matrix(dat.berkey1998[dat.berkey1998$trial == i, c("v1i", "v2i")])
})
set.seed(23)
sim_t <- matrix(c(0.04, 0.02, 0.01, 0.02, 0.05, 0.015, 0.01, 0.015, 0.03), 3)
sim_s <- lapply(1:15, function(i) {
  s <- sqrt(runif(3, 0.01, 0.06))
  R <- matrix(0.4, 3, 3)
  diag(R) <- 1
  outer(s, s) * R
})
sim_y <- t(sapply(1:15, function(i) c(0.2, 0.4, -0.1) + MASS::mvrnorm(1, rep(0, 3), sim_t + sim_s[[i]])))
mv_data <- list(
  berkey1998 = mv_long(berkey_y, berkey_s),
  guide_diag = mv_long(guide_y, lapply(1:8, function(i) diag(guide_v[i, ]))),
  guide_rho = mv_long(guide_y, lapply(1:8, function(i) mv_cov2(guide_v[i, ], 0.5))),
  sim3 = mv_long(sim_y, sim_s)
)
for (d in names(mv_data)) {
  dat <- mv_data[[d]]
  p <- max(dat$outcome)
  V <- bldiag(lapply(split(dat, dat$study), function(s) as.matrix(s[, paste0("v", 1:p)])))
  for (meth in c("REML", "ML")) {
    fit <- NULL
    for (rel_tol in c(1e-12, 1e-10)) {
      fit <- tryCatch(rma.mv(
        yi, V, mods = ~ factor(outcome) - 1, random = ~ factor(outcome) | study, struct = "UN",
        data = dat, method = meth,
        control = list(rel.tol = rel_tol, iter.max = 10000, eval.max = 10000)
      ), error = function(e) NULL)
      if (!is.null(fit)) break
    }
    vals <- list(QE = fit$QE, QEp = fit$QEp, QM = fit$QM, QMp = fit$QMp,
                 ll = as.numeric(logLik(fit)), k = nrow(dat) / p, p = p, rel_tol = rel_tol)
    for (j in 1:p) {
      vals[[paste0("est", j)]] <- fit$beta[j]
      vals[[paste0("se", j)]] <- fit$se[j]
      vals[[paste0("zval", j)]] <- fit$zval[j]
      vals[[paste0("pval", j)]] <- fit$pval[j]
      vals[[paste0("ci_lb", j)]] <- fit$ci.lb[j]
      vals[[paste0("ci_ub", j)]] <- fit$ci.ub[j]
      for (l in 1:p) vals[[paste("T", j, l, sep = "_")]] <- fit$G[j, l]
    }
    do.call(add, c(list(paste("mvmeta", d, meth, sep = "|")), vals))
  }
}
write_fixture("mvmeta")
mv_rows <- do.call(rbind, lapply(names(mv_data), function(d) cbind(dataset = d, mv_data[[d]])))
write.csv(mv_rows, "tests/fixtures/metafor_mvmeta_data.csv", row.names = FALSE)
cat("Wrote", nrow(mv_rows), "rows to tests/fixtures/metafor_mvmeta_data.csv\n")

# ── Power: metapower::mpower() ───────────────────────────────────────────────
#
# Case power|scenario|alpha|tails|test. The z power is Hedges & Pigott's normal power, checked
# against metapower's fixed-effects power with the per-study variance avg_vi + τ² (mpower()
# itself takes a d and n, not a variance, so call its compute_power(); its random-effects
# integral fails at k = 1, so the k search below uses the formula). The knha power is the
# noncentral t on k − 1 df, from R's pt(). Case power_k|scenario|target|test records the
# minimum k (from 1 for z, 2 for knha). Needs metapower >= 0.2.2 (the CRAN binary is fine).

add("meta", metapower_version = as.character(packageVersion("metapower")))

power_scenarios <- list(
  a = c(k = 20, avg_vi = 0.05, mu = 0.5, tau2 = 0.02),
  b = c(k = 5, avg_vi = 0.05, mu = 0.3, tau2 = 0.02),
  c = c(k = 3, avg_vi = 0.1, mu = 0.4, tau2 = 0),
  d = c(k = 10, avg_vi = 0.04, mu = -0.25, tau2 = 0.05),
  e = c(k = 2, avg_vi = 0.02, mu = 0.3, tau2 = 0)  # knha on 1 df
)
power_of <- function(k, avg_vi, mu, tau2, alpha, two, test) {
  ncp <- mu / sqrt((avg_vi + tau2) / k)
  if (test == "z") {
    crit <- qnorm(1 - if (two) alpha / 2 else alpha)
    upper <- pnorm(crit - ncp, lower.tail = FALSE)
    return(if (two) upper + pnorm(-crit - ncp) else upper)
  }
  crit <- qt(1 - if (two) alpha / 2 else alpha, k - 1)
  upper <- pt(crit, k - 1, ncp, lower.tail = FALSE)
  if (two) upper + pt(-crit, k - 1, ncp) else upper
}
for (sc in names(power_scenarios)) {
  p <- as.list(power_scenarios[[sc]])
  for (alpha in c(0.05, 0.10)) {
    for (tails in c("two", "one")) {
      for (test in c("z", "knha")) {
        pw <- power_of(p$k, p$avg_vi, p$mu, p$tau2, alpha, tails == "two", test)
        if (test == "z") {
          mp <- metapower:::compute_power(
            p$k, p$mu, p$avg_vi + p$tau2, i2 = 0.5, c_alpha = qnorm(1 - if (tails == "two")
              alpha / 2 else alpha), test_type = if (tails == "two") "two-tailed" else "one-tailed"
          )
          stopifnot(abs(pw - mp$fixed_power) < 1e-12)  # it uses 1 - pnorm()
        }
        add(paste("power", sc, alpha, tails, test, sep = "|"), power = pw,
            ncp = p$mu / sqrt((p$avg_vi + p$tau2) / p$k), k = p$k, avg_vi = p$avg_vi,
            mu = p$mu, tau2 = p$tau2)
      }
    }
  }
}
for (sc in c("a", "b", "d")) {
  p <- as.list(power_scenarios[[sc]])
  for (target in c(0.8, 0.9)) {
    for (test in c("z", "knha")) {
      k <- if (test == "z") 1 else 2
      while ((pw <- power_of(k, p$avg_vi, p$mu, p$tau2, 0.05, TRUE, test)) < target) k <- k + 1
      add(paste("power_k", sc, target, test, sep = "|"), k = k, power = pw)
    }
  }
}
write_fixture("power")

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
  # escalc() gives NA where the effect or variance is undefined; write it as NaN.
  out$yi <- sprintf("%.17g", ifelse(is.na(es$yi), NaN, c(es$yi)))
  out$vi <- sprintf("%.17g", ifelse(is.na(es$vi), NaN, c(es$vi)))
  # The sample sizes escalc() attaches as attr(yi, "ni"), which regtest() uses for its
  # sample-size predictors.
  out$ni_attr <- sprintf("%.17g", attr(es$yi, "ni"))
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
# A single mean.
mn <- with(dat.normand1999, data.frame(mi = m1i, sdi = sd1i, ni = n1i))
add_es("MN", "normand", mn)

cors <- list(
  molloy = with(dat.molloy2014, data.frame(ri, ni)),
  # ni <= 3, where metafor sets vi to NA, and r = 1, where ZCOR is infinite (recoded to NA).
  small  = data.frame(ri = c(0.3, 0.5, 1, 0.2, 0.4), ni = c(20, 3, 30, 2, 15))
)
for (d in names(cors)) {
  for (meas in c("COR", "ZCOR")) add_es(meas, d, cors[[d]])
}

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

input_cols <- unique(unlist(lapply(es_rows, function(r) setdiff(names(r), c("case", "study", "yi", "vi", "ni_attr")))))
es_out <- do.call(rbind, lapply(es_rows, function(r) {
  for (col in setdiff(input_cols, names(r))) r[[col]] <- ""
  r[c("case", "study", input_cols, "yi", "vi", "ni_attr")]
}))
write.csv(es_out, "tests/fixtures/metafor_es.csv", row.names = FALSE)
cat("Wrote", nrow(es_out), "rows to tests/fixtures/metafor_es.csv\n")


# ── Bundled datasets: glassdelta's dat_*() ───────────────────────────────────
# The datasets that glassdelta ships, as metafor (metadat) has them, column for column.

write.csv(dat.bcg, "tests/fixtures/metafor_dat_bcg.csv", row.names = FALSE)
cat("Wrote", nrow(dat.bcg), "rows to tests/fixtures/metafor_dat_bcg.csv\n")
