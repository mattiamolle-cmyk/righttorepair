#!/usr/bin/env Rscript
# ==============================================================================
# Replication Script (R)
# ==============================================================================
# Paper: "The Economics of Repairability: Aftermarket Monopoly, Credence
#         Attributes, and Consumer Willingness to Pay in Electronics Markets"
#
# Reproduces all empirical tables (Tables 1, 3–6, and Appendix Tables B1–B15)
# on the adult analytic sample (N = 206, excluding 7 respondents aged under 18)
# plus the full-sample boundary check (N = 213) reported in Section 4.4.1.
#
# Required packages:
#   MASS, survival, pROC, nnet, survey, sandwich, lmtest
#
# Usage (from repository root):
#   Rscript scripts/r/01_replicate_all.R
# ==============================================================================

suppressPackageStartupMessages({
  library(MASS)
  library(survival)
  library(pROC)
  library(nnet)
  library(survey)
  library(sandwich)
  library(lmtest)
})

set.seed(42)

data_path <- file.path("data", "raw", "survey_responses_anonymized.csv")
out_dir   <- file.path("output", "tables_r")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

X1_COLS <- c("price_sens", "rep_imp", "dur_imp", "obs_belief",
             "eco_belief", "tech_skill", "score_imp", "age_class", "female")
X2_COLS <- c("tech_skill", "it_sector", "age_class", "obs_belief",
             "rep_underst", "score_imp", "price_sens", "female")
LIKERT_M1_COLS <- c("price_sens", "rep_imp", "dur_imp", "obs_belief", "eco_belief", "score_imp")

LABELS <- c(
  `(Intercept)` = "(Intercept)",
  const         = "(Intercept)",
  price_sens    = "Price sensitivity",
  rep_imp       = "Repairability importance",
  dur_imp       = "Durability importance",
  obs_belief    = "Obsolescence belief",
  eco_belief    = "Ecological belief",
  tech_skill    = "Technical skill",
  score_imp     = "Repair-score importance",
  age_class     = "Age class",
  female        = "Female (vs. male/other)",
  it_sector     = "IT sector",
  rep_underst   = "Repairability understanding"
)

pstars <- function(p) ifelse(p < 0.01, "***", ifelse(p < 0.05, "**", ifelse(p < 0.10, "*", "")))

# ------------------------------------------------------------------------------
# 1. Load and Recode Data
# ------------------------------------------------------------------------------
load_and_recode <- function(path, adult_only = TRUE) {
  raw <- read.csv(path, stringsAsFactors = FALSE, fileEncoding = "UTF-8")
  if (adult_only) {
    raw <- raw[raw$age_group != "Meno di 18 anni", ]
    age_levels <- c(
      "18 - 24 anni", "25 - 34 anni", "35 - 44 anni",
      "45 - 54 anni", "55 - 64 anni", "65 anni o più"
    )
  } else {
    age_levels <- c(
      "Meno di 18 anni", "18 - 24 anni", "25 - 34 anni", "35 - 44 anni",
      "45 - 54 anni", "55 - 64 anni", "65 anni o più"
    )
  }

  imp_levels <- c(
    "Per nulla importante", "Poco importante", "Abbastanza importante",
    "Molto importante", "Essenziale"
  )
  agr_levels <- c(
    "Totalmente in disaccordo", "In disaccordo", "Neutrale",
    "D'accordo", "Totalmente d'accordo"
  )
  prem_levels <- c(
    "Nulla, il prezzo di acquisto è la cosa più importante.",
    "Fino a 25 euro in più (5%)",
    "Fino a 50 euro in più (10%)",
    "Fino a 75 euro in più (15%)",
    "fino a 100 euro o più (più del 25%)"
  )
  rep_wtp_levels <- c(
    "Non riparerei, lo sostituirei.",
    "Fino a €50 (10% del costo iniziale)",
    "Fino a €100 (20% del costo iniziale)",
    "Fino a €150 (30% del costo iniziale)",
    "Fino a €200 o più (40%+ del costo iniziale)"
  )
  rep_wtp_map <- c(
    "Non riparerei, lo sostituirei." = 0,
    "Fino a €50 (10% del costo iniziale)" = 50,
    "Fino a €100 (20% del costo iniziale)" = 100,
    "Fino a €150 (30% del costo iniziale)" = 150,
    "Fino a €200 o più (40%+ del costo iniziale)" = 200
  )

  d <- data.frame(
    age_raw          = raw$age_group,
    age_class        = as.numeric(factor(raw$age_group, levels = age_levels)),
    gender           = raw$gender,
    female           = as.integer(raw$gender == "Donna"),
    binary_gender    = raw$gender %in% c("Donna", "Uomo"),
    premium_raw      = raw$premium_wtp_raw,
    repair_wtp_raw   = raw$repair_wtp_raw,
    occ              = raw$occupation,
    it_sector        = as.integer(raw$it_sector_raw == "Sì"),
    first_react      = raw$first_reaction,
    dur_imp          = as.numeric(factor(raw$durability_imp_raw, levels = imp_levels)),
    rep_imp          = as.numeric(factor(raw$repairability_imp_raw, levels = imp_levels)),
    price_sens       = as.numeric(factor(raw$price_sens_raw, levels = imp_levels)),
    diy              = as.integer(startsWith(raw$diy_attempt_raw, "Sì")),
    diy_succ         = as.integer(raw$diy_attempt_raw == "Sì, con successo."),
    tech_skill       = as.numeric(raw$tech_skill),
    repair_wtp       = unname(rep_wtp_map[raw$repair_wtp_raw]),
    repair_wtp_class = as.integer(factor(raw$repair_wtp_raw, levels = rep_wtp_levels)) - 1L,
    wtp_num          = as.integer(factor(raw$premium_wtp_raw, levels = prem_levels)) - 1L,
    lifespan_4plus   = as.integer(raw$expected_lifespan_raw %in% c("4 anni", "5 anni o più")),
    obs_belief       = as.numeric(factor(raw$obsolescence_belief_raw, levels = agr_levels)),
    eco_belief       = as.numeric(factor(raw$ecological_belief_raw, levels = agr_levels)),
    cost_barrier     = as.integer(raw$primary_obstacle_raw ==
                         "Il costo della riparazione è troppo vicino al prezzo del nuovo."),
    score_imp             = as.numeric(raw$repair_score_imp),
    rep_underst           = as.numeric(raw$repair_eval_capacity),
    perf_imp              = as.numeric(factor(raw$performance_imp_raw, levels = imp_levels)),
    orig_parts_imp        = as.numeric(raw$orig_parts_imp),
    parts_barrier_belief  = as.numeric(factor(raw$parts_barrier_belief_raw, levels = agr_levels)),
    battery_health_belief = as.numeric(factor(raw$battery_health_belief_raw, levels = agr_levels)),
    repair_warranty_val   = as.numeric(raw$repair_warranty_val),
    info_est_cost         = as.integer(grepl("Costo stimato della riparazione.", raw$info_sought_multi, fixed = TRUE)),
    info_orig_parts       = as.integer(grepl("Disponibilità di pezzi di ricambio originali.", raw$info_sought_multi, fixed = TRUE)),
    info_repair_time      = as.integer(grepl("Tempo necessario per la riparazione.", raw$info_sought_multi, fixed = TRUE)),
    info_rem_life         = as.integer(grepl("Vita utile stimata residua dopo la riparazione.", raw$info_sought_multi, fixed = TRUE)),
    info_new_device       = as.integer(grepl("Opzioni per un dispositivo nuovo con caratteristiche superiori.", raw$info_sought_multi, fixed = TRUE)),
    stringsAsFactors      = FALSE
  )
  d$wtp_ord <- factor(d$wtp_num, levels = 0:4, ordered = TRUE)
  d$repair_wtp_ord <- factor(d$repair_wtp_class, levels = 0:4, ordered = TRUE)
  d$age_band <- ifelse(
    d$age_raw %in% c("Meno di 18 anni", "18 - 24 anni", "25 - 34 anni"), "18-34",
    ifelse(d$age_raw %in% c("35 - 44 anni", "45 - 54 anni"), "35-54", "55+")
  )
  d$age_band4 <- ifelse(
    d$age_raw %in% c("Meno di 18 anni", "18 - 24 anni", "25 - 34 anni"), "18-34",
    ifelse(d$age_raw %in% c("35 - 44 anni", "45 - 54 anni"), "35-54",
           ifelse(d$age_raw == "55 - 64 anni", "55-64", "65+"))
  )
  rownames(d) <- NULL
  return(d)
}

# ------------------------------------------------------------------------------
# Helper functions: Turnbull, AFT distributions, Spike, Firth
# ------------------------------------------------------------------------------
turnbull_lower_bound <- function(lower_endpoints) {
  L <- as.numeric(lower_endpoints)
  n <- length(L)
  m <- mean(L)
  se <- sqrt(mean((L - m)^2) / n)
  c(mean = m, se = se)
}

get_LU <- function(y, open_mode = "rc75") {
  L <- ifelse(y <= 1, 0, ifelse(y == 2, 25, ifelse(y == 3, 50,
         switch(open_mode, rc75 = 75, rc100 = 100, rc125 = 125, rc150 = 150,
                b100_125 = 100, b100_150 = 100, gap100 = 100))))
  U <- ifelse(y <= 1, 25, ifelse(y == 2, 50, ifelse(y == 3,
       ifelse(open_mode == "gap100", 100, 75),
       switch(open_mode, rc75 = Inf, rc100 = Inf, rc125 = Inf, rc150 = Inf,
              b100_125 = 125, b100_150 = 150, gap100 = Inf))))
  list(L = L, U = U)
}

aft_cdf <- function(val, mu, sig, dist = "weibull") {
  out <- rep(0, length(val))
  out[is.infinite(val)] <- 1
  pos <- (val > 0) & is.finite(val)
  if (any(pos)) {
    if (dist == "gamma") {
      shape <- 1 / (sig * sig)
      scale_i <- exp(pmin(pmax(mu[pos], -30), 30)) / shape
      out[pos] <- pgamma(val[pos], shape = shape, scale = scale_i)
    } else {
      z <- (log(val[pos]) - mu[pos]) / sig
      if (dist %in% c("weibull", "exponential")) {
        out[pos] <- 1 - exp(-exp(pmin(pmax(z, -50), 50)))
      } else if (dist == "lognormal") {
        out[pos] <- pnorm(z)
      } else if (dist == "loglogistic") {
        out[pos] <- plogis(pmin(pmax(z, -50), 50))
      } else {
        stop(paste("Unsupported distribution:", dist))
      }
    }
  }
  out
}

aft_expected_amount <- function(mu, sig, dist = "weibull") {
  if (dist %in% c("weibull", "exponential")) {
    exp(mu) * gamma(1 + sig)
  } else if (dist == "gamma") {
    exp(mu)
  } else if (dist == "lognormal") {
    exp(mu + 0.5 * sig * sig)
  } else if (dist == "loglogistic") {
    if (sig >= 1) rep(NA_real_, length(mu)) else exp(mu) * (pi * sig / sin(pi * sig))
  } else {
    stop(paste("Unsupported distribution:", dist))
  }
}

fit_aft_dist <- function(X, L, U, dist = "weibull", weights = NULL, p0 = NULL) {
  n <- nrow(X); k <- ncol(X)
  w <- if (is.null(weights)) rep(1, n) else as.numeric(weights)
  fix_sig <- (dist == "exponential")

  nll <- function(par) {
    beta <- par[1:k]
    sig <- if (fix_sig) 1 else exp(pmin(pmax(par[k + 1], -10), 5))
    mu <- as.numeric(X %*% beta)
    prob <- pmax(aft_cdf(U, mu, sig, dist) - aft_cdf(L, mu, sig, dist), 1e-300)
    -sum(w * log(prob))
  }

  if (is.null(p0)) {
    p0 <- rep(0, if (fix_sig) k else k + 1)
    p0[1] <- 3.5
    if (!fix_sig) p0[k + 1] <- log(if (dist %in% c("loglogistic", "gamma")) 0.5 else 0.7)
  }
  opt <- optim(p0, nll, method = "BFGS", control = list(reltol = 1e-12, maxit = 2000))
  beta <- opt$par[1:k]
  sig <- if (fix_sig) 1 else exp(opt$par[k + 1])
  amt <- aft_expected_amount(as.numeric(X %*% beta), sig, dist)
  mean_wtp <- if (all(is.finite(amt))) weighted.mean(amt, w) else NA_real_
  list(beta = beta, sigma = sig, ll = -opt$value, mean_wtp = mean_wtp,
       npar = length(opt$par), params = opt$par)
}

fit_spike_aft <- function(X, y, open_mode = "rc75", dist = "weibull",
                          weights = NULL, init_amt_params = NULL,
                          init_full_params = NULL, compute_se = TRUE) {
  n <- nrow(X); k <- ncol(X)
  w <- if (is.null(weights)) rep(1, n) else as.numeric(weights)
  lu <- get_LU(y, open_mode)
  L <- lu$L; U <- lu$U
  is_zero <- (y == 0)
  is_pos  <- !is_zero

  if (!is.null(init_full_params)) {
    p0 <- as.numeric(init_full_params)
  } else if (!is.null(init_amt_params)) {
    p0 <- c(init_amt_params, -1.7, 3.5)
  } else {
    p0 <- rep(0, k + 3)
    p0[1] <- 3.0
    p0[k + 1] <- log(if (dist %in% c("loglogistic", "gamma")) 0.45 else 0.55)
    p0[k + 2] <- -2.0
    p0[k + 3] <- 3.5
  }

  nll <- function(par) {
    beta <- par[1:k]
    sig  <- exp(pmin(pmax(par[k + 1], -10), 5))
    g0   <- par[k + 2]
    lam  <- par[k + 3]
    mu   <- as.numeric(X %*% beta)
    ppos <- plogis(pmin(pmax(g0 + lam * as.numeric(X[, -1, drop = FALSE] %*% beta[-1]), -50), 50))
    pamt <- pmax(aft_cdf(U, mu, sig, dist) - aft_cdf(L, mu, sig, dist), 1e-300)
    ll <- ifelse(is_zero, log(pmax(1 - ppos, 1e-300)), log(pmax(ppos, 1e-300)) + log(pamt))
    -sum(w * ll)
  }

  if (dist == "weibull") {
    has_L <- is_pos & (L > 0) & is.finite(L)
    has_U <- is_pos & (U > 0) & is.finite(U)
    inf_U <- is_pos & is.infinite(U)
    logL <- ifelse(has_L, log(ifelse(has_L, L, 1)), 0)
    logU <- ifelse(has_U, log(ifelse(has_U, U, 1)), 0)
    X_no0 <- X[, -1, drop = FALSE]

    gr_weib <- function(par) {
      beta <- par[1:k]
      ls   <- pmin(pmax(par[k + 1], -10), 5)
      sig  <- exp(ls)
      g0   <- par[k + 2]
      lam  <- par[k + 3]
      mu   <- as.numeric(X %*% beta)
      idx_lin <- as.numeric(X_no0 %*% beta[-1])
      eta  <- pmin(pmax(g0 + lam * idx_lin, -50), 50)
      ppos <- plogis(eta)

      zL <- ifelse(has_L, pmin(pmax((logL - mu) / sig, -50), 50), -50)
      zU <- ifelse(has_U, pmin(pmax((logU - mu) / sig, -50), 50),  50)
      eL <- ifelse(has_L, exp(zL), 0)
      eU <- ifelse(has_U, exp(zU), 0)
      FL <- ifelse(has_L, -expm1(-eL), 0)
      FU <- ifelse(inf_U, 1, ifelse(has_U, -expm1(-eU), 0))
      fL <- ifelse(has_L, exp(zL - eL), 0)
      fU <- ifelse(has_U, exp(zU - eU), 0)
      prob <- pmax(FU - FL, 1e-300)

      d_eta <- w * (as.numeric(is_pos) - ppos)
      d_mu  <- ifelse(is_pos, -w * (fU - fL) / (prob * sig), 0)
      d_ls  <- ifelse(is_pos, -w * (fU * zU - fL * zL) / prob, 0)

      g <- numeric(k + 3)
      g[1] <- -sum(d_mu * X[, 1])
      g[2:k] <- -as.numeric(crossprod(X_no0, d_mu + lam * d_eta))
      g[k + 1] <- -sum(d_ls)
      g[k + 2] <- -sum(d_eta)
      g[k + 3] <- -sum(d_eta * idx_lin)
      g
    }

    opt <- optim(p0, nll, gr_weib, method = "BFGS", hessian = compute_se,
                 control = list(reltol = 1e-12, maxit = 2000))
  } else {
    opt <- optim(p0, nll, method = "BFGS", hessian = compute_se,
                 control = list(reltol = 1e-12, maxit = 2000))
  }
  se <- if (compute_se) sqrt(diag(solve(opt$hessian))) else rep(NA_real_, length(opt$par))
  beta <- opt$par[1:k]; sig <- exp(opt$par[k + 1]); g0 <- opt$par[k + 2]; lam <- opt$par[k + 3]
  ppos <- plogis(g0 + lam * as.numeric(X[, -1, drop = FALSE] %*% beta[-1]))
  amt <- aft_expected_amount(as.numeric(X %*% beta), sig, dist)
  mean_sp <- if (all(is.finite(amt))) weighted.mean(ppos * amt, w) else NA_real_

  ame <- NULL
  if (dist == "weibull" && all(is.finite(amt))) {
    ame <- beta[-1] * weighted.mean(amt * ppos * (1 + lam * (1 - ppos)), w)
    names(ame) <- colnames(X)[-1]
    female_col <- match("female", colnames(X))
    X_f0 <- X_f1 <- X
    X_f0[, female_col] <- 0; X_f1[, female_col] <- 1
    e0 <- plogis(g0 + lam * as.numeric(X_f0[, -1, drop = FALSE] %*% beta[-1])) *
      aft_expected_amount(as.numeric(X_f0 %*% beta), sig, dist)
    e1 <- plogis(g0 + lam * as.numeric(X_f1[, -1, drop = FALSE] %*% beta[-1])) *
      aft_expected_amount(as.numeric(X_f1 %*% beta), sig, dist)
    ame["female"] <- weighted.mean(e1 - e0, w)
  }

  list(beta = beta, se_beta = se[1:k], sigma = sig, gamma0 = g0, se_g0 = se[k + 2],
       lambda = lam, se_lam = se[k + 3], ll = -opt$value, mean_wtp = mean_sp,
       ame = ame, params = opt$par, npar = length(opt$par))
}

firth_logit <- function(X, y) {
  objective <- function(b) {
    eta <- as.numeric(X %*% b)
    p <- plogis(eta)
    info <- crossprod(X, X * as.numeric(p * (1 - p)))
    det_info <- determinant(info, logarithm = TRUE)
    if (det_info$sign <= 0 || !is.finite(det_info$modulus)) return(1e100)
    log1p_exp <- ifelse(eta > 0, eta + log1p(exp(-eta)), log1p(exp(eta)))
    ll <- sum(y * eta - log1p_exp)
    -ll - 0.5 * as.numeric(det_info$modulus)
  }
  start <- rep(0, ncol(X))
  opt <- optim(start, objective, method = "BFGS", hessian = TRUE,
               control = list(maxit = 2000, reltol = 1e-11))
  cov <- solve(opt$hessian)
  se <- sqrt(diag(cov))
  list(beta = opt$par, se = se, p = 2 * pnorm(-abs(opt$par / se)), penalized_ll = -opt$value)
}

# ------------------------------------------------------------------------------
# Load Adult Sample
# ------------------------------------------------------------------------------
d <- load_and_recode(data_path, adult_only = TRUE)
N <- nrow(d)
cat(sprintf("=== Adult Analytic Sample: N = %d ===\n", N))

# ------------------------------------------------------------------------------
# Table 1: Sample Composition (disaggregating Age 55+ into 55-64 and 65+)
# ------------------------------------------------------------------------------
occ_order <- c("Lavoratore dipendente", "Studente", "Pensionato",
               "Libero professionista / Imprenditore", "Disoccupato / In cerca di occupazione")
table1 <- data.frame(
  Characteristic = c(
    "Female", "Age 18–34", "Age 35–54", "Age 55+",
    "  of which Age 55–64", "  of which Age 65+",
    "Aged 45 or older", "IT / engineering / electronics sector",
    "Technical skill (1–10)", "Ever attempted DIY repair",
    "Stated premium class: €0 / ≤25 / ≤50 / ≤75 / ≥100",
    "Cost as primary out-of-warranty barrier",
    "Occupation: emp / stu / ret / self / unemp"
  ),
  `Sample (N = 206)` = c(
    sprintf("%.1f%%", 100 * mean(d$female)),
    sprintf("%.1f%%", 100 * mean(d$age_band == "18-34")),
    sprintf("%.1f%%", 100 * mean(d$age_band == "35-54")),
    sprintf("%.1f%%", 100 * mean(d$age_band == "55+")),
    sprintf("%.1f%%", 100 * mean(d$age_raw == "55 - 64 anni")),
    sprintf("%.1f%%", 100 * mean(d$age_raw == "65 anni o più")),
    sprintf("%.1f%%", 100 * mean(d$age_raw %in% c("45 - 54 anni", "55 - 64 anni", "65 anni o più"))),
    sprintf("%.1f%%", 100 * mean(d$it_sector)),
    sprintf("mean %.2f; median %.0f; %.1f%% in tiers 1–3", mean(d$tech_skill), median(d$tech_skill), 100 * mean(d$tech_skill <= 3)),
    sprintf("%.1f%% (%.1f%% successfully)", 100 * mean(d$diy), 100 * mean(d$diy_succ)),
    paste0(paste(sprintf("%.1f", 100 * as.numeric(table(factor(d$wtp_num, levels = 0:4))) / N), collapse = " / "), "%"),
    sprintf("%.1f%%", 100 * mean(d$cost_barrier)),
    paste0(paste(sprintf("%.1f", 100 * vapply(occ_order, function(x) mean(d$occ == x), numeric(1))), collapse = " / "), "%")
  ),
  `ISTAT 2025 benchmark (adults)` = c("51.7%", "20.9%", "34.6%", "44.5%", rep("—", 9)),
  check.names = FALSE, stringsAsFactors = FALSE
)
write.csv(table1, file.path(out_dir, "table1_sample_composition.csv"), row.names = FALSE)

# ------------------------------------------------------------------------------
# Table 3: Model 1 — Proportional-Odds Ordinal Logit
# ------------------------------------------------------------------------------
f_m1 <- wtp_ord ~ price_sens + rep_imp + dur_imp + obs_belief + eco_belief +
  tech_skill + score_imp + age_class + female
m1 <- polr(f_m1, data = d, Hess = TRUE, method = "logistic")
m1_null <- polr(wtp_ord ~ 1, data = d, Hess = TRUE, method = "logistic")
ct1 <- coef(summary(m1))
p1 <- 2 * pnorm(abs(ct1[, "t value"]), lower.tail = FALSE)
b1 <- coef(m1)
eta1 <- as.numeric(model.matrix(m1)[, -1] %*% b1)
p_gt50 <- plogis(eta1 - m1$zeta[3])
dF1 <- p_gt50 * (1 - p_gt50)
ame1 <- sapply(b1, function(bj) mean(dF1 * bj))

tab3 <- data.frame(
  Regressor = unname(LABELS[names(b1)]),
  Coeff     = round(b1, 3),
  SE        = round(ct1[names(b1), "Std. Error"], 3),
  p         = round(p1[names(b1)], 3),
  Sig       = pstars(p1[names(b1)]),
  OR        = round(exp(b1), 2),
  AME_gt50  = round(ame1, 3),
  stringsAsFactors = FALSE
)
write.csv(tab3, file.path(out_dir, "table3_model1_ordinal_logit.csv"), row.names = FALSE)
cat(sprintf("[Table 3] LL = %.3f | LR chi2(%d) = %.2f | pseudo-R2 = %.3f\n",
            as.numeric(logLik(m1)), length(b1),
            2 * (as.numeric(logLik(m1)) - as.numeric(logLik(m1_null))),
            1 - as.numeric(logLik(m1)) / as.numeric(logLik(m1_null))))

# Table B10: Gender interaction
m1_inter <- polr(update(f_m1, . ~ . + female:rep_imp), data = d, Hess = TRUE, method = "logistic")
int_name <- grep("female.*rep_imp|rep_imp.*female", names(coef(m1_inter)), value = TRUE)
int_wald <- (coef(m1_inter)[int_name] / sqrt(vcov(m1_inter)[int_name, int_name]))^2
int_lr <- 2 * (as.numeric(logLik(m1_inter)) - as.numeric(logLik(m1)))
write.csv(data.frame(
  Test = c("Wald", "Likelihood-ratio"),
  Statistic = c(int_wald, int_lr),
  df = c(1, 1),
  p_value = c(pchisq(int_wald, 1, lower.tail = FALSE), pchisq(int_lr, 1, lower.tail = FALSE))
), file.path(out_dir, "tableB10_gender_interaction.csv"), row.names = FALSE)

# ------------------------------------------------------------------------------
# Table 4: Interval-Censored AFT Weibull, Spike, and Two-Part (rc75 & gap100)
# ------------------------------------------------------------------------------
make_surv <- function(wtp_num, open_mode = "rc75") {
  L <- ifelse(wtp_num <= 1, NA_real_, ifelse(wtp_num == 2, 25, ifelse(wtp_num == 3, 50,
         switch(open_mode, rc75 = 75, rc100 = 100, rc125 = 125, rc150 = 150,
                b100_125 = 100, b100_150 = 100, gap100 = 100))))
  U <- ifelse(wtp_num <= 1, 25, ifelse(wtp_num == 2, 50, ifelse(wtp_num == 3,
         ifelse(open_mode == "gap100", 100, 75),
         switch(open_mode, rc75 = NA_real_, rc100 = NA_real_, rc125 = NA_real_, rc150 = NA_real_,
                b100_125 = 125, b100_150 = 150, gap100 = NA_real_))))
  Surv(L, U, type = "interval2")
}

f_aft <- ~ price_sens + rep_imp + dur_imp + obs_belief + eco_belief +
  tech_skill + score_imp + age_class + female
X1_aft <- model.matrix(f_aft, data = d)

weib_mean_individual <- function(fit, dat, weights = rep(1, nrow(dat))) {
  lp <- as.numeric(predict(fit, newdata = dat, type = "lp"))
  weighted.mean(exp(lp) * gamma(1 + fit$scale), weights)
}

fit_weib     <- survreg(update(f_aft, make_surv(wtp_num, "rc75") ~ .), data = d, dist = "weibull")
fit_weib_gap <- survreg(update(f_aft, make_surv(wtp_num, "gap100") ~ .), data = d, dist = "weibull")
mean_weib     <- weib_mean_individual(fit_weib, d)
mean_weib_gap <- weib_mean_individual(fit_weib_gap, d)

d$wtp_pos <- as.integer(d$wtp_num > 0)
m_part <- glm(update(f_aft, wtp_pos ~ .), data = d, family = binomial())
d_pos  <- d[d$wtp_pos == 1, ]
fit_amt     <- survreg(update(f_aft, make_surv(wtp_num, "rc75") ~ .), data = d_pos, dist = "weibull")
fit_amt_gap <- survreg(update(f_aft, make_surv(wtp_num, "gap100") ~ .), data = d_pos, dist = "weibull")
ll_2p <- as.numeric(logLik(m_part)) + as.numeric(logLik(fit_amt))

sp <- fit_spike_aft(X1_aft, d$wtp_num, "rc75", dist = "weibull",
                    init_amt_params = c(coef(fit_amt), log(fit_amt$scale)), compute_se = TRUE)
sp_gap <- fit_spike_aft(X1_aft, d$wtp_num, "gap100", dist = "weibull",
                        init_amt_params = c(coef(fit_amt_gap), log(fit_amt_gap$scale)), compute_se = TRUE)

mean_2part <- mean(fitted(m_part) *
  exp(as.numeric(predict(fit_amt, newdata = d, type = "lp"))) * gamma(1 + fit_amt$scale))
mean_2part_gap <- mean(fitted(m_part) *
  exp(as.numeric(predict(fit_amt_gap, newdata = d, type = "lp"))) * gamma(1 + fit_amt_gap$scale))

# 2,000 shared Park-Miller bootstrap draws (seed 42) for rc75 & gap100
boot_1p_rc75 <- boot_sp_rc75 <- boot_1p_gap <- boot_sp_gap <- numeric(2000)
boot_sp_ames <- matrix(NA_real_, nrow = 2000, ncol = length(X1_COLS))
init_rc75 <- c(coef(fit_amt), log(fit_amt$scale))
init_gap  <- c(coef(fit_amt_gap), log(fit_amt_gap$scale))
state <- 42
modulus <- 2147483647
for (b in seq_len(2000)) {
  idx <- integer(N)
  for (j in seq_len(N)) {
    state <- (48271 * state) %% modulus
    idx[j] <- (state %% N) + 1
  }
  db <- d[idx, , drop = FALSE]
  Xb <- X1_aft[idx, , drop = FALSE]
  fb75 <- survreg(update(f_aft, make_surv(wtp_num, "rc75") ~ .), data = db, dist = "weibull")
  boot_1p_rc75[b] <- weib_mean_individual(fb75, db)
  sb75 <- fit_spike_aft(Xb, db$wtp_num, "rc75", dist = "weibull", init_full_params = sp$params, compute_se = FALSE)
  boot_sp_rc75[b] <- sb75$mean_wtp
  boot_sp_ames[b, ] <- sb75$ame

  fbg <- survreg(update(f_aft, make_surv(wtp_num, "gap100") ~ .), data = db, dist = "weibull")
  boot_1p_gap[b] <- weib_mean_individual(fbg, db)
  sbg <- fit_spike_aft(Xb, db$wtp_num, "gap100", dist = "weibull", init_full_params = sp_gap$params, compute_se = FALSE)
  boot_sp_gap[b] <- sbg$mean_wtp
}
ci_1p     <- quantile(boot_1p_rc75, c(0.025, 0.975), names = FALSE)
ci_sp     <- quantile(boot_sp_rc75, c(0.025, 0.975), names = FALSE)
ci_1p_gap <- quantile(boot_1p_gap,  c(0.025, 0.975), names = FALSE)
ci_sp_gap <- quantile(boot_sp_gap,  c(0.025, 0.975), names = FALSE)
spike_ame_se <- apply(boot_sp_ames, 2, sd)
spike_ame_ci_lo <- apply(boot_sp_ames, 2, quantile, probs = 0.025, names = FALSE)
spike_ame_ci_hi <- apply(boot_sp_ames, 2, quantile, probs = 0.975, names = FALSE)

coef_names <- names(coef(fit_weib))
t4_order <- c("rep_imp", "obs_belief", "age_class", "price_sens", "dur_imp",
              "eco_belief", "tech_skill", "score_imp", "female", "(Intercept)")
tab4_rows <- lapply(t4_order, function(nm) {
  j <- match(nm, coef_names)
  part_p <- coef(summary(m_part))[nm, "Pr(>|z|)"]
  data.frame(
    Regressor = unname(LABELS[nm]),
    One_part_Weibull = sprintf("%.3f%s (%.3f)", coef(fit_weib)[nm], pstars(2 * pnorm(-abs(coef(fit_weib)[nm] / sqrt(vcov(fit_weib)[nm, nm])))), sqrt(vcov(fit_weib)[nm, nm])),
    Spike_single_index = sprintf("%.3f%s (%.3f)", sp$beta[j], pstars(2 * pnorm(-abs(sp$beta[j] / sp$se_beta[j]))), sp$se_beta[j]),
    Two_part_participation = sprintf("%.3f%s (%.3f)", coef(m_part)[nm], pstars(part_p), coef(summary(m_part))[nm, "Std. Error"]),
    Two_part_amount_gt0 = sprintf("%.3f%s (%.3f)", coef(fit_amt)[nm], pstars(2 * pnorm(-abs(coef(fit_amt)[nm] / sqrt(vcov(fit_amt)[nm, nm])))), sqrt(vcov(fit_amt)[nm, nm])),
    stringsAsFactors = FALSE
  )
})
tab4 <- do.call(rbind, tab4_rows)
tab4 <- rbind(tab4,
  data.frame(Regressor = "Scale sigma", One_part_Weibull = sprintf("%.3f", fit_weib$scale), Spike_single_index = sprintf("%.3f", sp$sigma), Two_part_participation = "—", Two_part_amount_gt0 = sprintf("%.3f", fit_amt$scale)),
  data.frame(Regressor = "Participation intercept gamma0", One_part_Weibull = "—", Spike_single_index = sprintf("%.3f%s (%.3f)", sp$gamma0, pstars(2 * pnorm(-abs(sp$gamma0 / sp$se_g0))), sp$se_g0), Two_part_participation = "—", Two_part_amount_gt0 = "—"),
  data.frame(Regressor = "Participation slope lambda", One_part_Weibull = "—", Spike_single_index = sprintf("%.3f%s (%.3f)", sp$lambda, pstars(2 * pnorm(-abs(sp$lambda / sp$se_lam))), sp$se_lam), Two_part_participation = "—", Two_part_amount_gt0 = "—"),
  data.frame(Regressor = "Log-likelihood", One_part_Weibull = sprintf("%.3f", as.numeric(logLik(fit_weib))), Spike_single_index = sprintf("%.3f", sp$ll), Two_part_participation = sprintf("%.3f", as.numeric(logLik(m_part))), Two_part_amount_gt0 = sprintf("%.3f", as.numeric(logLik(fit_amt)))),
  data.frame(Regressor = "Parameters / AIC / BIC", One_part_Weibull = sprintf("%d / %.1f / %.1f", length(coef(fit_weib)) + 1, AIC(fit_weib), BIC(fit_weib)), Spike_single_index = sprintf("%d / %.1f / %.1f", length(sp$params), 2 * length(sp$params) - 2 * sp$ll, log(N) * length(sp$params) - 2 * sp$ll), Two_part_participation = sprintf("%d / %.1f / %.1f", length(coef(m_part)) + length(coef(fit_amt)) + 1, 2 * (length(coef(m_part)) + length(coef(fit_amt)) + 1) - 2 * ll_2p, log(N) * (length(coef(m_part)) + length(coef(fit_amt)) + 1) - 2 * ll_2p), Two_part_amount_gt0 = ""),
  data.frame(Regressor = "Mean WTP, rc75 (EUR; individual average)", One_part_Weibull = sprintf("%.2f", mean_weib), Spike_single_index = sprintf("%.2f", sp$mean_wtp), Two_part_participation = sprintf("%.2f", mean_2part), Two_part_amount_gt0 = ""),
  data.frame(Regressor = "Mean WTP 95% bootstrap CI, rc75 (EUR)", One_part_Weibull = sprintf("%.2f–%.2f", ci_1p[1], ci_1p[2]), Spike_single_index = sprintf("%.2f–%.2f", ci_sp[1], ci_sp[2]), Two_part_participation = "—", Two_part_amount_gt0 = ""),
  data.frame(Regressor = "Mean WTP, gap100 (EUR; individual average)", One_part_Weibull = sprintf("%.2f", mean_weib_gap), Spike_single_index = sprintf("%.2f", sp_gap$mean_wtp), Two_part_participation = sprintf("%.2f", mean_2part_gap), Two_part_amount_gt0 = ""),
  data.frame(Regressor = "Mean WTP 95% bootstrap CI, gap100 (EUR)", One_part_Weibull = sprintf("%.2f–%.2f", ci_1p_gap[1], ci_1p_gap[2]), Spike_single_index = sprintf("%.2f–%.2f", ci_sp_gap[1], ci_sp_gap[2]), Two_part_participation = "—", Two_part_amount_gt0 = "")
)
write.csv(tab4, file.path(out_dir, "table4_interval_and_spike_wtp.csv"), row.names = FALSE)
cat(sprintf("[Table 4 rc75] 1p=%.2f (%.2f-%.2f) | Spike=%.2f (%.2f-%.2f) | 2p=%.2f | LLs: %.3f, %.3f, %.3f, %.3f\n",
            mean_weib, ci_1p[1], ci_1p[2], sp$mean_wtp, ci_sp[1], ci_sp[2], mean_2part,
            as.numeric(logLik(fit_weib)), sp$ll, as.numeric(logLik(m_part)), as.numeric(logLik(fit_amt))))
cat(sprintf("[Table 4 gap100] 1p=%.2f (%.2f-%.2f) | Spike=%.2f (%.2f-%.2f) | 2p=%.2f\n",
            mean_weib_gap, ci_1p_gap[1], ci_1p_gap[2], sp_gap$mean_wtp, ci_sp_gap[1], ci_sp_gap[2], mean_2part_gap))

# Table B13: Spike AMEs (EUR)
write.csv(data.frame(
  Regressor        = unname(LABELS[X1_COLS]),
  AME_EUR          = round(as.numeric(sp$ame[X1_COLS]), 2),
  Bootstrap_SE_EUR = round(spike_ame_se, 2),
  CI_lower_EUR     = round(spike_ame_ci_lo, 2),
  CI_upper_EUR     = round(spike_ame_ci_hi, 2),
  stringsAsFactors = FALSE
), file.path(out_dir, "tableB13_spike_ame.csv"), row.names = FALSE)

# Table B12: Firth participation logit
firth_part <- firth_logit(X1_aft, d$wtp_pos)
write.csv(data.frame(
  Regressor         = unname(LABELS[c("(Intercept)", X1_COLS)]),
  MLE_Coefficient   = round(as.numeric(coef(m_part)), 3),
  MLE_SE            = round(as.numeric(coef(summary(m_part))[, "Std. Error"]), 3),
  Firth_Coefficient = round(firth_part$beta, 3),
  Firth_SE          = round(firth_part$se, 3),
  Firth_p           = round(firth_part$p, 3),
  stringsAsFactors  = FALSE
), file.path(out_dir, "table4_participation_firth.csv"), row.names = FALSE)

# ------------------------------------------------------------------------------
# Table B2b: Nonparametric Turnbull (1976) & Distributional AFT Robustness
# ------------------------------------------------------------------------------
b2b_rows <- list()
pos_idx <- (d$wtp_num > 0)
p_part_i <- fitted(m_part)
for (mode in c("rc75", "gap100")) {
  lb_vec <- ifelse(d$wtp_num <= 1, 0, ifelse(d$wtp_num == 2, 25, ifelse(d$wtp_num == 3, 50,
            if (mode == "rc75") 75 else 100)))
  tb <- turnbull_lower_bound(lb_vec)
  b2b_rows[[length(b2b_rows) + 1]] <- data.frame(
    Coding = mode, Model_family = "Turnbull (nonparametric)",
    Distribution = "Nonparametric lower bound", Scale_or_CV = NA_real_,
    LogLik = NA_real_, AIC = NA_real_, BIC = NA_real_,
    Mean_WTP_EUR = round(tb["mean"], 2), SE_EUR = round(tb["se"], 2),
    stringsAsFactors = FALSE
  )
  lu_all <- get_LU(d$wtp_num, mode)
  lu_pos <- get_LU(d$wtp_num[pos_idx], mode)
  dists <- list(
    c("weibull", "Weibull"),
    c("gamma", "Gamma"),
    c("lognormal", "Log-normal"),
    c("loglogistic", "Log-logistic")
  )
  for (di in dists) {
    dk <- di[1]; dl <- di[2]
    r1 <- fit_aft_dist(X1_aft, lu_all$L, lu_all$U, dist = dk)
    b2b_rows[[length(b2b_rows) + 1]] <- data.frame(
      Coding = mode, Model_family = "One-part (4-class)", Distribution = dl,
      Scale_or_CV = round(r1$sigma, 3), LogLik = round(r1$ll, 3),
      AIC = round(2 * r1$npar - 2 * r1$ll, 1),
      BIC = round(log(N) * r1$npar - 2 * r1$ll, 1),
      Mean_WTP_EUR = round(r1$mean_wtp, 2), SE_EUR = NA_real_,
      stringsAsFactors = FALSE
    )

    ra <- fit_aft_dist(X1_aft[pos_idx, , drop = FALSE], lu_pos$L, lu_pos$U, dist = dk)
    amt_all <- aft_expected_amount(as.numeric(X1_aft %*% ra$beta), ra$sigma, dk)
    mean_2p_d <- if (all(is.finite(amt_all))) mean(p_part_i * amt_all) else NA_real_
    ll_2p_d <- as.numeric(logLik(m_part)) + ra$ll
    npar_2p <- length(coef(m_part)) + ra$npar

    rsp <- fit_spike_aft(X1_aft, d$wtp_num, mode, dist = dk, init_amt_params = ra$params, compute_se = FALSE)
    b2b_rows[[length(b2b_rows) + 1]] <- data.frame(
      Coding = mode, Model_family = "Spike, single-index (5-class)", Distribution = dl,
      Scale_or_CV = round(rsp$sigma, 3), LogLik = round(rsp$ll, 3),
      AIC = round(2 * rsp$npar - 2 * rsp$ll, 1),
      BIC = round(log(N) * rsp$npar - 2 * rsp$ll, 1),
      Mean_WTP_EUR = round(rsp$mean_wtp, 2), SE_EUR = NA_real_,
      stringsAsFactors = FALSE
    )
    b2b_rows[[length(b2b_rows) + 1]] <- data.frame(
      Coding = mode, Model_family = "Two-part (5-class)", Distribution = dl,
      Scale_or_CV = round(ra$sigma, 3), LogLik = round(ll_2p_d, 3),
      AIC = round(2 * npar_2p - 2 * ll_2p_d, 1),
      BIC = round(log(N) * npar_2p - 2 * ll_2p_d, 1),
      Mean_WTP_EUR = round(mean_2p_d, 2), SE_EUR = NA_real_,
      stringsAsFactors = FALSE
    )
  }
}
write.csv(do.call(rbind, b2b_rows), file.path(out_dir, "tableB2b_distributional_turnbull.csv"), row.names = FALSE)

# ------------------------------------------------------------------------------
# Table 5: Model 2 — Binary Logit on DIY Repair + 3-Attitude Falsification
# ------------------------------------------------------------------------------
f_m2 <- diy ~ tech_skill + it_sector + age_class + obs_belief +
  rep_underst + score_imp + price_sens + female
m2 <- glm(f_m2, data = d, family = binomial())
m2_null <- glm(diy ~ 1, data = d, family = binomial())
p2 <- fitted(m2)
ame2 <- sapply(coef(m2)[-1], function(bj) mean(p2 * (1 - p2) * bj))
auc_in <- as.numeric(auc(roc(d$diy, p2, quiet = TRUE)))

set.seed(42)
cv_aucs <- c()
for (rep_i in 1:20) {
  folds <- integer(N)
  for (outcome in sort(unique(d$diy))) {
    idx <- which(d$diy == outcome)
    folds[idx] <- sample(rep(1:10, length.out = length(idx)))
  }
  for (k_f in 1:10) {
    tr <- d[folds != k_f, ]; te <- d[folds == k_f, ]
    if (length(unique(te$diy)) < 2) next
    mk <- glm(f_m2, data = tr, family = binomial())
    pk <- predict(mk, newdata = te, type = "response")
    cv_aucs <- c(cv_aucs, as.numeric(auc(roc(te$diy, pk, quiet = TRUE))))
  }
}

p_m2 <- coef(summary(m2))[, "Pr(>|z|)"]
tab5 <- data.frame(
  Regressor = unname(LABELS[names(coef(m2))]),
  Coeff     = round(coef(m2), 3),
  SE        = round(coef(summary(m2))[, "Std. Error"], 3),
  p         = ifelse(p_m2 < 0.001, "<0.001", sprintf("%.3f", p_m2)),
  Sig       = pstars(p_m2),
  OR        = c("—", sprintf("%.2f", exp(coef(m2)[-1]))),
  AME       = c("—", sprintf("%+.3f", ame2)),
  stringsAsFactors = FALSE
)
write.csv(tab5, file.path(out_dir, "table5_model2_diy_logit.csv"), row.names = FALSE)
lr_m2 <- 2 * (as.numeric(logLik(m2)) - as.numeric(logLik(m2_null)))
cat(sprintf("[Table 5] LL = %.2f | LR chi2(8) = %.2f (p = %.2e) | pseudo-R2 = %.3f | AUC_in = %.3f | CV-AUC = %.3f\n",
            as.numeric(logLik(m2)), lr_m2, pchisq(lr_m2, 8, lower.tail = FALSE),
            1 - as.numeric(logLik(m2)) / as.numeric(logLik(m2_null)), auc_in, mean(cv_aucs)))

# Complete 3-attitude falsification test (eco_belief + rep_imp + dur_imp simultaneously)
m2_fals3 <- glm(update(f_m2, . ~ . + eco_belief + rep_imp + dur_imp), data = d, family = binomial())
lr_fals3 <- 2 * (as.numeric(logLik(m2_fals3)) - as.numeric(logLik(m2)))
ct_f3 <- coef(summary(m2_fals3))
cat(sprintf("[Sec 4.4.5 3-attitude falsification] LR chi2(3) = %.3f (p = %.3f) | eco=%.3f (p=%.3f), rep=%.3f (p=%.3f), dur=%.3f (p=%.3f), score=%.3f (p=%.3f)\n",
            lr_fals3, pchisq(lr_fals3, 3, lower.tail = FALSE),
            ct_f3["eco_belief", 1], ct_f3["eco_belief", 4],
            ct_f3["rep_imp", 1], ct_f3["rep_imp", 4],
            ct_f3["dur_imp", 1], ct_f3["dur_imp", 4],
            ct_f3["score_imp", 1], ct_f3["score_imp", 4]))

# ------------------------------------------------------------------------------
# Table 6: Post-Stratification Raking (A: 3-band ISTAT, B: alt, C: 4-band ISTAT)
# ------------------------------------------------------------------------------
run_raking <- function(dat, p_fem, p_age, age_col = "age_band") {
  bin_idx <- dat$gender %in% c("Donna", "Uomo")
  n_binary <- sum(bin_idx)
  n_all <- nrow(dat)
  w_full <- rep(1, n_all)
  targets_gender <- c("Donna" = p_fem * n_binary, "Uomo" = (1 - p_fem) * n_binary)
  targets_age <- p_age * n_all
  age_vals <- dat[[age_col]]
  for (iter in seq_len(500)) {
    for (g in names(targets_gender)) {
      idx <- bin_idx & dat$gender == g
      w_full[idx] <- w_full[idx] * targets_gender[g] / sum(w_full[idx])
    }
    for (a in names(targets_age)) {
      idx <- age_vals == a
      w_full[idx] <- w_full[idx] * targets_age[a] / sum(w_full[idx])
    }
  }
  dat$w_rk <- w_full
  des_full <- svydesign(ids = ~1, weights = ~w_rk, data = dat)
  m1w <- svyolr(f_m1, design = des_full)
  m2w <- suppressWarnings(svyglm(f_m2, design = des_full, family = quasibinomial()))
  fw  <- survreg(update(f_aft, make_surv(wtp_num, "rc75") ~ .), data = dat, weights = w_rk, dist = "weibull")
  wtp_w <- weib_mean_individual(fw, dat, w_full)
  sp_w <- fit_spike_aft(X1_aft, dat$wtp_num, "rc75", dist = "weibull",
                        weights = w_full, init_amt_params = init_rc75, compute_se = FALSE)$mean_wtp
  deff <- length(w_full) * sum(w_full^2) / (sum(w_full)^2)
  list(m1 = m1w, m2 = m2w, wtp = wtp_w, sp_wtp = sp_w,
       cb = 100 * weighted.mean(dat$cost_barrier, w_full),
       range = range(w_full), deff = deff, weights = w_full)
}

rkA <- run_raking(d, 0.517, c("18-34" = 0.209, "35-54" = 0.346, "55+" = 0.445), age_col = "age_band")
rkB <- run_raking(d, 0.510, c("18-34" = 0.230, "35-54" = 0.350, "55+" = 0.420), age_col = "age_band")
rkC <- run_raking(d, 0.517, c("18-34" = 0.209, "35-54" = 0.346, "55-64" = 0.155, "65+" = 0.290), age_col = "age_band4")
fmt_coef_p <- function(model, term) {
  b <- coef(model)[term]; se <- sqrt(vcov(model)[term, term])
  p <- 2 * pnorm(-abs(b / se))
  sprintf("%.3f; %.3f", b, p)
}
fmt_or_p <- function(model, term) {
  b <- coef(model)[term]; se <- sqrt(vcov(model)[term, term])
  p <- 2 * pnorm(-abs(b / se))
  sprintf("%.2f; %s", exp(b), ifelse(p < 0.001, "<0.001", sprintf("%.3f", p)))
}
fmt_p_only <- function(model, term) {
  b <- coef(model)[term]; se <- sqrt(vcov(model)[term, term])
  sprintf("%.3f", 2 * pnorm(-abs(b / se)))
}
table6 <- data.frame(
  Quantity = c(
    "M1: repairability importance (b; p)", "M1: price sensitivity (b; p)",
    "M1: age class (b; p)", "M1: technical skill (p)",
    "M1: repair-score importance (b; p)",
    "M2: technical skill (OR; p)", "M2: IT sector (OR; p)",
    "M2: obsolescence belief (OR; p)", "M2: age class (OR; p)",
    "Cost as primary repair barrier",
    "Mean stated WTP, Weibull (EUR)",
    "Mean stated WTP, Spike single-index (EUR)",
    "Kish design effect (max weight)",
    "Non-binary/undisclosed respondents' age-calibration weight sum"
  ),
  Unweighted = c(
    fmt_coef_p(m1, "rep_imp"), fmt_coef_p(m1, "price_sens"),
    fmt_coef_p(m1, "age_class"), fmt_p_only(m1, "tech_skill"),
    fmt_coef_p(m1, "score_imp"),
    fmt_or_p(m2, "tech_skill"), fmt_or_p(m2, "it_sector"),
    fmt_or_p(m2, "obs_belief"), fmt_or_p(m2, "age_class"),
    sprintf("%.1f%%", 100 * mean(d$cost_barrier)),
    sprintf("%.2f", mean_weib),
    sprintf("%.2f", sp$mean_wtp),
    "1.000 (1.00)",
    "—"
  ),
  `Raking A (ISTAT)` = c(
    fmt_coef_p(rkA$m1, "rep_imp"), fmt_coef_p(rkA$m1, "price_sens"),
    fmt_coef_p(rkA$m1, "age_class"), fmt_p_only(rkA$m1, "tech_skill"),
    fmt_coef_p(rkA$m1, "score_imp"),
    fmt_or_p(rkA$m2, "tech_skill"), fmt_or_p(rkA$m2, "it_sector"),
    fmt_or_p(rkA$m2, "obs_belief"), fmt_or_p(rkA$m2, "age_class"),
    sprintf("%.1f%%", rkA$cb),
    sprintf("%.2f", rkA$wtp),
    sprintf("%.2f", rkA$sp_wtp),
    sprintf("%.3f (%.2f)", rkA$deff, max(rkA$weights)),
    sprintf("%.3f", sum(rkA$weights[!d$binary_gender]))
  ),
  `Raking B (alt.)` = c(
    fmt_coef_p(rkB$m1, "rep_imp"), fmt_coef_p(rkB$m1, "price_sens"),
    fmt_coef_p(rkB$m1, "age_class"), fmt_p_only(rkB$m1, "tech_skill"),
    fmt_coef_p(rkB$m1, "score_imp"),
    fmt_or_p(rkB$m2, "tech_skill"), fmt_or_p(rkB$m2, "it_sector"),
    fmt_or_p(rkB$m2, "obs_belief"), fmt_or_p(rkB$m2, "age_class"),
    sprintf("%.1f%%", rkB$cb),
    sprintf("%.2f", rkB$wtp),
    sprintf("%.2f", rkB$sp_wtp),
    sprintf("%.3f (%.2f)", rkB$deff, max(rkB$weights)),
    sprintf("%.3f", sum(rkB$weights[!d$binary_gender]))
  ),
  `Raking C (4-band)` = c(
    fmt_coef_p(rkC$m1, "rep_imp"), fmt_coef_p(rkC$m1, "price_sens"),
    fmt_coef_p(rkC$m1, "age_class"), fmt_p_only(rkC$m1, "tech_skill"),
    fmt_coef_p(rkC$m1, "score_imp"),
    fmt_or_p(rkC$m2, "tech_skill"), fmt_or_p(rkC$m2, "it_sector"),
    fmt_or_p(rkC$m2, "obs_belief"), fmt_or_p(rkC$m2, "age_class"),
    sprintf("%.1f%%", rkC$cb),
    sprintf("%.2f", rkC$wtp),
    sprintf("%.2f", rkC$sp_wtp),
    sprintf("%.3f (%.2f)", rkC$deff, max(rkC$weights)),
    sprintf("%.3f", sum(rkC$weights[!d$binary_gender]))
  ),
  check.names = FALSE, stringsAsFactors = FALSE
)
write.csv(table6, file.path(out_dir, "table6_post_stratification_raking.csv"), row.names = FALSE)

# ------------------------------------------------------------------------------
# Appendix B: Tables B1–B15
# ------------------------------------------------------------------------------
# Table B1
b1_specs <- list("> EUR 25 (59.2%)" = d$wtp_num >= 2, "> EUR 50 (26.7%)" = d$wtp_num >= 3, ">= EUR 100 (12.6%)" = d$wtp_num == 4)
b1_models <- lapply(b1_specs, function(y) glm(y ~ price_sens + rep_imp + dur_imp + obs_belief +
                                                eco_belief + tech_skill + score_imp + age_class + female,
                                              data = d, family = binomial()))
b1_rows <- lapply(X1_COLS, function(term) {
  vals <- vapply(b1_models, function(m) sprintf("%.3f (%.3f)", coef(m)[term], coef(summary(m))[term, "Pr(>|z|)"]), character(1))
  data.frame(Regressor = unname(LABELS[term]), `> EUR 25 (59.2%)` = vals[1], `> EUR 50 (26.7%)` = vals[2], `>= EUR 100 (12.6%)` = vals[3],
             check.names = FALSE, stringsAsFactors = FALSE)
})
write.csv(do.call(rbind, b1_rows), file.path(out_dir, "tableB1_binary_dichotomizations.csv"), row.names = FALSE)

# Table B2
b2_modes <- list(
  c("Right-censored at EUR 75 (baseline)", "rc75", "Exhaustive only if top class is recoded as >= EUR 75; contradicts questionnaire wording", "None"),
  c("Right-censored at EUR 100", "rc100", "Improper: (EUR 75, EUR 100) is unassigned", "(EUR 75, EUR 100)"),
  c("Bounded interval EUR [100, 125]", "b100_125", "Improper: gap and values above EUR 125 are unassigned", "(EUR 75, EUR 100), (EUR 125, infinity)"),
  c("Bounded interval EUR [100, 150]", "b100_150", "Improper: gap and values above EUR 150 are unassigned", "(EUR 75, EUR 100), (EUR 150, infinity)"),
  c("Right-censored at EUR 125", "rc125", "Improper: (EUR 75, EUR 125) is unassigned", "(EUR 75, EUR 125)"),
  c("Right-censored at EUR 150", "rc150", "Improper: (EUR 75, EUR 150) is unassigned", "(EUR 75, EUR 150)"),
  c("Proper partition: merge (EUR 75, EUR 100) into <= EUR 75; top class [EUR 100, infinity)", "gap100", "Proper partition, explicitly assigns the gap", "None")
)
b2_rows <- lapply(b2_modes, function(item) {
  sv <- make_surv(d$wtp_num, item[2])
  f_b2 <- as.formula(paste("sv ~", paste(X1_COLS, collapse = " + ")), env = environment())
  f <- survreg(f_b2, data = d, dist = "weibull")
  sm <- summary(f)$table
  data.frame(
    Treatment = item[1],
    Repairability_imp_SE = sprintf("%.3f (%.3f)", coef(f)["rep_imp"], sm["rep_imp", "Std. Error"]),
    Price_sens_SE = sprintf("%.3f (%.3f)", coef(f)["price_sens"], sm["price_sens", "Std. Error"]),
    Age_class_SE = sprintf("%.3f (%.3f)", coef(f)["age_class"], sm["age_class", "Std. Error"]),
    Scale = round(f$scale, 3), LogLik = round(as.numeric(logLik(f)), 2),
    Mean_WTP_EUR = round(weib_mean_individual(f, d), 1),
    Likelihood_status = item[3], Unassigned_support = item[4],
    stringsAsFactors = FALSE
  )
})
write.csv(do.call(rbind, b2_rows), file.path(out_dir, "tableB2_censoring_sensitivity.csv"), row.names = FALSE)

# Table B3 (with Firth OR column)
b3_groups <- list(
  "Men" = d$gender == "Uomo", "Women" = d$gender == "Donna",
  "Age 18-34" = d$age_band == "18-34", "Age 35-54" = d$age_band == "35-54",
  "Age 55+" = d$age_band == "55+"
)
b3_rows <- lapply(names(b3_groups), function(group) {
  sub <- d[b3_groups[[group]], , drop = FALSE]
  x1_sub <- if (group %in% c("Men", "Women")) update(f_m1, . ~ . - female) else f_m1
  x2_sub <- if (group %in% c("Men", "Women")) update(f_m2, . ~ . - female) else f_m2
  m1_sub <- polr(x1_sub, data = sub, Hess = TRUE, method = "logistic")
  m2_sub <- glm(x2_sub, data = sub, family = binomial())
  X2_sub <- model.matrix(x2_sub, data = sub)
  f2_sub <- firth_logit(X2_sub, sub$diy)
  sk_idx <- match("tech_skill", colnames(X2_sub))
  b1s <- coef(summary(m1_sub)); b2s <- coef(summary(m2_sub))
  p_rep <- 2 * pnorm(-abs(b1s["rep_imp", "t value"]))
  p_pr  <- 2 * pnorm(-abs(b1s["price_sens", "t value"]))
  p_sk  <- b2s["tech_skill", "Pr(>|z|)"]
  p_fsk <- f2_sub$p[sk_idx]
  data.frame(
    Subgroup = group,
    N_DIY = sprintf("%d (%d)", nrow(sub), sum(sub$diy)),
    M1_rep_imp = sprintf("%.3f (%.3f; %s)", coef(m1_sub)["rep_imp"], b1s["rep_imp", "Std. Error"], ifelse(p_rep < 0.001, "<0.001", sprintf("%.3f", p_rep))),
    M1_price_sens = sprintf("%.3f (%.3f; %.3f)", coef(m1_sub)["price_sens"], b1s["price_sens", "Std. Error"], p_pr),
    M2_tech_skill_OR = sprintf("%.2f (%s)", exp(coef(m2_sub)["tech_skill"]), ifelse(p_sk < 0.001, "<0.001", sprintf("%.3f", p_sk))),
    M2_tech_skill_Firth_OR = sprintf("%.2f (%s)", exp(f2_sub$beta[sk_idx]), ifelse(p_fsk < 0.001, "<0.001", sprintf("%.3f", p_fsk))),
    stringsAsFactors = FALSE
  )
})
write.csv(do.call(rbind, b3_rows), file.path(out_dir, "tableB3_split_sample_subgroups.csv"), row.names = FALSE)

# Table B4: Brant (1990) test of proportional odds
# Note: brant::brant() v0.3-0 omits the transpose when filling the lower-triangle
# covariance blocks varBeta[l, m] = varBeta[m, l], producing a slightly asymmetric
# covariance matrix and an erroneous omnibus chi2 (34.16 vs exact 33.34). We therefore
# compute the exact symmetric Brant (1990) Wald statistic directly.
X_brant <- model.matrix(f_aft, data = d)
k_brant <- ncol(X_brant) - 1
thresholds <- sort(unique(d$wtp_num))[-length(unique(d$wtp_num))]
M_brant <- length(thresholds)
fits <- lapply(thresholds, function(j) glm(I(wtp_num > j) ~ X_brant - 1, data = d, family = binomial()))
betas <- lapply(fits, function(f) coef(f)[-1])
probs <- lapply(fits, fitted)
inv_info <- lapply(seq_len(M_brant), function(m) {
  p <- probs[[m]]; solve(crossprod(X_brant, X_brant * as.numeric(p * (1 - p))))
})
Sigma <- matrix(0, M_brant * k_brant, M_brant * k_brant)
for (m in seq_len(M_brant)) for (ell in m:M_brant) {
  cross <- crossprod(X_brant, X_brant * as.numeric(probs[[ell]] * (1 - probs[[m]])))
  block <- (inv_info[[m]] %*% cross %*% inv_info[[ell]])[-1, -1, drop = FALSE]
  r <- ((m - 1) * k_brant + 1):(m * k_brant)
  c <- ((ell - 1) * k_brant + 1):(ell * k_brant)
  Sigma[r, c] <- block
  if (ell != m) Sigma[c, r] <- t(block)
}
beta_vec <- unlist(betas)
D <- matrix(0, (M_brant - 1) * k_brant, M_brant * k_brant)
for (i in seq_len(M_brant - 1)) {
  r <- ((i - 1) * k_brant + 1):(i * k_brant)
  D[r, 1:k_brant] <- diag(k_brant)
  D[r, (i * k_brant + 1):((i + 1) * k_brant)] <- -diag(k_brant)
}
diff <- as.numeric(D %*% beta_vec)
V <- D %*% Sigma %*% t(D)
chi2_global <- as.numeric(t(diff) %*% solve(V) %*% diff)
rows <- lapply(seq_len(k_brant), function(j) {
  idx <- seq(j, length(diff), by = k_brant)
  chi <- as.numeric(t(diff[idx]) %*% solve(V[idx, idx, drop = FALSE]) %*% diff[idx])
  data.frame(Regressor = unname(LABELS[colnames(X_brant)[j + 1]]), chi2_df3 = round(chi, 2),
             p = round(pchisq(chi, M_brant - 1, lower.tail = FALSE), 3), stringsAsFactors = FALSE)
})
rows[[length(rows) + 1]] <- data.frame(
  Regressor = sprintf("Global (df = %d)", (M_brant - 1) * k_brant),
  chi2_df3 = round(chi2_global, 1),
  p = round(pchisq(chi2_global, (M_brant - 1) * k_brant, lower.tail = FALSE), 3),
  stringsAsFactors = FALSE
)
bt_df <- do.call(rbind, rows)
write.csv(bt_df, file.path(out_dir, "tableB4_brant_test.csv"), row.names = FALSE)

# Table B5: Occupation controls
d$occ_student    <- as.integer(d$occ == "Studente")
d$occ_retired    <- as.integer(d$occ == "Pensionato")
d$occ_self       <- as.integer(d$occ == "Libero professionista / Imprenditore")
d$occ_unemployed <- as.integer(d$occ == "Disoccupato / In cerca di occupazione")
m1_occ <- polr(update(f_m1, . ~ . + occ_student + occ_retired + occ_self + occ_unemployed),
               data = d, Hess = TRUE, method = "logistic")
occ_ct <- coef(summary(m1_occ))
occ_p <- 2 * pnorm(-abs(occ_ct[names(coef(m1_occ)), "t value"]))
occ_lbls <- c(LABELS, occ_student = "Student", occ_retired = "Retired",
              occ_self = "Self-employed", occ_unemployed = "Unemployed")
write.csv(data.frame(
  Regressor = unname(occ_lbls[names(coef(m1_occ))]),
  b  = round(unname(coef(m1_occ)), 3),
  SE = round(occ_ct[names(coef(m1_occ)), "Std. Error"], 3),
  p  = ifelse(occ_p < 0.001, "<0.001", sprintf("%.3f", occ_p)),
  stringsAsFactors = FALSE
), file.path(out_dir, "tableB5_occupation_controls.csv"), row.names = FALSE)

# Table B6: Correlations and VIF
m1_x <- model.matrix(delete.response(terms(f_m1)), data = d)[, -1, drop = FALSE]
corr_rows <- list()
for (method in c("pearson", "spearman")) {
  cm <- cor(m1_x, method = method)
  for (i in seq_len(ncol(cm))) for (j in seq_len(ncol(cm))) {
    corr_rows[[length(corr_rows) + 1]] <- data.frame(
      Statistic = method, Variable = colnames(cm)[i], Other = colnames(cm)[j], Value = cm[i, j]
    )
  }
}
vif_values <- diag(solve(cor(m1_x)))
for (v in names(vif_values)) {
  corr_rows[[length(corr_rows) + 1]] <- data.frame(Statistic = "VIF", Variable = v, Other = "", Value = vif_values[v])
}
write.csv(do.call(rbind, corr_rows), file.path(out_dir, "tableB6_correlations_vif.csv"), row.names = FALSE)

# Table B7: Nested Model 1 (passing explicitly through Table 3 baseline as Spec 4)
spec_formulas <- list(
  "Spec 1" = wtp_ord ~ eco_belief + age_class + female,
  "Spec 2" = wtp_ord ~ eco_belief + age_class + female + price_sens + tech_skill,
  "Spec 3" = wtp_ord ~ eco_belief + age_class + female + price_sens + tech_skill + obs_belief + dur_imp,
  "Spec 4" = wtp_ord ~ eco_belief + age_class + female + price_sens + tech_skill + obs_belief + dur_imp + rep_imp + score_imp,
  "Spec 5" = wtp_ord ~ eco_belief + age_class + female + price_sens + tech_skill + obs_belief + dur_imp + rep_imp + score_imp + occ_student + occ_retired + occ_self + occ_unemployed
)
nested_models <- lapply(spec_formulas, function(f) polr(f, data = d, Hess = TRUE, method = "logistic"))
nested_rows <- list()
prev_ll <- prev_k <- NULL
for (i in seq_along(nested_models)) {
  model <- nested_models[[i]]
  ll <- as.numeric(logLik(model)); k <- length(coef(model))
  coef_tab <- coef(summary(model))
  for (term in names(coef(model))) {
    lr <- if (term == "eco_belief" && i > 1) 2 * (ll - prev_ll) else NA_real_
    lr_df <- if (term == "eco_belief" && i > 1) k - prev_k else NA_real_
    nested_rows[[length(nested_rows) + 1]] <- data.frame(
      Specification = names(nested_models)[i], Regressor = term,
      Coefficient = coef(model)[term], SE = coef_tab[term, "Std. Error"],
      p_value = 2 * pnorm(-abs(coef_tab[term, "t value"])), LogLik = ll,
      LR_vs_previous = lr, LR_df = lr_df,
      LR_p = if (is.na(lr)) NA_real_ else pchisq(lr, lr_df, lower.tail = FALSE), N = nrow(d)
    )
  }
  prev_ll <- ll; prev_k <- k
}
write.csv(do.call(rbind, nested_rows), file.path(out_dir, "tableB7_nested_model1.csv"), row.names = FALSE)

# Table B8: Three-state DIY + Stage 2 Firth
d$diy_state <- factor(ifelse(d$diy == 0, "Never attempted",
                      ifelse(d$diy_succ == 1, "Attempted successfully", "Attempted unsuccessfully")),
                      levels = c("Never attempted", "Attempted unsuccessfully", "Attempted successfully"))
stage1 <- m2
d_att <- d[d$diy == 1, , drop = FALSE]
stage2 <- glm(diy_succ ~ tech_skill + it_sector + age_class + obs_belief + rep_underst +
                score_imp + price_sens + female, data = d_att, family = binomial())
X2_s2 <- model.matrix(~ tech_skill + it_sector + age_class + obs_belief + rep_underst +
                        score_imp + price_sens + female, data = d_att)
stage2_firth <- firth_logit(X2_s2, d_att$diy_succ)
mnl3 <- multinom(diy_state ~ tech_skill + it_sector + age_class + obs_belief + rep_underst +
                   score_imp + price_sens + female, data = d, trace = FALSE)

diy_rows <- list()
for (mod_label in c("Stage 1: attempted vs never", "Stage 2 (MLE): succeeded vs unsuccessful, attempted only")) {
  mod <- if (startsWith(mod_label, "Stage 1")) stage1 else stage2
  ct <- coef(summary(mod))
  for (term in names(coef(mod))) diy_rows[[length(diy_rows) + 1]] <- data.frame(
    Model = mod_label, Outcome_vs_reference = "binary",
    Regressor = if (term == "(Intercept)") "const" else term,
    Coefficient = coef(mod)[term], SE = ct[term, "Std. Error"],
    p_value = ct[term, "Pr(>|z|)"], N = nobs(mod), LogLik = as.numeric(logLik(mod)),
    stringsAsFactors = FALSE
  )
}
for (j in seq_len(ncol(X2_s2))) {
  term <- colnames(X2_s2)[j]
  diy_rows[[length(diy_rows) + 1]] <- data.frame(
    Model = "Stage 2 (Firth): succeeded vs unsuccessful, attempted only",
    Outcome_vs_reference = "binary",
    Regressor = if (term == "(Intercept)") "const" else term,
    Coefficient = stage2_firth$beta[j], SE = stage2_firth$se[j],
    p_value = stage2_firth$p[j], N = nrow(d_att), LogLik = stage2_firth$penalized_ll,
    stringsAsFactors = FALSE
  )
}
mnl_sum <- summary(mnl3)
for (i in seq_len(nrow(mnl_sum$coefficients))) for (term in colnames(mnl_sum$coefficients)) {
  z <- mnl_sum$coefficients[i, term] / mnl_sum$standard.errors[i, term]
  diy_rows[[length(diy_rows) + 1]] <- data.frame(
    Model = "Multinomial logit", Outcome_vs_reference = paste0(levels(d$diy_state)[i + 1], " vs never"),
    Regressor = if (term == "(Intercept)") "const" else term,
    Coefficient = mnl_sum$coefficients[i, term], SE = mnl_sum$standard.errors[i, term],
    p_value = 2 * pnorm(-abs(z)), N = nrow(d), LogLik = as.numeric(logLik(mnl3)),
    stringsAsFactors = FALSE
  )
}
write.csv(do.call(rbind, diy_rows), file.path(out_dir, "tableB8_diy_three_state.csv"), row.names = FALSE)

# Table B9: Full descriptive statistics (renamed from table2_descriptive_stats.csv)
descriptive_data <- data.frame(
  wtp_class = d$wtp_num, diy = d$diy, diy_succ = d$diy_succ,
  diy_state = as.integer(d$diy_state) - 1L, repair_wtp = d$repair_wtp,
  female = d$female, binary_gender = as.integer(d$binary_gender),
  it_sector = d$it_sector, age_class = d$age_class,
  dur_imp = d$dur_imp, rep_imp = d$rep_imp, price_sens = d$price_sens,
  tech_skill = d$tech_skill, obs_belief = d$obs_belief, eco_belief = d$eco_belief,
  score_imp = d$score_imp, rep_underst = d$rep_underst,
  cost_barrier = d$cost_barrier, lifespan_4plus = d$lifespan_4plus,
  occ_student = d$occ_student, occ_retired = d$occ_retired,
  occ_self = d$occ_self, occ_unemployed = d$occ_unemployed,
  age_35_54 = as.integer(d$age_band == "35-54"),
  age_55plus = as.integer(d$age_band == "55+"),
  cohort_25_34 = as.integer(d$age_raw == "25 - 34 anni"),
  cohort_35_44 = as.integer(d$age_raw == "35 - 44 anni"),
  cohort_45_54 = as.integer(d$age_raw == "45 - 54 anni"),
  cohort_55_64 = as.integer(d$age_raw == "55 - 64 anni"),
  cohort_65plus = as.integer(d$age_raw == "65 anni o più"),
  wtp_class_0 = as.integer(d$wtp_num == 0), wtp_class_1 = as.integer(d$wtp_num == 1),
  wtp_class_2 = as.integer(d$wtp_num == 2), wtp_class_3 = as.integer(d$wtp_num == 3),
  wtp_class_4 = as.integer(d$wtp_num == 4),
  diy_never = as.integer(d$diy_state == "Never attempted"),
  diy_unsuccessful = as.integer(d$diy_state == "Attempted unsuccessfully"),
  diy_successful = as.integer(d$diy_state == "Attempted successfully"),
  gender_nonbinary_undisclosed = as.integer(!d$binary_gender),
  perf_imp = d$perf_imp,
  orig_parts_imp = d$orig_parts_imp,
  parts_barrier_belief = d$parts_barrier_belief,
  battery_health_belief = d$battery_health_belief,
  repair_warranty_val = d$repair_warranty_val,
  info_est_cost = d$info_est_cost,
  info_orig_parts = d$info_orig_parts,
  info_repair_time = d$info_repair_time,
  info_rem_life = d$info_rem_life,
  info_new_device = d$info_new_device
)
desc_rows <- lapply(names(descriptive_data), function(v) {
  x <- as.numeric(descriptive_data[[v]])
  is_binary <- length(unique(x[!is.na(x)])) <= 2 && all(unique(x[!is.na(x)]) %in% c(0, 1))
  data.frame(Variable = v, N = sum(!is.na(x)), Mean = mean(x), SD = sd(x),
             Median = median(x), Min = min(x), Max = max(x),
             Proportion_1 = if (is_binary) mean(x) else NA_real_,
             stringsAsFactors = FALSE)
})
write.csv(do.call(rbind, desc_rows), file.path(out_dir, "tableB9_descriptive_stats.csv"), row.names = FALSE)

# Table B11: Linearity tests for age and all six 5-point Likert regressors
d$age_band_f <- relevel(factor(d$age_band), ref = "18-34")
d$age_cohort <- relevel(factor(d$age_raw), ref = "18 - 24 anni")
m1_ageband <- polr(update(f_m1, . ~ . - age_class + age_band_f), data = d, Hess = TRUE, method = "logistic")
m1_cohort  <- polr(update(f_m1, . ~ . - age_class + age_cohort), data = d, Hess = TRUE, method = "logistic")
lr_age <- 2 * (as.numeric(logLik(m1_cohort)) - as.numeric(logLik(m1)))
ll_base <- as.numeric(logLik(m1))
par_base <- length(coef(m1)) + length(m1$zeta)

b11_rows <- list(
  data.frame(Specification = "Linear baseline (Table 3)", LogLik = round(ll_base, 3),
             Parameters = par_base, LR_vs_linear = NA_real_, df = NA_integer_, p_value = NA_real_, stringsAsFactors = FALSE),
  data.frame(Specification = "Categorical age bands (18-34, 35-54, 55+)", LogLik = round(as.numeric(logLik(m1_ageband)), 3),
             Parameters = length(coef(m1_ageband)) + length(m1_ageband$zeta), LR_vs_linear = NA_real_, df = NA_integer_, p_value = NA_real_, stringsAsFactors = FALSE),
  data.frame(Specification = "Full age-cohort dummies (6 bands)", LogLik = round(as.numeric(logLik(m1_cohort)), 3),
             Parameters = length(coef(m1_cohort)) + length(m1_cohort$zeta), LR_vs_linear = round(lr_age, 3), df = 4L,
             p_value = round(pchisq(lr_age, 4, lower.tail = FALSE), 3), stringsAsFactors = FALSE)
)
for (col in LIKERT_M1_COLS) {
  d_tmp <- d
  d_tmp[[paste0(col, "_f")]] <- factor(d[[col]], levels = 1:5)
  other_terms <- setdiff(X1_COLS, col)
  f_c <- as.formula(paste("wtp_ord ~", paste(c(other_terms, paste0(col, "_f")), collapse = " + ")))
  mod_c <- polr(f_c, data = d_tmp, Hess = TRUE, method = "logistic")
  ll_c <- as.numeric(logLik(mod_c))
  par_c <- length(coef(mod_c)) + length(mod_c$zeta)
  lr_c <- 2 * (ll_c - ll_base)
  df_c <- par_c - par_base
  b11_rows[[length(b11_rows) + 1]] <- data.frame(
    Specification = paste0("Categorical ", tolower(unname(LABELS[col])), " (4 dummies)"),
    LogLik = round(ll_c, 3), Parameters = par_c,
    LR_vs_linear = round(lr_c, 3), df = as.integer(df_c),
    p_value = round(pchisq(lr_c, df_c, lower.tail = FALSE), 3),
    stringsAsFactors = FALSE
  )
}
d_joint <- d
for (col in LIKERT_M1_COLS) d_joint[[paste0(col, "_f")]] <- factor(d[[col]], levels = 1:5)
f_joint <- as.formula(paste("wtp_ord ~", paste(c(setdiff(X1_COLS, LIKERT_M1_COLS), paste0(LIKERT_M1_COLS, "_f")), collapse = " + ")))
m1_joint <- polr(f_joint, data = d_joint, Hess = TRUE, method = "logistic", control = list(maxit = 5000))
ll_j <- as.numeric(logLik(m1_joint))
par_j <- length(coef(m1_joint)) + length(m1_joint$zeta)
lr_j <- 2 * (ll_j - ll_base)
df_j <- par_j - par_base
b11_rows[[length(b11_rows) + 1]] <- data.frame(
  Specification = "All six 5-point Likert covariates categorical (joint)",
  LogLik = round(ll_j, 3), Parameters = par_j,
  LR_vs_linear = round(lr_j, 3), df = as.integer(df_j),
  p_value = round(pchisq(lr_j, df_j, lower.tail = FALSE), 3),
  stringsAsFactors = FALSE
)
write.csv(do.call(rbind, b11_rows), file.path(out_dir, "tableB11_linearity_tests.csv"), row.names = FALSE)

# Table B14: Binary-gender sensitivity (N = 203; renamed from tableB9_gender_sensitivity.csv)
db <- d[d$binary_gender, , drop = FALSE]
m1_binary <- polr(f_m1, data = db, Hess = TRUE, method = "logistic")
m2_binary <- glm(f_m2, data = db, family = binomial())
fit_weib_binary <- survreg(update(f_aft, make_surv(wtp_num, "rc75") ~ .), data = db, dist = "weibull")
db_pos <- db[db$wtp_num > 0, , drop = FALSE]
fit_amt_binary <- survreg(update(f_aft, make_surv(wtp_num, "rc75") ~ .), data = db_pos, dist = "weibull")
X_bin <- model.matrix(f_aft, data = db)
sp_binary <- fit_spike_aft(X_bin, db$wtp_num, "rc75", dist = "weibull",
                           init_amt_params = c(coef(fit_amt_binary), log(fit_amt_binary$scale)), compute_se = TRUE)
m_part_binary <- glm(update(f_aft, wtp_pos ~ .), data = transform(db, wtp_pos = as.integer(wtp_num > 0)), family = binomial())

binary_rows <- list()
for (model_label in c("Model 1 ordinal logit", "Model 2 DIY logit")) {
  full_mod <- if (model_label == "Model 1 ordinal logit") m1 else m2
  binary_mod <- if (model_label == "Model 1 ordinal logit") m1_binary else m2_binary
  terms_to_compare <- if (model_label == "Model 1 ordinal logit") X1_COLS else X2_COLS
  for (term in terms_to_compare) {
    fp <- if (model_label == "Model 1 ordinal logit") 2 * pnorm(-abs(coef(summary(full_mod))[term, "t value"])) else coef(summary(full_mod))[term, "Pr(>|z|)"]
    bp <- if (model_label == "Model 1 ordinal logit") 2 * pnorm(-abs(coef(summary(binary_mod))[term, "t value"])) else coef(summary(binary_mod))[term, "Pr(>|z|)"]
    binary_rows[[length(binary_rows) + 1]] <- data.frame(
      Specification = model_label, Regressor = term, N_full = N, N_binary_gender = nrow(db),
      Full_sample_coefficient = coef(full_mod)[term], Binary_gender_coefficient = coef(binary_mod)[term],
      Full_sample_p = fp, Binary_gender_p = bp, stringsAsFactors = FALSE
    )
  }
}
for (model_label in c("Table 4 one-part Weibull", "Table 4 spike/hurdle", "Table 4 two-part participation", "Table 4 two-part amount, positive")) {
  if (model_label == "Table 4 one-part Weibull") { full_b <- coef(fit_weib); bin_b <- coef(fit_weib_binary); full_p <- summary(fit_weib)$table[, "p"]; bin_p <- summary(fit_weib_binary)$table[, "p"] }
  else if (model_label == "Table 4 spike/hurdle") { full_b <- sp$beta; bin_b <- sp_binary$beta; names(full_b) <- names(bin_b) <- c("(Intercept)", X1_COLS); full_p <- 2 * pnorm(-abs(full_b / sp$se_beta)); bin_p <- 2 * pnorm(-abs(bin_b / sp_binary$se_beta)) }
  else if (model_label == "Table 4 two-part participation") { full_b <- coef(m_part); bin_b <- coef(m_part_binary); full_p <- coef(summary(m_part))[, "Pr(>|z|)"]; bin_p <- coef(summary(m_part_binary))[, "Pr(>|z|)"] }
  else { full_b <- coef(fit_amt); bin_b <- coef(fit_amt_binary); full_p <- summary(fit_amt)$table[, "p"]; bin_p <- summary(fit_amt_binary)$table[, "p"] }
  for (term in c("rep_imp", "female")) {
    binary_rows[[length(binary_rows) + 1]] <- data.frame(
      Specification = model_label, Regressor = term, N_full = N, N_binary_gender = nrow(db),
      Full_sample_coefficient = full_b[term], Binary_gender_coefficient = bin_b[term],
      Full_sample_p = full_p[term], Binary_gender_p = bin_p[term], stringsAsFactors = FALSE
    )
  }
}
write.csv(do.call(rbind, binary_rows), file.path(out_dir, "tableB14_gender_sensitivity.csv"), row.names = FALSE)

# ------------------------------------------------------------------------------
# Table B15: Ex-post repair WTP (Item 2) cross-check against Item 1
# ------------------------------------------------------------------------------
sp12 <- suppressWarnings(cor.test(d$wtp_num, d$repair_wtp_class, method = "spearman"))
rep_lb <- ifelse(d$repair_wtp_class <= 1, 0, ifelse(d$repair_wtp_class == 2, 50,
          ifelse(d$repair_wtp_class == 3, 100, 150)))
rep_tb <- turnbull_lower_bound(rep_lb)

f_rep <- repair_wtp_ord ~ price_sens + rep_imp + dur_imp + obs_belief + eco_belief +
  tech_skill + score_imp + age_class + female
m_rep <- polr(f_rep, data = d, Hess = TRUE, method = "logistic")
m_rep_null <- polr(repair_wtp_ord ~ 1, data = d, Hess = TRUE, method = "logistic")
ct_rep <- coef(summary(m_rep))
p_rep_all <- 2 * pnorm(abs(ct_rep[X1_COLS, "t value"]), lower.tail = FALSE)
lr_rep <- 2 * (as.numeric(logLik(m_rep)) - as.numeric(logLik(m_rep_null)))
p_lr_rep <- pchisq(lr_rep, length(X1_COLS), lower.tail = FALSE)
pr2_rep <- 1 - as.numeric(logLik(m_rep)) / as.numeric(logLik(m_rep_null))

b15_rows <- lapply(X1_COLS, function(term) {
  b <- coef(m_rep)[term]; se <- ct_rep[term, "Std. Error"]; p <- p_rep_all[term]
  data.frame(Section = "Ordinal logit (Item 2)", Item_or_Regressor = unname(LABELS[term]),
             Estimate = round(b, 3), SE = round(se, 3), p_value = round(p, 3),
             Sig = pstars(p), OR_or_Note = sprintf("%.2f", exp(b)), stringsAsFactors = FALSE)
})
b15_rows <- c(b15_rows, list(
  data.frame(Section = "Model summary", Item_or_Regressor = "Log-likelihood", Estimate = round(as.numeric(logLik(m_rep)), 3), SE = NA_real_, p_value = NA_real_, Sig = "", OR_or_Note = sprintf("N = %d", N), stringsAsFactors = FALSE),
  data.frame(Section = "Model summary", Item_or_Regressor = "LR chi2(9)", Estimate = round(lr_rep, 2), SE = NA_real_, p_value = round(p_lr_rep, 4), Sig = pstars(p_lr_rep), OR_or_Note = sprintf("pseudo-R2 = %.3f", pr2_rep), stringsAsFactors = FALSE),
  data.frame(Section = "Cross-check", Item_or_Regressor = "Spearman rho (Item 1 vs Item 2)", Estimate = round(as.numeric(sp12$estimate), 3), SE = NA_real_, p_value = round(sp12$p.value, 4), Sig = pstars(sp12$p.value), OR_or_Note = "5-band rank correlation", stringsAsFactors = FALSE),
  data.frame(Section = "Cross-check", Item_or_Regressor = "Turnbull lower-bound mean (EUR)", Estimate = round(rep_tb["mean"], 2), SE = round(rep_tb["se"], 2), p_value = NA_real_, Sig = "", OR_or_Note = "Contiguous L=(0,0,50,100,150)", stringsAsFactors = FALSE),
  data.frame(Section = "Cross-check", Item_or_Regressor = "Category-coded mean (EUR)", Estimate = round(mean(d$repair_wtp), 2), SE = round(sd(d$repair_wtp) / sqrt(N), 2), p_value = NA_real_, Sig = "", OR_or_Note = "Top-coded at EUR 200; median EUR 100", stringsAsFactors = FALSE)
))
write.csv(do.call(rbind, b15_rows), file.path(out_dir, "tableB15_expost_repair_wtp.csv"), row.names = FALSE)

# Sample-boundary check (N = 213)
d213 <- load_and_recode(data_path, adult_only = FALSE)
m1_213 <- polr(f_m1, data = d213, Hess = TRUE, method = "logistic")
m2_213 <- glm(f_m2, data = d213, family = binomial())
fw_213 <- survreg(update(f_aft, make_surv(wtp_num, "rc75") ~ .), data = d213, dist = "weibull")
cat(sprintf("[Sensitivity N=213] M1 rep_imp=%.3f, price_sens=%.3f, age=%.3f | M2 skill OR=%.2f | WTP=EUR %.1f\n",
            coef(m1_213)["rep_imp"], coef(m1_213)["price_sens"], coef(m1_213)["age_class"],
            exp(coef(m2_213)["tech_skill"]), weib_mean_individual(fw_213, d213)))

cat(sprintf("[Software versions] %s\n", R.version.string))
for (pkg in c("MASS", "survival", "pROC", "nnet", "survey", "sandwich", "lmtest")) {
  if (requireNamespace(pkg, quietly = TRUE)) {
    cat(sprintf("  %s=%s\n", pkg, as.character(packageVersion(pkg))))
  }
}
cat("  Firth logit is implemented directly in this script.\n")
cat("\nR replication completed cleanly.\n")
