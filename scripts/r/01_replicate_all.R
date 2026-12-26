#!/usr/bin/env Rscript
# ==============================================================================
# Replication Script (R)
# ==============================================================================
# Paper: "The Economics of Repairability: Aftermarket Monopoly, Credence
#         Attributes, and Consumer Willingness to Pay in Electronics Markets"
#
# Reproduces all tables, diagnostics, and robustness analyses on the adult
# analytic sample (N = 206, excluding 7 respondents aged under 18) plus the
# full-sample boundary check (N = 213) reported in Section 4.4.1.
#
# Required packages:
#   MASS, survival, brant, boot, pROC, nnet, survey, sandwich, lmtest
#
# Usage (from repository root):
#   Rscript scripts/r/01_replicate_all.R
# ==============================================================================

suppressPackageStartupMessages({
  library(MASS)
  library(survival)
  library(boot)
  library(pROC)
  library(nnet)
  library(survey)
  library(sandwich)
  library(lmtest)
})
has_brant <- requireNamespace("brant", quietly = TRUE)

set.seed(42)

data_path <- file.path("data", "raw", "survey_responses_anonymized.csv")
out_dir   <- file.path("output", "tables_r")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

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
  rep_wtp_map <- c(
    "Non riparerei, lo sostituirei." = 0,
    "Fino a €50 (10% del costo iniziale)" = 50,
    "Fino a €100 (20% del costo iniziale)" = 100,
    "Fino a €150 (30% del costo iniziale)" = 150,
    "Fino a €200 o più (40%+ del costo iniziale)" = 200
  )

  d <- data.frame(
    age_raw       = raw$age_group,
    age_class     = as.numeric(factor(raw$age_group, levels = age_levels)),
    gender        = raw$gender,
    female        = as.integer(raw$gender == "Donna"),
    binary_gender = raw$gender %in% c("Donna", "Uomo"),
    premium_raw   = raw$premium_wtp_raw,
    repair_wtp_raw = raw$repair_wtp_raw,
    occ           = raw$occupation,
    it_sector     = as.integer(raw$it_sector_raw == "Sì"),
    first_react   = raw$first_reaction,
    dur_imp       = as.numeric(factor(raw$durability_imp_raw, levels = imp_levels)),
    rep_imp       = as.numeric(factor(raw$repairability_imp_raw, levels = imp_levels)),
    price_sens    = as.numeric(factor(raw$price_sens_raw, levels = imp_levels)),
    diy           = as.integer(startsWith(raw$diy_attempt_raw, "Sì")),
    diy_succ      = as.integer(raw$diy_attempt_raw == "Sì, con successo."),
    tech_skill    = as.numeric(raw$tech_skill),
    repair_wtp    = unname(rep_wtp_map[raw$repair_wtp_raw]),
    wtp_num       = as.integer(factor(raw$premium_wtp_raw, levels = prem_levels)) - 1L,
    lifespan_4p   = as.integer(raw$expected_lifespan_raw %in% c("4 anni", "5 anni o più")),
    obs_belief    = as.numeric(factor(raw$obsolescence_belief_raw, levels = agr_levels)),
    eco_belief    = as.numeric(factor(raw$ecological_belief_raw, levels = agr_levels)),
    cost_barrier  = as.integer(raw$primary_obstacle_raw ==
                      "Il costo della riparazione è troppo vicino al prezzo del nuovo."),
    score_imp     = as.numeric(raw$repair_score_imp),
    rep_underst   = as.numeric(raw$repair_eval_capacity),
    stringsAsFactors = FALSE
  )
  d$wtp_ord <- factor(d$wtp_num, levels = 0:4, ordered = TRUE)
  d$age_band <- ifelse(
    d$age_raw %in% c("Meno di 18 anni", "18 - 24 anni", "25 - 34 anni"), "18-34",
    ifelse(d$age_raw %in% c("35 - 44 anni", "45 - 54 anni"), "35-54", "55+")
  )
  rownames(d) <- NULL
  return(d)
}

d <- load_and_recode(data_path, adult_only = TRUE)
N <- nrow(d)
cat(sprintf("=== Adult Analytic Sample: N = %d ===\n", N))
cat(sprintf("Gender coding: female=1 for women, 0 for men/non-binary/undisclosed; %d non-binary/undisclosed adults, binary-gender sensitivity N=%d\n",
            sum(!d$binary_gender), sum(d$binary_gender)))
cat("[Payment card] Premium-class counts (adult sample):\n")
print(table(d$premium_raw))
cat("[Repair WTP coding] Category counts (adult sample):\n")
print(table(d$repair_wtp_raw))
cat(sprintf("[Repair WTP coding] Assigned category values yield mean EUR %.1f and median EUR %.0f; 73.3%% map to a category code >=EUR 100 and 19.9%% to a code >EUR 100. These are not acceptance shares: the source band says 'up to EUR 100', and the mean is category-coded (top-coded at EUR 200), not an estimated censored-mean likelihood.\n",
            mean(d$repair_wtp), median(d$repair_wtp)))

# ------------------------------------------------------------------------------
# 2. Table 1 & Section 4.1 Descriptives
# ------------------------------------------------------------------------------
cat(sprintf("Female: %.1f%% | Age 18-34: %.1f%% | 35-54: %.1f%% | 55+: %.1f%%\n",
            100 * mean(d$gender == "Donna"),
            100 * mean(d$age_band == "18-34"),
            100 * mean(d$age_band == "35-54"),
            100 * mean(d$age_band == "55+")))
cat(sprintf("Cost barrier: %.1f%% | Repair WTP mean: EUR %.1f (median %.0f)\n",
            100 * mean(d$cost_barrier), mean(d$repair_wtp), median(d$repair_wtp)))
sp_test <- suppressWarnings(cor.test(d$rep_underst, d$score_imp, method = "spearman"))
cat(sprintf("Info paradox: low cap=%.1f%%, high score=%.1f%%, both=%.1f%%, Spearman rho=%.3f (p=%.4f)\n",
            100 * mean(d$rep_underst <= 2), 100 * mean(d$score_imp >= 4),
            100 * mean(d$rep_underst <= 2 & d$score_imp >= 4),
            sp_test$estimate, sp_test$p.value))

# ------------------------------------------------------------------------------
# 3. Table 3: Model 1 — Proportional-Odds Ordinal Logit + Ordered Probit + AME
# ------------------------------------------------------------------------------
f_m1 <- wtp_ord ~ price_sens + rep_imp + dur_imp + obs_belief + eco_belief +
tech_skill + score_imp + age_class + female

m1 <- polr(f_m1, data = d, Hess = TRUE, method = "logistic")
m1_null <- polr(wtp_ord ~ 1, data = d, Hess = TRUE, method = "logistic")
m1_probit <- polr(f_m1, data = d, Hess = TRUE, method = "probit")

ct1 <- coef(summary(m1))
p1 <- 2 * pnorm(abs(ct1[, "t value"]), lower.tail = FALSE)
b1 <- coef(m1)
# AME on P(premium > EUR 50) = P(Y >= 3) = plogis(eta - zeta[3])
eta1 <- as.numeric(model.matrix(m1)[, -1] %*% b1)
z3 <- m1$zeta[3]
p_gt50 <- plogis(eta1 - z3)
dF1 <- p_gt50 * (1 - p_gt50)
ame1 <- sapply(b1, function(bj) mean(dF1 * bj))

tab3 <- data.frame(
  Regressor = names(b1),
  Coeff     = round(b1, 3),
  SE        = round(ct1[names(b1), "Std. Error"], 3),
  p         = round(p1[names(b1)], 3),
  OR        = round(exp(b1), 2),
  AME_gt50  = round(ame1, 3)
)
write.csv(tab3, file.path(out_dir, "table3_model1_ordinal_logit.csv"), row.names = FALSE)
cat(sprintf("\n[Table 3] LL = %.2f | LR chi2(%d) = %.2f | pseudo-R2 = %.3f\n",
            as.numeric(logLik(m1)),
            length(coef(m1)),
            2 * (as.numeric(logLik(m1)) - as.numeric(logLik(m1_null))),
            1 - as.numeric(logLik(m1)) / as.numeric(logLik(m1_null))))
print(tab3, row.names = FALSE)

m1_inter <- polr(update(f_m1, . ~ . + female:rep_imp), data = d, Hess = TRUE, method = "logistic")
int_name <- grep("female.*rep_imp|rep_imp.*female", names(coef(m1_inter)), value = TRUE)
int_wald <- (coef(m1_inter)[int_name] / sqrt(vcov(m1_inter)[int_name, int_name]))^2
int_lr <- 2 * (as.numeric(logLik(m1_inter)) - as.numeric(logLik(m1)))
int_tests <- data.frame(
  Test = c("Wald", "Likelihood-ratio"),
  Statistic = c(int_wald, int_lr),
  df = c(1, 1),
  p_value = c(pchisq(int_wald, 1, lower.tail = FALSE), pchisq(int_lr, 1, lower.tail = FALSE))
)
write.csv(int_tests, file.path(out_dir, "tableB10_gender_interaction.csv"), row.names = FALSE)
cat(sprintf("[Model 1 gender interaction] female x rep_imp = %.3f (Wald p=%.3f); LR chi2(1)=%.3f (p=%.3f)\n",
            coef(m1_inter)[int_name], int_tests$p_value[1], int_lr, int_tests$p_value[2]))

# ------------------------------------------------------------------------------
# 4. Table 4: Interval-Censored AFT Weibull, Kriström Spike, and Two-Part Models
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

fit_weib <- survreg(update(f_aft, make_surv(wtp_num, "rc75") ~ .), data = d, dist = "weibull")
fit_exp  <- survreg(update(f_aft, make_surv(wtp_num, "rc75") ~ .), data = d, dist = "exponential")
fit_ln   <- survreg(update(f_aft, make_surv(wtp_num, "rc75") ~ .), data = d, dist = "lognormal")

weib_mean_individual <- function(fit, dat, weights = rep(1, nrow(dat))) {
  lp <- as.numeric(predict(fit, newdata = dat, type = "lp"))
  weighted.mean(exp(lp) * gamma(1 + fit$scale), weights)
}

weib_mean_at_xbar <- function(fit, dat) {
  lp <- as.numeric(predict(fit, newdata = dat, type = "lp"))
  exp(mean(lp)) * gamma(1 + fit$scale)
}

mean_weib <- weib_mean_individual(fit_weib, d)
old_mean_weib <- weib_mean_at_xbar(fit_weib, d)

# Two-part model (Participation logit + Positive-sample Weibull AFT)
d$wtp_pos <- as.integer(d$wtp_num > 0)
m_part <- glm(update(f_aft, wtp_pos ~ .), data = d, family = binomial())
d_pos  <- d[d$wtp_pos == 1, ]
fit_amt <- survreg(update(f_aft, make_surv(wtp_num, "rc75") ~ .), data = d_pos, dist = "weibull")
ll_2p <- as.numeric(logLik(m_part)) + as.numeric(logLik(fit_amt))

# Kriström (1997) single-index spike model via MLE (optim BFGS)
fit_spike <- function(dat, open_mode = "rc75", compute_se = TRUE) {
  X <- model.matrix(f_aft, data = dat)
  k <- ncol(X)
  y <- dat$wtp_num
  L <- ifelse(y <= 1, 0, ifelse(y == 2, 25, ifelse(y == 3, 50,
         switch(open_mode, rc75 = 75, rc100 = 100, rc125 = 125, rc150 = 150,
                b100_125 = 100, b100_150 = 100, gap100 = 100))))
  U <- ifelse(y <= 1, 25, ifelse(y == 2, 50, ifelse(y == 3,
       ifelse(open_mode == "gap100", 100, 75),
       switch(open_mode, rc75 = Inf, rc100 = Inf, rc125 = Inf, rc150 = Inf,
              b100_125 = 125, b100_150 = 150, gap100 = Inf))))
  is_zero <- (y == 0)

  w_cdf <- function(val, mu, sig) {
    out <- rep(0, length(val))
    out[is.infinite(val)] <- 1
    pos <- (val > 0) & is.finite(val)
    if (any(pos)) out[pos] <- 1 - exp(-exp(pmin(pmax((log(val[pos]) - mu[pos]) / sig, -50), 50)))
    out
  }

  # Implemented likelihood: for y_i=0, ell_i=log(1-p_i); for a positive
  # interval (L_i,U_i], ell_i=log(p_i)+log(F_W(U_i|mu_i,sigma)-F_W(L_i|mu_i,sigma)).
  # Here mu_i=x_i'beta and p_i=logit^{-1}(gamma0+lambda*x_{i,-0}'beta_{-0}), with
  # F_W(w)=1-exp{-exp[(log(w)-mu_i)/sigma]}, with F_W(0)=0 and F_W(infinity)=1.
  nll <- function(par) {
    beta <- par[1:k]
    sig  <- exp(par[k + 1])
    g0   <- par[k + 2]
    lam  <- par[k + 3]
    mu   <- as.numeric(X %*% beta)
    ppos <- plogis(g0 + lam * as.numeric(X[, -1, drop = FALSE] %*% beta[-1]))
    pamt <- pmax(w_cdf(U, mu, sig) - w_cdf(L, mu, sig), 1e-300)
    ll <- ifelse(is_zero, log(pmax(1 - ppos, 1e-300)), log(pmax(ppos, 1e-300)) + log(pamt))
    -sum(ll)
  }

  p0 <- c(coef(fit_amt), log(fit_amt$scale), -1.7, 3.5)
  opt <- optim(p0, nll, method = "BFGS", hessian = compute_se, control = list(reltol = 1e-12, maxit = 1000))
  se  <- if (compute_se) sqrt(diag(solve(opt$hessian))) else rep(NA_real_, length(opt$par))
  beta <- opt$par[1:k]; sig <- exp(opt$par[k + 1]); g0 <- opt$par[k + 2]; lam <- opt$par[k + 3]
  ppos <- plogis(g0 + lam * as.numeric(X[, -1, drop = FALSE] %*% beta[-1]))
  amount_i <- exp(as.numeric(X %*% beta)) * gamma(1 + sig)
  mean_sp <- mean(ppos * amount_i)
  mean_at_mean <- plogis(g0 + lam * sum(colMeans(X[, -1, drop = FALSE]) * beta[-1])) *
    exp(sum(colMeans(X) * beta)) * gamma(1 + sig)
  # For continuous regressors, d(p_i*A_i)/dx_ij =
  # A_i*p_i*beta_j*[1 + lambda*(1-p_i)], including both margins.
  ame <- beta[-1] * mean(amount_i * ppos * (1 + lam * (1 - ppos)))
  names(ame) <- colnames(X)[-1]
  female_col <- match("female", colnames(X))
  X_female_0 <- X_female_1 <- X
  X_female_0[, female_col] <- 0
  X_female_1[, female_col] <- 1
  expected_female_0 <- plogis(g0 + lam * as.numeric(X_female_0[, -1, drop = FALSE] %*% beta[-1])) *
    exp(as.numeric(X_female_0 %*% beta)) * gamma(1 + sig)
  expected_female_1 <- plogis(g0 + lam * as.numeric(X_female_1[, -1, drop = FALSE] %*% beta[-1])) *
    exp(as.numeric(X_female_1 %*% beta)) * gamma(1 + sig)
  ame["female"] <- mean(expected_female_1 - expected_female_0)
  list(beta = beta, se_beta = se[1:k], sigma = sig, gamma0 = g0, se_g0 = se[k + 2],
       lambda = lam, se_lam = se[k + 3], ll = -opt$value, mean_wtp = mean_sp,
       mean_at_mean = mean_at_mean, ame = ame, params = opt$par)
}

sp <- fit_spike(d, "rc75")
mean_2part <- mean(fitted(m_part) *
  exp(as.numeric(predict(fit_amt, newdata = d, type = "lp"))) * gamma(1 + fit_amt$scale))

# Identical Park-Miller bootstrap draws are used in both language implementations.
boot_means <- boot_spike_means <- numeric(2000)
boot_spike_ames <- matrix(NA_real_, nrow = 2000, ncol = length(coef(fit_amt)) - 1)
state <- 42
modulus <- 2147483647
for (b in seq_len(2000)) {
  idx <- integer(N)
  for (j in seq_len(N)) {
    state <- (48271 * state) %% modulus
    idx[j] <- (state %% N) + 1
  }
  db <- d[idx, , drop = FALSE]
  fb <- survreg(update(f_aft, make_surv(wtp_num, "rc75") ~ .), data = db, dist = "weibull")
  boot_means[b] <- weib_mean_individual(fb, db)
  sb <- fit_spike(db, "rc75", compute_se = FALSE)
  boot_spike_means[b] <- sb$mean_wtp
  boot_spike_ames[b, ] <- sb$ame
}
boot_ci <- quantile(boot_means, probs = c(0.025, 0.975), names = FALSE)
spike_boot_ci <- quantile(boot_spike_means, probs = c(0.025, 0.975), names = FALSE)
spike_ame_se <- apply(boot_spike_ames, 2, sd)

lr_sp <- 2 * (ll_2p - sp$ll)
cat(sprintf("\n[Table 4] 1p average individual mean = EUR %.2f (old at-mean = EUR %.2f; 95%% boot CI: %.2f–%.2f) | Spike average individual mean = EUR %.2f (old at-mean = EUR %.2f; 95%% boot CI: %.2f–%.2f) | Two-part mean = EUR %.2f\n",
            mean_weib, old_mean_weib, boot_ci[1], boot_ci[2],
            sp$mean_wtp, sp$mean_at_mean, spike_boot_ci[1], spike_boot_ci[2], mean_2part))
df_sp <- length(coef(m_part)) + length(coef(fit_amt)) + 1 - length(sp$params)
cat(sprintf("          LL(1p)=%.2f, LL(Spike)=%.2f, LL(2p)=%.2f | LR Spike vs 2p: chi2(%d)=%.2f (p=%.3f)\n",
            as.numeric(logLik(fit_weib)), sp$ll, ll_2p, df_sp, lr_sp, pchisq(lr_sp, df_sp, lower.tail = FALSE)))
cat("[Spike AMEs EUR] ",
    paste(sprintf("%s=%.2f (bootstrap SE %.2f)", names(sp$ame), sp$ame, spike_ame_se), collapse = "; "), "\n", sep = "")

pstars <- function(p) ifelse(p < 0.01, "***", ifelse(p < 0.05, "**", ifelse(p < 0.10, "*", "")))
coef_names <- names(coef(fit_weib))
tab4_rows <- lapply(coef_names, function(nm) {
  j <- match(nm, coef_names)
  part_p <- coef(summary(m_part))[nm, "Pr(>|z|)"]
  data.frame(
    Regressor = if (nm == "(Intercept)") "(Intercept)" else nm,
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
  data.frame(Regressor = "Log-likelihood", One_part_Weibull = sprintf("%.2f", as.numeric(logLik(fit_weib))), Spike_single_index = sprintf("%.2f", sp$ll), Two_part_participation = sprintf("%.2f", as.numeric(logLik(m_part))), Two_part_amount_gt0 = sprintf("%.2f", as.numeric(logLik(fit_amt)))),
  data.frame(Regressor = "Parameters / AIC / BIC", One_part_Weibull = sprintf("%d / %.1f / %.1f", length(coef(fit_weib)) + 1, AIC(fit_weib), BIC(fit_weib)), Spike_single_index = sprintf("%d / %.1f / %.1f", length(sp$params), 2 * length(sp$params) - 2 * sp$ll, log(N) * length(sp$params) - 2 * sp$ll), Two_part_participation = sprintf("%d / %.1f / %.1f", length(coef(m_part)) + length(coef(fit_amt)) + 1, 2 * (length(coef(m_part)) + length(coef(fit_amt)) + 1) - 2 * ll_2p, log(N) * (length(coef(m_part)) + length(coef(fit_amt)) + 1) - 2 * ll_2p), Two_part_amount_gt0 = ""),
  data.frame(Regressor = "Mean WTP (EUR; average individual expectations)", One_part_Weibull = sprintf("%.1f", mean_weib), Spike_single_index = sprintf("%.1f", sp$mean_wtp), Two_part_participation = sprintf("%.1f", mean_2part), Two_part_amount_gt0 = ""),
  data.frame(Regressor = "Mean WTP 95% bootstrap CI", One_part_Weibull = sprintf("%.1f–%.1f", boot_ci[1], boot_ci[2]), Spike_single_index = sprintf("%.1f–%.1f", spike_boot_ci[1], spike_boot_ci[2]), Two_part_participation = "—", Two_part_amount_gt0 = "")
)
write.csv(tab4, file.path(out_dir, "table4_interval_and_spike_wtp.csv"), row.names = FALSE)
spike_ame <- data.frame(
  Regressor = names(coef(fit_weib))[-1],
  AME_EUR = sp$ame,
  Bootstrap_SE_EUR = spike_ame_se,
  CI_lower_EUR = sp$ame - 1.96 * spike_ame_se,
  CI_upper_EUR = sp$ame + 1.96 * spike_ame_se
)
write.csv(spike_ame, file.path(out_dir, "table4_spike_ame.csv"), row.names = FALSE)

firth_logit <- function(X, y, start) {
  objective <- function(b) {
    p <- plogis(as.numeric(X %*% b))
    info <- crossprod(X, X * as.numeric(p * (1 - p)))
    det_info <- determinant(info, logarithm = TRUE)
    if (det_info$sign <= 0) return(1e100)
    ll <- sum(y * as.numeric(X %*% b) - log1p(exp(pmin(as.numeric(X %*% b), 700))))
    -ll - 0.5 * as.numeric(det_info$modulus)
  }
  opt <- optim(start, objective, method = "BFGS", hessian = TRUE, control = list(maxit = 2000, reltol = 1e-10))
  cov <- solve(opt$hessian)
  se <- sqrt(diag(cov))
  list(beta = opt$par, se = se, p = 2 * pnorm(-abs(opt$par / se)), penalized_ll = -opt$value)
}
X_part <- model.matrix(f_aft, data = d)
firth <- firth_logit(X_part, d$wtp_pos, coef(m_part))
firth_table <- data.frame(
  Regressor = c("(Intercept)", all.vars(delete.response(terms(f_m1)))),
  MLE_Coefficient = coef(m_part), MLE_SE = coef(summary(m_part))[, "Std. Error"],
  Firth_Coefficient = firth$beta, Firth_SE = firth$se, Firth_p = firth$p
)
write.csv(firth_table, file.path(out_dir, "table4_participation_firth.csv"), row.names = FALSE)
cat(sprintf("[Table 4 Firth] Participation N=%d, zeros=%d; Firth rep_imp=%.3f (SE=%.3f, p=%.3f)\n",
            N, sum(d$wtp_pos == 0), firth$beta[which(names(coef(m_part)) == "rep_imp")],
            firth$se[which(names(coef(m_part)) == "rep_imp")],
            firth$p[which(names(coef(m_part)) == "rep_imp")]))

# ------------------------------------------------------------------------------
# 5. Table 5: Model 2 — Binary Logit on DIY Repair + 10-Fold CV AUC + Falsification
# ------------------------------------------------------------------------------
f_m2 <- diy ~ tech_skill + it_sector + age_class + obs_belief +
  rep_underst + score_imp + price_sens + female

m2 <- glm(f_m2, data = d, family = binomial())
m2_probit <- glm(f_m2, data = d, family = binomial(link = "probit"))
m2_null <- glm(diy ~ 1, data = d, family = binomial())
p2 <- fitted(m2)
ame2 <- sapply(coef(m2)[-1], function(bj) mean(p2 * (1 - p2) * bj))
auc_in <- as.numeric(auc(roc(d$diy, p2, quiet = TRUE)))

# Stratified 10-fold CV AUC averaged over 20 repetitions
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

tab5 <- data.frame(
  Regressor = names(coef(m2)),
  Coeff     = round(coef(m2), 3),
  SE        = round(coef(summary(m2))[, "Std. Error"], 3),
  p         = round(coef(summary(m2))[, "Pr(>|z|)"], 3),
  OR        = c(NA, round(exp(coef(m2)[-1]), 2)),
  AME       = c(NA, round(ame2, 3))
)
write.csv(tab5, file.path(out_dir, "table5_model2_diy_logit.csv"), row.names = FALSE)
cat(sprintf("\n[Table 5] LL = %.2f | pseudo-R2 = %.3f | AUC_in = %.3f | CV-AUC = %.3f\n",
            as.numeric(logLik(m2)), 1 - as.numeric(logLik(m2)) / as.numeric(logLik(m2_null)),
            auc_in, mean(cv_aucs)))

# Falsification auxiliary check (Section 4.4.5)
m2_aux <- glm(update(f_m2, . ~ . + eco_belief + rep_imp), data = d, family = binomial())
lr_aux <- 2 * (as.numeric(logLik(m2_aux)) - as.numeric(logLik(m2)))
cat(sprintf("[Sec 4.4.5 Falsification] LR chi2(2) = %.2f (p = %.3f)\n",
            lr_aux, pchisq(lr_aux, 2, lower.tail = FALSE)))

# ------------------------------------------------------------------------------
# 6. Table 6: Post-Stratification Raking (survey::rake, svyolr, svyglm)
# ------------------------------------------------------------------------------
run_raking <- function(dat, p_fem, p_age) {
  bin_idx <- dat$gender %in% c("Donna", "Uomo")
  n_binary <- sum(bin_idx)
  n_all <- nrow(dat)
  w_full <- rep(1, n_all)
  targets_gender <- c("Donna" = p_fem * n_binary, "Uomo" = (1 - p_fem) * n_binary)
  targets_age <- c("18-34" = p_age[1] * n_all, "35-54" = p_age[2] * n_all, "55+" = p_age[3] * n_all)
  for (iter in seq_len(500)) {
    for (g in names(targets_gender)) {
      idx <- bin_idx & dat$gender == g
      w_full[idx] <- w_full[idx] * targets_gender[g] / sum(w_full[idx])
    }
    for (a in names(targets_age)) {
      idx <- dat$age_band == a
      w_full[idx] <- w_full[idx] * targets_age[a] / sum(w_full[idx])
    }
  }
  dat$w_rk <- w_full
  des_full <- svydesign(ids = ~1, weights = ~w_rk, data = dat)
  m1w <- svyolr(f_m1, design = des_full)
  m2w <- suppressWarnings(svyglm(f_m2, design = des_full, family = quasibinomial()))
  fw  <- survreg(update(f_aft, make_surv(wtp_num, "rc75") ~ .), data = dat, weights = w_rk, dist = "weibull")
  X   <- model.matrix(f_aft, data = dat)
  wtp_w <- weib_mean_individual(fw, dat, w_full)
  deff   <- length(w_full) * sum(w_full^2) / (sum(w_full)^2)
  list(m1 = m1w, m2 = m2w, wtp = wtp_w, cb = 100 * weighted.mean(dat$cost_barrier, w_full),
       range = range(w_full), deff = deff, weights = w_full)
}

rkA <- run_raking(d, 0.517, c(0.209, 0.346, 0.445))
rkB <- run_raking(d, 0.510, c(0.230, 0.350, 0.420))
cat(sprintf("\n[Table 6] Raking A: range [%.2f, %.2f], deff=%.2f, WTP=EUR %.1f, CostBarrier=%.1f%%\n",
            rkA$range[1], rkA$range[2], rkA$deff, rkA$wtp, rkA$cb))
fmt_coef_p <- function(model, term) {
  b <- coef(model)[term]
  se <- sqrt(vcov(model)[term, term])
  p <- 2 * pnorm(-abs(b / se))
  sprintf("%.3f; %.3f", b, p)
}
fmt_or_p <- function(model, term) {
  b <- coef(model)[term]
  se <- sqrt(vcov(model)[term, term])
  p <- 2 * pnorm(-abs(b / se))
  sprintf("%.2f; %.3f", exp(b), p)
}
fmt_p_only <- function(model, term) {
  b <- coef(model)[term]
  se <- sqrt(vcov(model)[term, term])
  sprintf("%.3f", 2 * pnorm(-abs(b / se)))
}
table6 <- data.frame(
  Quantity = c("M1: repairability importance (b; p)", "M1: price sensitivity (b; p)",
               "M1: age class (b; p)", "M1: technical skill (p)",
               "M2: technical skill (OR; p)", "M2: IT sector (OR; p)",
               "M2: obsolescence belief (OR; p)", "M2: age class (OR; p)",
               "Cost as primary repair barrier", "Mean stated WTP, Weibull (EUR)",
               "Non-binary/undisclosed respondents' age-calibration weight sum"),
  Unweighted = c(fmt_coef_p(m1, "rep_imp"), fmt_coef_p(m1, "price_sens"),
                 fmt_coef_p(m1, "age_class"), fmt_p_only(m1, "tech_skill"),
                 fmt_or_p(m2, "tech_skill"), fmt_or_p(m2, "it_sector"),
                 fmt_or_p(m2, "obs_belief"), fmt_or_p(m2, "age_class"),
                 sprintf("%.1f%%", 100 * mean(d$cost_barrier)), sprintf("%.1f", mean_weib), "—"),
  `Raking A (ISTAT)` = c(fmt_coef_p(rkA$m1, "rep_imp"), fmt_coef_p(rkA$m1, "price_sens"),
                         fmt_coef_p(rkA$m1, "age_class"), fmt_p_only(rkA$m1, "tech_skill"),
                         fmt_or_p(rkA$m2, "tech_skill"), fmt_or_p(rkA$m2, "it_sector"),
                         fmt_or_p(rkA$m2, "obs_belief"), fmt_or_p(rkA$m2, "age_class"),
                         sprintf("%.1f%%", rkA$cb), sprintf("%.1f", rkA$wtp),
                         sprintf("%.3f", sum(rkA$weights[!d$binary_gender]))),
  `Raking B (alt.)` = c(fmt_coef_p(rkB$m1, "rep_imp"), fmt_coef_p(rkB$m1, "price_sens"),
                        fmt_coef_p(rkB$m1, "age_class"), fmt_p_only(rkB$m1, "tech_skill"),
                        fmt_or_p(rkB$m2, "tech_skill"), fmt_or_p(rkB$m2, "it_sector"),
                        fmt_or_p(rkB$m2, "obs_belief"), fmt_or_p(rkB$m2, "age_class"),
                        sprintf("%.1f%%", rkB$cb), sprintf("%.1f", rkB$wtp),
                        sprintf("%.3f", sum(rkB$weights[!d$binary_gender])))
)
write.csv(table6, file.path(out_dir, "table6_post_stratification_raking.csv"), row.names = FALSE)

# ------------------------------------------------------------------------------
# 7. Appendix B: Brant Test, Multinomial Logit, Occupation Controls, N = 213 Check
# ------------------------------------------------------------------------------
cat("\n[Table B4] Brant Test of Proportional Odds:\n")
if (has_brant) {
  bt <- brant::brant(m1)
} else {
  X_brant <- model.matrix(~ price_sens + rep_imp + dur_imp + obs_belief + eco_belief +
                            tech_skill + score_imp + age_class + female, data = d)
  k_brant <- ncol(X_brant) - 1
  thresholds <- sort(unique(d$wtp_num))[-length(unique(d$wtp_num))]
  M_brant <- length(thresholds)
  fits <- lapply(thresholds, function(j) glm(I(wtp_num > j) ~ X_brant - 1, data = d, family = binomial()))
  betas <- lapply(fits, function(f) coef(f)[-1])
  probs <- lapply(fits, fitted)
  inv_info <- lapply(seq_len(M_brant), function(m) {
    p <- probs[[m]]
    solve(crossprod(X_brant, X_brant * as.numeric(p * (1 - p))))
  })
  Sigma <- matrix(0, M_brant * k_brant, M_brant * k_brant)
  for (m in seq_len(M_brant)) for (ell in m:M_brant) {
    cross <- crossprod(X_brant, X_brant * as.numeric(probs[[ell]] * (1 - probs[[m]])))
    block <- inv_info[[m]] %*% cross %*% inv_info[[ell]]
    block <- block[-1, -1, drop = FALSE]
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
    c <- (i * k_brant + 1):((i + 1) * k_brant)
    D[r, c] <- -diag(k_brant)
  }
  diff <- as.numeric(D %*% beta_vec)
  V <- D %*% Sigma %*% t(D)
  chi2_global <- as.numeric(t(diff) %*% solve(V) %*% diff)
  rows <- lapply(seq_len(k_brant), function(j) {
    idx <- seq(j, length(diff), by = k_brant)
    chi <- as.numeric(t(diff[idx]) %*% solve(V[idx, idx, drop = FALSE]) %*% diff[idx])
    data.frame(Regressor = colnames(X_brant)[j + 1], chi2_df3 = round(chi, 2),
               p = round(pchisq(chi, M_brant - 1, lower.tail = FALSE), 3))
  })
  rows[[length(rows) + 1]] <- data.frame(
    Regressor = sprintf("Global (df = %d)", (M_brant - 1) * k_brant),
    chi2_df3 = round(chi2_global, 1),
    p = round(pchisq(chi2_global, (M_brant - 1) * k_brant, lower.tail = FALSE), 3)
  )
  bt <- do.call(rbind, rows)
}
bt_out <- as.data.frame(bt)
if (!"Regressor" %in% names(bt_out)) bt_out <- cbind(Regressor = rownames(bt_out), bt_out)
write.csv(bt_out, file.path(out_dir, "tableB4_brant_test.csv"), row.names = FALSE)
if (has_brant) {
  cat(sprintf("brant package version: %s\n", as.character(packageVersion("brant"))))
} else {
  cat("brant package unavailable; Table B4 uses the same cumulative-logit Wald calculation as the Python implementation.\n")
}

mnl <- multinom(f_m1, data = d, trace = FALSE)
cat(sprintf(
  "MNL vs Ordinal information criteria: MNL AIC = %.2f, BIC = %.2f; Ordinal AIC = %.2f, BIC = %.2f\n",
  AIC(mnl), BIC(mnl), AIC(m1), BIC(m1)
))

# Table B5: Occupation controls
d$occ_f <- relevel(factor(d$occ), ref = "Lavoratore dipendente")
m1_occ <- polr(update(f_m1, . ~ . + occ_f), data = d, Hess = TRUE, method = "logistic")
cat(sprintf("[Table B5] M1 + occupation LL = %.2f\n", as.numeric(logLik(m1_occ))))
occ_coef <- coef(summary(m1_occ))
write.csv(
  data.frame(Regressor = names(coef(m1_occ)), b = unname(coef(m1_occ)),
             SE = occ_coef[names(coef(m1_occ)), "Std. Error"],
             p = 2 * pnorm(-abs(occ_coef[names(coef(m1_occ)), "t value"]))),
  file.path(out_dir, "tableB5_occupation_controls.csv"), row.names = FALSE
)

# Match the Python Table 1 and binary-outcome dichotomization tables.
occ_order <- c("Lavoratore dipendente", "Studente", "Pensionato",
               "Libero professionista / Imprenditore", "Disoccupato / In cerca di occupazione")
table1 <- data.frame(
  Characteristic = c("Female", "Age 18-34", "Age 35-54", "Age 55+",
                     "Aged 45 or older", "IT / engineering / electronics sector",
                     "Technical skill (1-10)", "Ever attempted DIY repair",
                     "Stated premium class: EUR 0 / <=25 / <=50 / <=75 / >=100",
                     "Cost as primary out-of-warranty barrier", "Occupation: employee / student / retired / self-employed / unemployed"),
  Sample = c(sprintf("%.1f%%", 100 * mean(d$female)),
             sprintf("%.1f%%", 100 * mean(d$age_band == "18-34")),
             sprintf("%.1f%%", 100 * mean(d$age_band == "35-54")),
             sprintf("%.1f%%", 100 * mean(d$age_band == "55+")),
             sprintf("%.1f%%", 100 * mean(d$age_raw %in% c("45 - 54 anni", "55 - 64 anni", "65 anni o più"))),
             sprintf("%.1f%%", 100 * mean(d$it_sector)),
             sprintf("mean %.2f; median %.0f; %.1f%% in tiers 1-3", mean(d$tech_skill), median(d$tech_skill), 100 * mean(d$tech_skill <= 3)),
             sprintf("%.1f%% (%.1f%% successfully)", 100 * mean(d$diy), 100 * mean(d$diy_succ)),
             paste(sprintf("%.1f", 100 * as.numeric(table(factor(d$wtp_num, levels = 0:4))) / N), collapse = " / "),
             sprintf("%.1f%%", 100 * mean(d$cost_barrier)),
             paste(sprintf("%.1f", 100 * vapply(occ_order, function(x) mean(d$occ == x), numeric(1))), collapse = " / ")),
  `ISTAT 2025 benchmark (adults)` = c("51.7%", "20.9%", "34.6%", "44.5%", rep("—", 7)),
  check.names = FALSE, stringsAsFactors = FALSE
)
write.csv(table1, file.path(out_dir, "table1_sample_composition.csv"), row.names = FALSE)

b1_specs <- list(
  "> EUR 25" = d$wtp_num >= 2,
  "> EUR 50" = d$wtp_num >= 3,
  ">= EUR 100" = d$wtp_num == 4
)
b1_models <- lapply(b1_specs, function(y) glm(y ~ price_sens + rep_imp + dur_imp + obs_belief +
                                                eco_belief + tech_skill + score_imp + age_class + female,
                                              data = d, family = binomial()))
b1_rows <- lapply(c("price_sens", "rep_imp", "dur_imp", "obs_belief", "eco_belief",
                    "tech_skill", "score_imp", "age_class", "female"), function(term) {
  vals <- vapply(b1_models, function(m) sprintf("%.3f (%.3f)", coef(m)[term], coef(summary(m))[term, "Pr(>|z|)"]), character(1))
  data.frame(Regressor = term, `> EUR 25` = vals[1], `> EUR 50` = vals[2], `>= EUR 100` = vals[3],
             check.names = FALSE)
})
write.csv(do.call(rbind, b1_rows), file.path(out_dir, "tableB1_binary_dichotomizations.csv"), row.names = FALSE)

# Table B2: open-class coding and support coverage.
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
  f_b2 <- as.formula(
    paste("sv ~", paste(attr(terms(f_aft), "term.labels"), collapse = " + ")),
    env = environment()
  )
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

# Nested ordinal specifications for ecological-belief mediation/overcontrol.
d$occ_f <- relevel(factor(d$occ), ref = "Lavoratore dipendente")
spec_formulas <- list(
  "Spec 1" = wtp_ord ~ eco_belief + age_class + female + occ_f,
  "Spec 2" = wtp_ord ~ eco_belief + age_class + female + occ_f + price_sens + tech_skill,
  "Spec 3" = wtp_ord ~ eco_belief + age_class + female + occ_f + price_sens + tech_skill + obs_belief + dur_imp,
  "Spec 4" = wtp_ord ~ eco_belief + age_class + female + occ_f + price_sens + tech_skill + obs_belief + dur_imp + rep_imp + score_imp
)
nested_models <- lapply(spec_formulas, function(f) polr(f, data = d, Hess = TRUE, method = "logistic"))
nested_rows <- list()
prev_ll <- prev_k <- NULL
for (i in seq_along(nested_models)) {
  model <- nested_models[[i]]
  ll <- as.numeric(logLik(model))
  k <- length(coef(model))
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
  prev_ll <- ll
  prev_k <- k
}
nested_table <- do.call(rbind, nested_rows)
write.csv(nested_table, file.path(out_dir, "tableB7_nested_model1.csv"), row.names = FALSE)
cat("[Table B7] Ecological-belief nested p-values: ",
    paste(sprintf("%s=%.3f", nested_table$Specification[nested_table$Regressor == "eco_belief"],
                  nested_table$p_value[nested_table$Regressor == "eco_belief"]), collapse = ", "), "\n", sep = "")

# Pearson/Spearman correlation matrices and VIF for the Model 1 regressors.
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
cat(sprintf("[Table B6] Maximum VIF = %.3f\n", max(vif_values)))

# Age-band and full cohort specifications; compare full cohorts with linear age.
d$age_band_f <- relevel(factor(d$age_band), ref = "18-34")
d$age_cohort <- relevel(factor(d$age_raw), ref = "18 - 24 anni")
m1_ageband <- polr(update(f_m1, . ~ . - age_class + age_band_f), data = d, Hess = TRUE, method = "logistic")
m1_cohort <- polr(update(f_m1, . ~ . - age_class + age_cohort), data = d, Hess = TRUE, method = "logistic")
lr_age <- 2 * (as.numeric(logLik(m1_cohort)) - as.numeric(logLik(m1)))
age_table <- data.frame(
  Age_specification = c("Linear age_class (baseline)", "Categorical age_band (18-34 / 35-54 / 55+)", "Full age-cohort dummies"),
  LogLik = c(as.numeric(logLik(m1)), as.numeric(logLik(m1_ageband)), as.numeric(logLik(m1_cohort))),
  Parameters = c(length(coef(m1)) + length(m1$zeta),
                 length(coef(m1_ageband)) + length(m1_ageband$zeta),
                 length(coef(m1_cohort)) + length(m1_cohort$zeta)),
  LR_vs_linear = c(0, NA, lr_age), df = c(0, NA, 4),
  p_value = c(NA, NA, pchisq(lr_age, 4, lower.tail = FALSE))
)
thresholds <- rbind(m1$zeta, m1_ageband$zeta, m1_cohort$zeta)
colnames(thresholds) <- paste0("Threshold_", seq_len(ncol(thresholds)))
age_table <- cbind(age_table, thresholds)
write.csv(age_table, file.path(out_dir, "tableB11_age_nonlinearity.csv"), row.names = FALSE)
cat(sprintf("[Age non-linearity] Cohort dummies vs linear age: LR chi2(4)=%.3f (p=%.3f)\n",
            lr_age, pchisq(lr_age, 4, lower.tail = FALSE)))

# Sequential and multinomial models for the three observed DIY states.
d$diy_state <- factor(ifelse(d$diy == 0, "Never attempted",
                              ifelse(d$diy_succ == 1, "Attempted successfully", "Attempted unsuccessfully")),
                      levels = c("Never attempted", "Attempted unsuccessfully", "Attempted successfully"))
stage1 <- m2
stage2 <- glm(diy_succ ~ tech_skill + it_sector + age_class + obs_belief + rep_underst +
                score_imp + price_sens + female,
              data = d[d$diy == 1, ], family = binomial())
mnl3 <- multinom(diy_state ~ tech_skill + it_sector + age_class + obs_belief + rep_underst +
                   score_imp + price_sens + female, data = d, trace = FALSE)
stage2_sum <- coef(summary(stage2))
diy_rows <- list()
for (mod_label in c("Stage 1: attempted vs never", "Stage 2: succeeded vs unsuccessful, attempted only")) {
  mod <- if (startsWith(mod_label, "Stage 1")) stage1 else stage2
  ct <- coef(summary(mod))
  for (term in names(coef(mod))) diy_rows[[length(diy_rows) + 1]] <- data.frame(
    Model = mod_label, Outcome_vs_reference = "binary", Regressor = term,
    Coefficient = coef(mod)[term], SE = ct[term, "Std. Error"],
    p_value = ct[term, "Pr(>|z|)"], N = nobs(mod), LogLik = as.numeric(logLik(mod))
  )
}
mnl_sum <- summary(mnl3)
for (i in seq_len(nrow(mnl_sum$coefficients))) for (term in colnames(mnl_sum$coefficients)) {
  z <- mnl_sum$coefficients[i, term] / mnl_sum$standard.errors[i, term]
  diy_rows[[length(diy_rows) + 1]] <- data.frame(
    Model = "Multinomial logit", Outcome_vs_reference = paste0(levels(d$diy_state)[i + 1], " vs never"),
    Regressor = term, Coefficient = mnl_sum$coefficients[i, term],
    SE = mnl_sum$standard.errors[i, term], p_value = 2 * pnorm(-abs(z)),
    N = nrow(d), LogLik = as.numeric(logLik(mnl3))
  )
}
write.csv(do.call(rbind, diy_rows), file.path(out_dir, "tableB8_diy_three_state.csv"), row.names = FALSE)
cat(sprintf("[DIY three-state] counts never/unsuccessful/successful=%d/%d/%d; stage 2 N=%d; skill/female stage1=(%.3f,%.3f), stage2=(%.3f,%.3f)\n",
            sum(d$diy_state == levels(d$diy_state)[1]), sum(d$diy_state == levels(d$diy_state)[2]),
            sum(d$diy_state == levels(d$diy_state)[3]), sum(d$diy == 1),
            coef(stage1)["tech_skill"], coef(stage1)["female"],
            coef(stage2)["tech_skill"], coef(stage2)["female"]))

# Full descriptives for every numeric outcome, regressor, and design indicator.
occ_dummies <- data.frame(
  occ_student = as.integer(d$occ == "Studente"),
  occ_retired = as.integer(d$occ == "Pensionato"),
  occ_self = as.integer(d$occ == "Libero professionista / Imprenditore"),
  occ_unemployed = as.integer(d$occ == "Disoccupato / In cerca di occupazione")
)
age_band_dummies <- data.frame(age_35_54 = as.integer(d$age_band == "35-54"), age_55plus = as.integer(d$age_band == "55+"))
age_cohort_dummies <- as.data.frame(model.matrix(~ age_cohort, data = d)[, -1, drop = FALSE])
outcome_dummies <- data.frame(
  wtp_class_0 = as.integer(d$wtp_num == 0), wtp_class_1 = as.integer(d$wtp_num == 1),
  wtp_class_2 = as.integer(d$wtp_num == 2), wtp_class_3 = as.integer(d$wtp_num == 3),
  wtp_class_4 = as.integer(d$wtp_num == 4),
  diy_never = as.integer(d$diy_state == levels(d$diy_state)[1]),
  diy_unsuccessful = as.integer(d$diy_state == levels(d$diy_state)[2]),
  diy_successful = as.integer(d$diy_state == levels(d$diy_state)[3]),
  gender_nonbinary_undisclosed = as.integer(!d$binary_gender)
)
descriptive_data <- cbind(
  d[, c("wtp_num", "diy", "diy_succ", "repair_wtp", "female", "binary_gender", "it_sector",
        "age_class", "dur_imp", "rep_imp", "price_sens", "tech_skill", "obs_belief", "eco_belief",
        "score_imp", "rep_underst", "cost_barrier", "lifespan_4p")],
  occ_dummies, age_band_dummies, age_cohort_dummies, outcome_dummies
)
descriptive_data$diy_state <- as.integer(d$diy_state) - 1
desc_rows <- lapply(names(descriptive_data), function(v) {
  x <- as.numeric(descriptive_data[[v]])
  is_binary <- length(unique(x[!is.na(x)])) <= 2 && all(unique(x[!is.na(x)]) %in% c(0, 1))
  data.frame(Variable = v, N = sum(!is.na(x)), Mean = mean(x, na.rm = TRUE),
             SD = sd(x, na.rm = TRUE), Median = median(x, na.rm = TRUE),
             Min = min(x, na.rm = TRUE), Max = max(x, na.rm = TRUE),
             Proportion_1 = if (is_binary) mean(x, na.rm = TRUE) else NA_real_)
})
write.csv(do.call(rbind, desc_rows), file.path(out_dir, "table2_descriptive_stats.csv"), row.names = FALSE)

# Binary-gender subsample (N=203): preserve the female indicator, excluding all 3 others.
db <- d[d$binary_gender, , drop = FALSE]
m1_binary <- polr(f_m1, data = db, Hess = TRUE, method = "logistic")
m2_binary <- glm(f_m2, data = db, family = binomial())
fit_weib_binary <- survreg(update(f_aft, make_surv(wtp_num, "rc75") ~ .), data = db, dist = "weibull")
db_pos <- db[db$wtp_num > 0, , drop = FALSE]
fit_amt_binary <- survreg(update(f_aft, make_surv(wtp_num, "rc75") ~ .), data = db_pos, dist = "weibull")
fit_amt_full <- fit_amt
fit_amt <- fit_amt_binary
sp_binary <- fit_spike(db, "rc75", compute_se = TRUE)
fit_amt <- fit_amt_full
m_part_binary <- glm(update(f_aft, wtp_pos ~ .), data = transform(db, wtp_pos = as.integer(wtp_num > 0)), family = binomial())
binary_rows <- list()
for (model_label in c("Model 1 ordinal logit", "Model 2 DIY logit")) {
  full_mod <- if (model_label == "Model 1 ordinal logit") m1 else m2
  binary_mod <- if (model_label == "Model 1 ordinal logit") m1_binary else m2_binary
  terms_to_compare <- if (model_label == "Model 1 ordinal logit") {
    all.vars(delete.response(terms(f_m1)))
  } else {
    all.vars(delete.response(terms(f_m2)))
  }
  for (term in terms_to_compare) {
    full_p_value <- if (model_label == "Model 1 ordinal logit") {
      2 * pnorm(-abs(coef(summary(full_mod))[term, "t value"]))
    } else coef(summary(full_mod))[term, "Pr(>|z|)"]
    binary_p_value <- if (model_label == "Model 1 ordinal logit") {
      2 * pnorm(-abs(coef(summary(binary_mod))[term, "t value"]))
    } else coef(summary(binary_mod))[term, "Pr(>|z|)"]
    binary_rows[[length(binary_rows) + 1]] <- data.frame(
      Specification = model_label, Regressor = term, N_full = N, N_binary_gender = nrow(db),
      Full_sample_coefficient = coef(full_mod)[term], Binary_gender_coefficient = coef(binary_mod)[term],
      Full_sample_p = full_p_value, Binary_gender_p = binary_p_value
    )
  }
}
for (model_label in c("Table 4 one-part Weibull", "Table 4 spike/hurdle", "Table 4 two-part participation", "Table 4 two-part amount, positive")) {
  if (model_label == "Table 4 one-part Weibull") { full_b <- coef(fit_weib); bin_b <- coef(fit_weib_binary); full_p <- summary(fit_weib)$table[, "p"]; bin_p <- summary(fit_weib_binary)$table[, "p"] }
  else if (model_label == "Table 4 spike/hurdle") { full_b <- sp$beta; bin_b <- sp_binary$beta; names(full_b) <- names(bin_b) <- c("(Intercept)", all.vars(delete.response(terms(f_aft)))); full_p <- 2 * pnorm(-abs(full_b / sp$se_beta)); bin_p <- 2 * pnorm(-abs(bin_b / sp_binary$se_beta)) }
  else if (model_label == "Table 4 two-part participation") { full_b <- coef(m_part); bin_b <- coef(m_part_binary); full_p <- coef(summary(m_part))[, "Pr(>|z|)"]; bin_p <- coef(summary(m_part_binary))[, "Pr(>|z|)"] }
  else { full_b <- coef(fit_amt); bin_b <- coef(fit_amt_binary); full_p <- summary(fit_amt)$table[, "p"]; bin_p <- summary(fit_amt_binary)$table[, "p"] }
  for (term in intersect(c("rep_imp", "female"), names(full_b))) {
    binary_rows[[length(binary_rows) + 1]] <- data.frame(
      Specification = model_label, Regressor = term, N_full = N, N_binary_gender = nrow(db),
      Full_sample_coefficient = full_b[term], Binary_gender_coefficient = bin_b[term],
      Full_sample_p = full_p[term], Binary_gender_p = bin_p[term]
    )
  }
}
write.csv(do.call(rbind, binary_rows), file.path(out_dir, "tableB9_gender_sensitivity.csv"), row.names = FALSE)
cat(sprintf("[Gender sensitivity] N=%d; Model 1 female %.3f vs %.3f; Model 2 female %.3f vs %.3f; one-part means EUR %.2f vs %.2f, spike means EUR %.2f vs %.2f\n",
            nrow(db), coef(m1)["female"], coef(m1_binary)["female"], coef(m2)["female"], coef(m2_binary)["female"],
            mean_weib, weib_mean_individual(fit_weib_binary, db), sp$mean_wtp, sp_binary$mean_wtp))
cat(sprintf("[Gender coefficients] Model 1 female=%.3f (p=%.3f); Model 2 female=%.3f (p=%.3f); Table 4 female one-part=%.3f, spike=%.3f, two-part participation=%.3f, positive-amount=%.3f\n",
            coef(m1)["female"], 2 * pnorm(-abs(coef(summary(m1))["female", "t value"])),
            coef(m2)["female"], coef(summary(m2))["female", "Pr(>|z|)"],
            coef(fit_weib)["female"], sp$beta[match("female", coef_names)],
            coef(m_part)["female"], coef(fit_amt)["female"]))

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
  b1 <- coef(summary(m1_sub)); b2 <- coef(summary(m2_sub))
  data.frame(
    Subgroup = group, N_DIY = sprintf("%d (%d)", nrow(sub), sum(sub$diy)),
    M1_rep_imp = sprintf("%.3f (%.3f; %.3f)", coef(m1_sub)["rep_imp"], b1["rep_imp", "Std. Error"], 2 * pnorm(-abs(b1["rep_imp", "t value"]))),
    M1_price_sens = sprintf("%.3f (%.3f; %.3f)", coef(m1_sub)["price_sens"], b1["price_sens", "Std. Error"], 2 * pnorm(-abs(b1["price_sens", "t value"]))),
    M2_tech_skill_OR = sprintf("%.2f (%.3f)", exp(coef(m2_sub)["tech_skill"]), b2["tech_skill", "Pr(>|z|)"]),
    stringsAsFactors = FALSE
  )
})
write.csv(do.call(rbind, b3_rows), file.path(out_dir, "tableB3_split_sample_subgroups.csv"), row.names = FALSE)

# Sample-boundary check (N = 213 including 7 minors, Section 4.4.1)
d213 <- load_and_recode(data_path, adult_only = FALSE)
m1_213 <- polr(f_m1, data = d213, Hess = TRUE, method = "logistic")
m2_213 <- glm(f_m2, data = d213, family = binomial())
fw_213 <- survreg(update(f_aft, make_surv(wtp_num, "rc75") ~ .), data = d213, dist = "weibull")
cat(sprintf("[Sensitivity N=213] M1 rep_imp=%.3f, price_sens=%.3f, age=%.3f | M2 skill OR=%.2f | WTP=EUR %.1f\n",
            coef(m1_213)["rep_imp"], coef(m1_213)["price_sens"], coef(m1_213)["age_class"],
            exp(coef(m2_213)["tech_skill"]), weib_mean_individual(fw_213, d213)))

cat(sprintf("[Software versions] %s\n", R.version.string))
for (pkg in c("MASS", "survival", "boot", "pROC", "nnet", "survey",
              "sandwich", "lmtest", "brant")) {
  if (requireNamespace(pkg, quietly = TRUE)) {
    cat(sprintf("  %s=%s\n", pkg, as.character(packageVersion(pkg))))
  }
}
cat("  Firth logit is implemented directly in this script.\n")
cat("\nR replication completed cleanly.\n")
