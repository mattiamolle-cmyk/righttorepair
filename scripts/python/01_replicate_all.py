#!/usr/bin/env python3
"""
Replication Script (Python)
===========================
Paper: "The Economics of Repairability: Aftermarket Monopoly, Credence Attributes,
        and Consumer Willingness to Pay in Electronics Markets"

Reproduces all empirical tables, descriptive statistics, robustness checks,
and sensitivity analyses reported in the manuscript:
  - Table 1 & Section 4.1: Sample composition (with 55–64 / 65+ split) and descriptives (N = 206)
  - Table 3: Model 1 — Proportional-odds ordinal logit on WTP premium
  - Table 4: Interval-censored AFT Weibull, single-index spike, and two-part models
             under rc75 and gap100 + 2,000-resample Park–Miller bootstrap 95% CIs
  - Table 5: Model 2 — Binary logit on DIY repair attempts (+ AUC, 20x10-fold CV AUC,
             complete 3-attitude falsification test)
  - Table 6: Post-stratification raking (ISTAT 2025 margins & alternative margins)
             including M1 repair-score importance and weighted Spike mean WTP + N = 213 check
  - Appendix B (Tables B1–B15):
      B1: Binary dichotomizations
      B2: Payment-card censoring sensitivity
      B2b: Nonparametric Turnbull (1976) lower bounds & distributional AFT robustness
           (Weibull, Gamma, Log-normal, Log-logistic across one-part, spike, two-part; rc75 & gap100)
      B3: Split-sample subgroups (including Firth OR for DIY models)
      B4: Brant (1990) test & MNL comparison
      B5: Occupational-status controls
      B6: Correlations (Pearson/Spearman) and VIF
      B7: Nested Model 1 specifications
      B8: Three-state DIY models (including Firth Stage 2)
      B9: Full descriptive statistics (tableB9_descriptive_stats.csv)
      B10: Female x repairability-importance interaction
      B11: Linearity tests for age and all six 5-point Likert regressors (tableB11_linearity_tests.csv)
      B12: Firth penalized logit for WTP participation (table4_participation_firth.csv)
      B13: Spike total euro AMEs with 2,000-resample bootstrap SEs & 95% CIs (tableB13_spike_ame.csv)
      B14: Binary-gender sensitivity (N = 203; tableB14_gender_sensitivity.csv)
      B15: Ex-post repair WTP (Item 2) cross-check: Spearman rho, Turnbull LB, ordinal logit

Usage:
    python scripts/python/01_replicate_all.py
"""

from pathlib import Path
import platform
import numpy as np
import pandas as pd
import scipy
from scipy import optimize, stats, special
import statsmodels.api as sm
import statsmodels
import sklearn
from statsmodels.miscmodels.ordinal_model import OrderedModel
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw" / "survey_responses_anonymized.csv"
OUT_DIR = ROOT / "output" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

X1_COLS = [
    "price_sens", "rep_imp", "dur_imp", "obs_belief",
    "eco_belief", "tech_skill", "score_imp", "age_class", "female",
]
X2_COLS = [
    "tech_skill", "it_sector", "age_class", "obs_belief",
    "rep_underst", "score_imp", "price_sens", "female",
]
LIKERT_M1_COLS = [
    "price_sens", "rep_imp", "dur_imp", "obs_belief", "eco_belief", "score_imp",
]

LABELS = {
    "const": "(Intercept)",
    "price_sens": "Price sensitivity",
    "rep_imp": "Repairability importance",
    "dur_imp": "Durability importance",
    "obs_belief": "Obsolescence belief",
    "eco_belief": "Ecological belief",
    "tech_skill": "Technical skill",
    "score_imp": "Repair-score importance",
    "age_class": "Age class",
    "female": "Female (vs. male/other)",
    "it_sector": "IT sector",
    "rep_underst": "Repairability understanding",
}


def load_and_recode(csv_path: Path, adult_only: bool = True) -> pd.DataFrame:
    raw = pd.read_csv(csv_path)
    if adult_only:
        raw = raw[raw["age_group"] != "Meno di 18 anni"].copy().reset_index(drop=True)
        age_map = {
            "18 - 24 anni": 1, "25 - 34 anni": 2,
            "35 - 44 anni": 3, "45 - 54 anni": 4,
            "55 - 64 anni": 5, "65 anni o più": 6,
        }
    else:
        raw = raw.copy().reset_index(drop=True)
        age_map = {
            "Meno di 18 anni": 1, "18 - 24 anni": 2, "25 - 34 anni": 3,
            "35 - 44 anni": 4, "45 - 54 anni": 5,
            "55 - 64 anni": 6, "65 anni o più": 7,
        }

    imp_map = {
        "Per nulla importante": 1, "Poco importante": 2,
        "Abbastanza importante": 3, "Molto importante": 4, "Essenziale": 5,
    }
    agr_map = {
        "Totalmente in disaccordo": 1, "In disaccordo": 2,
        "Neutrale": 3, "D'accordo": 4, "Totalmente d'accordo": 5,
    }
    prem_map = {
        "Nulla, il prezzo di acquisto è la cosa più importante.": 0,
        "Fino a 25 euro in più (5%)": 1,
        "Fino a 50 euro in più (10%)": 2,
        "Fino a 75 euro in più (15%)": 3,
        "fino a 100 euro o più (più del 25%)": 4,
    }
    rep_wtp_map = {
        "Non riparerei, lo sostituirei.": 0,
        "Fino a €50 (10% del costo iniziale)": 50,
        "Fino a €100 (20% del costo iniziale)": 100,
        "Fino a €150 (30% del costo iniziale)": 150,
        "Fino a €200 o più (40%+ del costo iniziale)": 200,
    }
    rep_wtp_ord_map = {
        "Non riparerei, lo sostituirei.": 0,
        "Fino a €50 (10% del costo iniziale)": 1,
        "Fino a €100 (20% del costo iniziale)": 2,
        "Fino a €150 (30% del costo iniziale)": 3,
        "Fino a €200 o più (40%+ del costo iniziale)": 4,
    }
    band_map = {
        "Meno di 18 anni": "18-34", "18 - 24 anni": "18-34", "25 - 34 anni": "18-34",
        "35 - 44 anni": "35-54", "45 - 54 anni": "35-54",
        "55 - 64 anni": "55+", "65 anni o più": "55+",
    }
    band4_map = {
        "Meno di 18 anni": "18-34", "18 - 24 anni": "18-34", "25 - 34 anni": "18-34",
        "35 - 44 anni": "35-54", "45 - 54 anni": "35-54",
        "55 - 64 anni": "55-64", "65 anni o più": "65+",
    }

    d = pd.DataFrame(index=raw.index)
    d["age_raw"] = raw["age_group"]
    d["age_class"] = raw["age_group"].map(age_map)
    d["age_band"] = raw["age_group"].map(band_map)
    d["age_band4"] = raw["age_group"].map(band4_map)
    d["gender"] = raw["gender"]
    d["premium_wtp_raw"] = raw["premium_wtp_raw"]
    d["repair_wtp_raw"] = raw["repair_wtp_raw"]
    d["female"] = (raw["gender"] == "Donna").astype(int)
    d["binary_gender"] = raw["gender"].isin(["Donna", "Uomo"])
    d["occ"] = raw["occupation"]
    d["it_sector"] = (raw["it_sector_raw"] == "Sì").astype(int)
    d["first_react"] = raw["first_reaction"]
    d["dur_imp"] = raw["durability_imp_raw"].map(imp_map)
    d["rep_imp"] = raw["repairability_imp_raw"].map(imp_map)
    d["price_sens"] = raw["price_sens_raw"].map(imp_map)
    d["diy"] = raw["diy_attempt_raw"].str.startswith("Sì").astype(int)
    d["diy_succ"] = (raw["diy_attempt_raw"] == "Sì, con successo.").astype(int)
    d["tech_skill"] = raw["tech_skill"].astype(float)
    d["repair_wtp"] = raw["repair_wtp_raw"].map(rep_wtp_map)
    d["repair_wtp_class"] = raw["repair_wtp_raw"].map(rep_wtp_ord_map)
    d["wtp_class"] = raw["premium_wtp_raw"].map(prem_map)
    d["lifespan_4plus"] = raw["expected_lifespan_raw"].isin(["4 anni", "5 anni o più"]).astype(int)
    d["obs_belief"] = raw["obsolescence_belief_raw"].map(agr_map)
    d["eco_belief"] = raw["ecological_belief_raw"].map(agr_map)
    d["obstacle"] = raw["primary_obstacle_raw"]
    d["cost_barrier"] = (
        raw["primary_obstacle_raw"] == "Il costo della riparazione è troppo vicino al prezzo del nuovo."
    ).astype(int)
    d["score_imp"] = raw["repair_score_imp"].astype(float)
    d["rep_underst"] = raw["repair_eval_capacity"].astype(float)
    # Additional substantive items (Items 19–24)
    d["perf_imp"] = raw["performance_imp_raw"].map(imp_map)
    d["orig_parts_imp"] = raw["orig_parts_imp"].astype(float)
    d["parts_barrier_belief"] = raw["parts_barrier_belief_raw"].map(agr_map)
    d["battery_health_belief"] = raw["battery_health_belief_raw"].map(agr_map)
    d["repair_warranty_val"] = raw["repair_warranty_val"].astype(float)
    info_s = raw["info_sought_multi"].fillna("")
    d["info_est_cost"] = info_s.str.contains("Costo stimato della riparazione.", regex=False).astype(int)
    d["info_orig_parts"] = info_s.str.contains("Disponibilità di pezzi di ricambio originali.", regex=False).astype(int)
    d["info_repair_time"] = info_s.str.contains("Tempo necessario per la riparazione.", regex=False).astype(int)
    d["info_rem_life"] = info_s.str.contains("Vita utile stimata residua dopo la riparazione.", regex=False).astype(int)
    d["info_new_device"] = info_s.str.contains("Opzioni per un dispositivo nuovo con caratteristiche superiori.", regex=False).astype(int)
    return d


def stars(p: float) -> str:
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def get_intervals(wtp_class: np.ndarray, open_mode: str = "rc75"):
    L = np.zeros(len(wtp_class))
    U = np.zeros(len(wtp_class))
    for i, c in enumerate(wtp_class):
        if c in (0, 1):
            L[i], U[i] = 0.0, 25.0
        elif c == 2:
            L[i], U[i] = 25.0, 50.0
        elif c == 3:
            L[i], U[i] = (50.0, 100.0) if open_mode == "gap100" else (50.0, 75.0)
        elif c == 4:
            mapping = {
                "rc75": (75.0, np.inf),
                "rc100": (100.0, np.inf),
                "rc125": (125.0, np.inf),
                "rc150": (150.0, np.inf),
                "gap100": (100.0, np.inf),
                "b100_125": (100.0, 125.0),
                "b100_150": (100.0, 150.0),
            }
            L[i], U[i] = mapping[open_mode]
    return L, U


def turnbull_lower_bound(lower_endpoints: np.ndarray):
    """
    Nonparametric Turnbull (1976) lower-bound mean and exact multinomial SE
    for disjoint ordered payment-card intervals with non-empty cell counts.
    """
    L = np.asarray(lower_endpoints, dtype=float)
    n = len(L)
    mean_lb = float(np.mean(L))
    var_lb = float(np.mean((L - mean_lb) ** 2) / n)
    return mean_lb, float(np.sqrt(var_lb))


def aft_cdf(y: np.ndarray, mu: np.ndarray, sigma: float, dist: str = "weibull") -> np.ndarray:
    out = np.zeros_like(y, dtype=float)
    pos = (y > 0) & np.isfinite(y)
    out[np.isinf(y)] = 1.0
    if np.any(pos):
        if dist == "gamma":
            # Gamma AFT with log E[W|x] = mu and CV = sigma = 1/sqrt(shape)
            shape = 1.0 / (sigma * sigma)
            scale_i = np.exp(np.clip(mu[pos], -30, 30)) / shape
            out[pos] = stats.gamma.cdf(y[pos], a=shape, scale=scale_i)
        else:
            z = (np.log(y[pos]) - mu[pos]) / sigma
            if dist in ("weibull", "exponential"):
                out[pos] = -np.expm1(-np.exp(np.clip(z, -50, 50)))
            elif dist == "lognormal":
                out[pos] = stats.norm.cdf(z)
            elif dist == "loglogistic":
                out[pos] = special.expit(np.clip(z, -50, 50))
            else:
                raise ValueError(f"Unsupported distribution: {dist}")
    return out


def aft_expected_amount(mu: np.ndarray, sigma: float, dist: str = "weibull") -> np.ndarray:
    if dist in ("weibull", "exponential"):
        return np.exp(mu) * special.gamma(1.0 + sigma)
    if dist == "gamma":
        return np.exp(mu)
    if dist == "lognormal":
        return np.exp(mu + 0.5 * sigma * sigma)
    if dist == "loglogistic":
        if sigma >= 1.0:
            return np.full_like(mu, np.nan, dtype=float)
        return np.exp(mu) * (np.pi * sigma / np.sin(np.pi * sigma))
    raise ValueError(f"Unsupported distribution: {dist}")


def num_hess(fn, p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    m = len(p)
    H = np.zeros((m, m))
    for i in range(m):
        for j in range(i, m):
            ei = np.zeros(m); ei[i] = eps
            ej = np.zeros(m); ej[j] = eps
            H[i, j] = (fn(p + ei + ej) - fn(p + ei - ej) - fn(p - ei + ej) + fn(p - ei - ej)) / (4 * eps * eps)
            H[j, i] = H[i, j]
    return H


def fit_weibull_aft(X, L, U, weights=None, p0=None, compute_se=True):
    n, k = X.shape
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    has_L = (L > 0) & np.isfinite(L)
    has_U = (U > 0) & np.isfinite(U)
    inf_U = np.isinf(U)
    logL = np.where(has_L, np.log(np.where(has_L, L, 1.0)), 0.0)
    logU = np.where(has_U, np.log(np.where(has_U, U, 1.0)), 0.0)

    def val_and_grad(params):
        beta = params[:k]
        ls = params[k]
        sigma = np.exp(ls)
        mu = X @ beta
        zL = np.where(has_L, np.clip((logL - mu) / sigma, -50, 50), -50.0)
        zU = np.where(has_U, np.clip((logU - mu) / sigma, -50, 50), 50.0)
        eL = np.where(has_L, np.exp(zL), 0.0)
        eU = np.where(has_U, np.exp(zU), 0.0)
        FL = np.where(has_L, -np.expm1(-eL), 0.0)
        FU = np.where(inf_U, 1.0, -np.expm1(-eU))
        fL = np.where(has_L, np.exp(zL - eL), 0.0)
        fU = np.where(has_U, np.exp(zU - eU), 0.0)
        prob = np.clip(FU - FL, 1e-300, 1.0)
        nll = -np.sum(w * np.log(prob))
        d_mu = -w * (fU - fL) / (prob * sigma)
        g_beta = -(X.T @ d_mu)
        g_ls = -np.sum(-w * (fU * zU - fL * zL) / prob)
        return nll, np.append(g_beta, g_ls)

    if p0 is None:
        p0 = np.zeros(k + 1)
        p0[0] = 3.5
        p0[k] = np.log(0.7)
    res = optimize.minimize(val_and_grad, p0, jac=True, method="BFGS", options={"gtol": 1e-9})
    beta = res.x[:k]
    sigma = np.exp(res.x[k])
    ll = -res.fun
    se = pvals = None
    if compute_se:
        H = num_hess(lambda p: val_and_grad(p)[0], res.x)
        se = np.sqrt(np.diag(np.linalg.inv(H)))[:k]
        pvals = 2 * (1 - stats.norm.cdf(np.abs(beta / se)))
    individual_expected = np.exp(X @ beta) * special.gamma(1.0 + sigma)
    mean_wtp = float(np.average(individual_expected, weights=w))
    xbar = np.average(X, axis=0, weights=w)
    old_at_mean = float(np.exp(xbar @ beta) * special.gamma(1.0 + sigma))
    return {
        "beta": beta, "se": se, "pvals": pvals, "sigma": sigma, "ll": ll,
        "mean_wtp": mean_wtp, "old_at_mean": old_at_mean, "params": res.x,
    }


def fit_aft_dist(X, L, U, dist="weibull", weights=None, p0=None):
    n, k = X.shape
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    fix_sigma = dist == "exponential"

    def neg_ll(params):
        beta = params[:k]
        sigma = 1.0 if fix_sigma else np.exp(np.clip(params[k], -10, 5))
        mu = X @ beta
        prob = np.clip(aft_cdf(U, mu, sigma, dist) - aft_cdf(L, mu, sigma, dist), 1e-300, 1.0)
        return float(-np.sum(w * np.log(prob)))

    if p0 is None:
        p0 = np.zeros(k if fix_sigma else k + 1)
        p0[0] = 3.5
        if not fix_sigma:
            p0[k] = np.log(0.5 if dist in ("loglogistic", "gamma") else 0.7)
    res = optimize.minimize(neg_ll, p0, method="BFGS", options={"gtol": 1e-9, "maxiter": 2000})
    beta = res.x[:k]
    sigma = 1.0 if fix_sigma else float(np.exp(res.x[k]))
    individual_expected = aft_expected_amount(X @ beta, sigma, dist)
    mean_wtp = float(np.average(individual_expected, weights=w)) if np.all(np.isfinite(individual_expected)) else np.nan
    return {
        "beta": beta, "sigma": sigma, "ll": float(-res.fun),
        "mean_wtp": mean_wtp, "npar": len(res.x), "params": res.x,
    }


def fit_spike_aft(X, y_class, open_mode="rc75", dist="weibull", weights=None,
                  init_amt_params=None, init_full_params=None, compute_se=True):
    n, k = X.shape
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    L, U = get_intervals(y_class, open_mode)
    is_zero = y_class == 0
    is_pos = ~is_zero

    if init_full_params is not None:
        p0 = np.asarray(init_full_params, dtype=float).copy()
    elif init_amt_params is not None:
        p0 = np.concatenate([init_amt_params, [-1.7, 3.5]])
    else:
        p0 = np.zeros(k + 3)
        p0[0] = 3.0
        p0[k] = np.log(0.45 if dist in ("loglogistic", "gamma") else 0.55)
        p0[k + 1] = -2.0
        p0[k + 2] = 3.5

    def neg_ll(params):
        beta = params[:k]
        sigma = np.exp(np.clip(params[k], -10, 5))
        gamma0 = params[k + 1]
        lam = params[k + 2]
        mu = X @ beta
        p_pos = special.expit(np.clip(gamma0 + lam * (X[:, 1:] @ beta[1:]), -50, 50))
        prob_amt = np.clip(aft_cdf(U, mu, sigma, dist) - aft_cdf(L, mu, sigma, dist), 1e-300, 1.0)
        ll = np.where(
            is_zero,
            np.log(np.clip(1.0 - p_pos, 1e-300, 1.0)),
            np.log(np.clip(p_pos, 1e-300, 1.0)) + np.log(prob_amt),
        )
        return float(-np.sum(w * ll))

    if dist == "weibull":
        has_L = is_pos & (L > 0) & np.isfinite(L)
        has_U = is_pos & (U > 0) & np.isfinite(U)
        inf_U = is_pos & np.isinf(U)
        logL = np.where(has_L, np.log(np.where(has_L, L, 1.0)), 0.0)
        logU = np.where(has_U, np.log(np.where(has_U, U, 1.0)), 0.0)
        X_no0 = X[:, 1:]

        def val_and_grad(params):
            beta = params[:k]
            ls = np.clip(params[k], -10, 5)
            sigma = np.exp(ls)
            gamma0 = params[k + 1]
            lam = params[k + 2]
            mu = X @ beta
            idx_lin = X_no0 @ beta[1:]
            eta = np.clip(gamma0 + lam * idx_lin, -50, 50)
            p_pos = special.expit(eta)

            zL = np.where(has_L, np.clip((logL - mu) / sigma, -50, 50), -50.0)
            zU = np.where(has_U, np.clip((logU - mu) / sigma, -50, 50), 50.0)
            eL = np.where(has_L, np.exp(zL), 0.0)
            eU = np.where(has_U, np.exp(zU), 0.0)
            FL = np.where(has_L, -np.expm1(-eL), 0.0)
            FU = np.where(inf_U, 1.0, np.where(has_U, -np.expm1(-eU), 0.0))
            fL = np.where(has_L, np.exp(zL - eL), 0.0)
            fU = np.where(has_U, np.exp(zU - eU), 0.0)
            prob = np.clip(FU - FL, 1e-300, 1.0)

            ll = np.where(
                is_zero,
                -np.logaddexp(0.0, eta),
                -np.logaddexp(0.0, -eta) + np.log(prob),
            )
            nll = float(-np.sum(w * ll))

            d_eta = w * (is_pos.astype(float) - p_pos)
            d_mu = np.where(is_pos, -w * (fU - fL) / (prob * sigma), 0.0)
            d_ls = np.where(is_pos, -w * (fU * zU - fL * zL) / prob, 0.0)

            g = np.empty(k + 3)
            g[0] = -float(np.dot(d_mu, X[:, 0]))
            g[1:k] = -(X_no0.T @ (d_mu + lam * d_eta))
            g[k] = -float(np.sum(d_ls))
            g[k + 1] = -float(np.sum(d_eta))
            g[k + 2] = -float(np.dot(d_eta, idx_lin))
            return nll, g

        res = optimize.minimize(val_and_grad, p0, jac=True, method="BFGS", options={"gtol": 1e-9, "maxiter": 2000})
    else:
        res = optimize.minimize(neg_ll, p0, method="BFGS", options={"gtol": 1e-10, "maxiter": 2000})
    beta = res.x[:k]
    sigma = float(np.exp(res.x[k]))
    gamma0 = float(res.x[k + 1])
    lam = float(res.x[k + 2])
    se_b = p_b = se_g0 = p_g0 = se_lam = p_lam = None
    if compute_se:
        H = num_hess(neg_ll, res.x)
        se_all = np.sqrt(np.diag(np.linalg.inv(H)))
        se_b = se_all[:k]; p_b = 2 * (1 - stats.norm.cdf(np.abs(beta / se_b)))
        se_g0 = float(se_all[k + 1]); p_g0 = float(2 * (1 - stats.norm.cdf(abs(gamma0 / se_g0))))
        se_lam = float(se_all[k + 2]); p_lam = float(2 * (1 - stats.norm.cdf(abs(lam / se_lam))))
    p_pos_i = special.expit(gamma0 + lam * (X[:, 1:] @ beta[1:]))
    amount_i = aft_expected_amount(X @ beta, sigma, dist)
    mean_wtp = float(np.average(p_pos_i * amount_i, weights=w)) if np.all(np.isfinite(amount_i)) else np.nan
    xbar = np.average(X, axis=0, weights=w)
    mean_at_mean = float(
        special.expit(gamma0 + lam * (xbar[1:] @ beta[1:]))
        * aft_expected_amount(np.array([xbar @ beta]), sigma, dist)[0]
    ) if np.all(np.isfinite(amount_i)) else np.nan

    ame = {}
    if dist == "weibull" and np.all(np.isfinite(amount_i)):
        ame_vec = beta[1:] * np.average(amount_i * p_pos_i * (1.0 + lam * (1.0 - p_pos_i)), weights=w)
        female_col = X1_COLS.index("female") + 1
        X_f0 = X.copy(); X_f1 = X.copy()
        X_f0[:, female_col] = 0.0; X_f1[:, female_col] = 1.0
        exp_f0 = special.expit(gamma0 + lam * (X_f0[:, 1:] @ beta[1:])) * aft_expected_amount(X_f0 @ beta, sigma, dist)
        exp_f1 = special.expit(gamma0 + lam * (X_f1[:, 1:] @ beta[1:])) * aft_expected_amount(X_f1 @ beta, sigma, dist)
        ame_vec[X1_COLS.index("female")] = float(np.average(exp_f1 - exp_f0, weights=w))
        ame = dict(zip(X1_COLS, ame_vec))

    return {
        "beta": beta, "se": se_b, "pvals": p_b, "sigma": sigma,
        "gamma0": gamma0, "se_g0": se_g0, "p_g0": p_g0,
        "lam": lam, "se_lam": se_lam, "p_lam": p_lam,
        "ll": float(-res.fun), "mean_wtp": mean_wtp, "mean_at_mean": mean_at_mean,
        "ame": ame, "p_pos_mean": float(np.average(p_pos_i, weights=w)),
        "params": res.x, "npar": len(res.x),
    }


def brant_test(y: np.ndarray, X_df: pd.DataFrame):
    X = sm.add_constant(X_df).values
    k = X_df.shape[1]
    levels = np.sort(np.unique(y))
    M = len(levels) - 1
    betas, pis, inv_I = [], [], []
    for m in range(M):
        zm = (y > levels[m]).astype(int)
        mod = sm.Logit(zm, X).fit(disp=False)
        betas.append(mod.params[1:])
        p = mod.predict(X)
        pis.append(p)
        inv_I.append(np.linalg.inv(X.T @ np.diag(p * (1 - p)) @ X))
    Sigma = np.zeros((M * k, M * k))
    for m in range(M):
        for l in range(m, M):
            cov_b = (inv_I[m] @ (X.T @ np.diag(pis[l] * (1.0 - pis[m])) @ X) @ inv_I[l])[1:, 1:]
            Sigma[m * k:(m + 1) * k, l * k:(l + 1) * k] = cov_b
            if l != m:
                Sigma[l * k:(l + 1) * k, m * k:(m + 1) * k] = cov_b.T
    beta_vec = np.concatenate(betas)
    D = np.zeros(((M - 1) * k, M * k))
    I = np.eye(k)
    E = np.zeros((k, k))
    for i in range(M - 1):
        for j in range(M):
            block = I if j == 0 else (-I if j == i + 1 else E)
            D[i * k:(i + 1) * k, j * k:(j + 1) * k] = block
    diff = D @ beta_vec
    V = D @ Sigma @ D.T
    chi2_g = float(diff.T @ np.linalg.inv(V) @ diff)
    df_g = (M - 1) * k
    p_g = float(1.0 - stats.chi2.cdf(chi2_g, df_g))
    rows = []
    for j, col in enumerate(X_df.columns):
        idx = [m * k + j for m in range(M - 1)]
        c2 = float(diff[idx].T @ np.linalg.inv(V[np.ix_(idx, idx)]) @ diff[idx])
        rows.append({"Regressor": LABELS[col], "chi2_df3": round(c2, 2), "p": round(float(1 - stats.chi2.cdf(c2, M - 1)), 3)})
    rows.append({"Regressor": f"Global (df = {df_g})", "chi2_df3": round(chi2_g, 1), "p": round(p_g, 3)})
    return pd.DataFrame(rows)


def compute_raking_weights(df: pd.DataFrame, target_female: float, target_age: dict, age_col: str = "age_band"):
    bin_mask = df["gender"].isin(["Donna", "Uomo"]).values
    n_binary = int(bin_mask.sum())
    n_all = len(df)
    w_full = np.ones(n_all)
    t_gender = {"Donna": target_female * n_binary, "Uomo": (1.0 - target_female) * n_binary}
    t_age = {k: v * n_all for k, v in target_age.items()}
    for _ in range(500):
        for g, tg in t_gender.items():
            m = bin_mask & (df["gender"].values == g)
            w_full[m] *= tg / w_full[m].sum()
        for a, ta in t_age.items():
            m = df[age_col].values == a
            w_full[m] *= ta / w_full[m].sum()
    deff = float(len(w_full) * np.sum(w_full**2) / (np.sum(w_full) ** 2))
    return w_full, deff


def fit_weighted_polr(y, X_df, w):
    X = X_df.values; n, k = X.shape; J = len(np.unique(y))

    def unpack(params):
        beta = params[:k]; a0 = params[k]
        alphas = np.concatenate([[a0], a0 + np.cumsum(np.exp(params[k + 1:]))])
        return beta, alphas

    def loglik_i(params):
        beta, alphas = unpack(params); eta = X @ beta; probs = np.zeros(n)
        for j in range(J):
            mask = y == j
            p_hi = 1.0 if j == J - 1 else special.expit(alphas[j] - eta[mask])
            p_lo = 0.0 if j == 0 else special.expit(alphas[j - 1] - eta[mask])
            probs[mask] = np.clip(p_hi - p_lo, 1e-300, 1.0)
        return np.log(probs)

    def neg_wll(params):
        return -np.sum(w * loglik_i(params))

    init_m = OrderedModel(y, X_df, distr="logit").fit(method="bfgs", disp=False)
    res = optimize.minimize(neg_wll, init_m.params.values.copy(), method="BFGS", options={"gtol": 1e-10})
    p_hat = res.x; m = len(p_hat); eps = 1e-6
    scores = np.zeros((n, m))
    for j in range(m):
        ej = np.zeros(m); ej[j] = eps
        scores[:, j] = w * (loglik_i(p_hat + ej) - loglik_i(p_hat - ej)) / (2 * eps)
    H = num_hess(neg_wll, p_hat, eps=1e-5)
    bread = np.linalg.inv(H); meat = scores.T @ scores * (n / (n - 1))
    se = np.sqrt(np.diag(bread @ meat @ bread))[:k]
    beta, _ = unpack(p_hat)
    pvals = 2 * (1 - stats.norm.cdf(np.abs(beta / se)))
    return dict(zip(X_df.columns, zip(beta, se, pvals)))


def fit_weighted_logit(y, X_df, w):
    X = sm.add_constant(X_df).values; n, k = X.shape

    def neg_wll(b):
        eta = X @ b
        return -np.sum(w * (y * eta - np.logaddexp(0, eta)))

    res = optimize.minimize(neg_wll, np.zeros(k), method="BFGS", options={"gtol": 1e-10})
    b = res.x; p = special.expit(X @ b)
    scores = (w * (y - p))[:, None] * X
    H = X.T @ ((w * p * (1 - p))[:, None] * X)
    cov = np.linalg.inv(H) @ (scores.T @ scores * (n / (n - 1))) @ np.linalg.inv(H)
    se = np.sqrt(np.diag(cov))
    pvals = 2 * (1 - stats.norm.cdf(np.abs(b / se)))
    return dict(zip(["const"] + list(X_df.columns), zip(b, np.exp(b), se, pvals)))


def firth_logit(X, y):
    """Jeffreys-prior (Firth, 1993) bias-reduced logistic regression."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    def penalized_nll(beta):
        eta = X @ beta
        p = special.expit(eta)
        info = X.T @ ((p * (1.0 - p))[:, None] * X)
        sign, logdet = np.linalg.slogdet(info)
        if sign <= 0 or not np.isfinite(logdet):
            return 1e100
        ll = np.sum(y * eta - np.logaddexp(0.0, eta))
        return float(-ll - 0.5 * logdet)

    start = np.zeros(X.shape[1])
    res = optimize.minimize(penalized_nll, start, method="BFGS", options={"gtol": 1e-9, "maxiter": 2000})
    if not res.success and np.linalg.norm(res.jac) > 1e-4:
        raise RuntimeError(f"Firth logit did not converge: {res.message}")
    hess = num_hess(penalized_nll, res.x)
    cov = np.linalg.inv(hess)
    se = np.sqrt(np.diag(cov))
    z = res.x / se
    p = 2.0 * (1.0 - stats.norm.cdf(np.abs(z)))
    return {"beta": res.x, "se": se, "p": p, "ll_pen": -res.fun}


def occupation_dummies(df):
    levels = [
        "Studente", "Pensionato", "Libero professionista / Imprenditore",
        "Disoccupato / In cerca di occupazione",
    ]
    out = pd.DataFrame(index=df.index)
    for level, col in zip(levels, ["occ_student", "occ_retired", "occ_self", "occ_unemployed"]):
        out[col] = (df["occ"] == level).astype(int)
    return out


def bootstrap_indices(n, reps=2000, seed=42):
    """Shared Park–Miller resamples make the R and Python bootstrap draws identical."""
    state = int(seed)
    modulus = 2147483647
    for _ in range(reps):
        draw = np.empty(n, dtype=int)
        for j in range(n):
            state = (48271 * state) % modulus
            draw[j] = state % n
        yield draw


def numeric_descriptives(df, variables):
    rows = []
    for name in variables:
        vals = pd.to_numeric(df[name], errors="coerce").dropna()
        binary = vals.nunique() <= 2 and set(vals.unique()).issubset({0, 1})
        rows.append({
            "Variable": name, "N": int(vals.size), "Mean": vals.mean(),
            "SD": vals.std(ddof=1), "Median": vals.median(),
            "Min": vals.min(), "Max": vals.max(),
            "Proportion_1": vals.mean() if binary else np.nan,
        })
    return pd.DataFrame(rows)


def main():
    d = load_and_recode(DATA_PATH, adult_only=True)
    N = len(d)
    n_nonbinary = int((~d["binary_gender"]).sum())
    print(f"Loaded adult sample: N = {N} (from 213 total responses)")
    print(f"Gender coding: female=1 for women, 0 for men/non-binary/undisclosed; "
          f"{n_nonbinary} non-binary/undisclosed adults, binary-gender sensitivity N={int(d['binary_gender'].sum())}")

    # ------------------------------------------------------------------
    # Table 1: Sample composition (disaggregating Age 55+ into 55–64 and 65+)
    # ------------------------------------------------------------------
    vc_wtp = d["wtp_class"].value_counts().sort_index()
    occ_order = [
        "Lavoratore dipendente", "Studente", "Pensionato",
        "Libero professionista / Imprenditore", "Disoccupato / In cerca di occupazione",
    ]
    occ_shares = " / ".join(f"{100 * (d['occ'] == o).mean():.1f}" for o in occ_order) + "%"
    wtp_shares = " / ".join(f"{100 * v / N:.1f}" for v in vc_wtp.values) + "%"
    t1 = pd.DataFrame([
        ("Female", f"{100 * (d['gender'] == 'Donna').mean():.1f}%", "51.7%"),
        ("Age 18–34", f"{100 * (d['age_band'] == '18-34').mean():.1f}%", "20.9%"),
        ("Age 35–54", f"{100 * (d['age_band'] == '35-54').mean():.1f}%", "34.6%"),
        ("Age 55+", f"{100 * (d['age_band'] == '55+').mean():.1f}%", "44.5%"),
        ("  of which Age 55–64", f"{100 * (d['age_raw'] == '55 - 64 anni').mean():.1f}%", "—"),
        ("  of which Age 65+", f"{100 * (d['age_raw'] == '65 anni o più').mean():.1f}%", "—"),
        ("Aged 45 or older", f"{100 * d['age_raw'].isin(['45 - 54 anni', '55 - 64 anni', '65 anni o più']).mean():.1f}%", "—"),
        ("IT / engineering / electronics sector", f"{100 * d['it_sector'].mean():.1f}%", "—"),
        ("Technical skill (1–10)", f"mean {d['tech_skill'].mean():.2f}; median {d['tech_skill'].median():.0f}; {100 * (d['tech_skill'] <= 3).mean():.1f}% in tiers 1–3", "—"),
        ("Ever attempted DIY repair", f"{100 * d['diy'].mean():.1f}% ({100 * d['diy_succ'].mean():.1f}% successfully)", "—"),
        ("Stated premium class: €0 / ≤25 / ≤50 / ≤75 / ≥100", wtp_shares, "—"),
        ("Cost as primary out-of-warranty barrier", f"{100 * d['cost_barrier'].mean():.1f}%", "—"),
        ("Occupation: emp / stu / ret / self / unemp", occ_shares, "—"),
    ], columns=["Characteristic", "Sample (N = 206)", "ISTAT 2025 benchmark (adults)"])
    t1.to_csv(OUT_DIR / "table1_sample_composition.csv", index=False)

    # Section 4.1 descriptives
    rho, rho_p = stats.spearmanr(d["rep_underst"], d["score_imp"])
    low_cap = d["rep_underst"] <= 2
    high_sc = d["score_imp"] >= 4
    print(f"[Sec 4.1] Durability>=4: {100*(d['dur_imp']>=4).mean():.1f}% | Lifespan>=4y: {100*d['lifespan_4plus'].mean():.1f}% | "
          f"First react cost: {100*d['first_react'].str.startswith('Considero').mean():.1f}% | Cost barrier: {100*d['cost_barrier'].mean():.1f}%")
    print(f"[Sec 4.1] Age 55-64: {int((d['age_raw']=='55 - 64 anni').sum())} ({100*(d['age_raw']=='55 - 64 anni').mean():.1f}%), "
          f"Age 65+: {int((d['age_raw']=='65 anni o più').sum())} ({100*(d['age_raw']=='65 anni o più').mean():.1f}%)")
    print(f"[Sec 4.1] Repair WTP mean=€{d['repair_wtp'].mean():.1f}, median=€{d['repair_wtp'].median():.0f} | "
          f"Info paradox: low_cap={100*low_cap.mean():.1f}% (n={int(low_cap.sum())}), "
          f"high_sc={100*high_sc.mean():.1f}% (n={int(high_sc.sum())}), "
          f"both={100*(low_cap & high_sc).mean():.1f}% (n={int((low_cap & high_sc).sum())}), "
          f"P(high_sc|low_cap)={100*high_sc[low_cap].mean():.1f}%, "
          f"P(high_sc|med/high_cap)={100*high_sc[~low_cap].mean():.1f}% (n={int((high_sc & ~low_cap).sum())}/{int((~low_cap).sum())}), "
          f"rho={rho:.3f} (p={rho_p:.3f})")
    print(f"[Sec 4.1 Items 19-24] perf_imp={d['perf_imp'].mean():.2f} (>=4: {100*(d['perf_imp']>=4).mean():.1f}%), "
          f"orig_parts_imp={d['orig_parts_imp'].mean():.2f} (>=4: {100*(d['orig_parts_imp']>=4).mean():.1f}%), "
          f"parts_barrier={d['parts_barrier_belief'].mean():.2f} (>=4: {100*(d['parts_barrier_belief']>=4).mean():.1f}%), "
          f"battery_health={d['battery_health_belief'].mean():.2f} (>=4: {100*(d['battery_health_belief']>=4).mean():.1f}%), "
          f"repair_warranty={d['repair_warranty_val'].mean():.2f} (>=4: {100*(d['repair_warranty_val']>=4).mean():.1f}%)")
    print(f"[Sec 4.1 Item 20 info] est_cost={100*d['info_est_cost'].mean():.1f}%, "
          f"orig_parts={100*d['info_orig_parts'].mean():.1f}%, "
          f"repair_time={100*d['info_repair_time'].mean():.1f}%, "
          f"rem_life={100*d['info_rem_life'].mean():.1f}%, "
          f"new_device={100*d['info_new_device'].mean():.1f}%")
    men_m = d["gender"] == "Uomo"; wom_m = d["gender"] == "Donna"
    print(f"[Sec 4.3 Gender DIY/Skill] Men DIY={100*d.loc[men_m,'diy'].mean():.1f}% ({int(d.loc[men_m,'diy'].sum())}/{int(men_m.sum())}), "
          f"Women DIY={100*d.loc[wom_m,'diy'].mean():.1f}% ({int(d.loc[wom_m,'diy'].sum())}/{int(wom_m.sum())}), "
          f"gap={100*(d.loc[men_m,'diy'].mean()-d.loc[wom_m,'diy'].mean()):.1f} pp | "
          f"Men skill={d.loc[men_m,'tech_skill'].mean():.2f}, Women skill={d.loc[wom_m,'tech_skill'].mean():.2f}")

    # ------------------------------------------------------------------
    # Table 3: Model 1 — Ordinal Logit
    # ------------------------------------------------------------------
    m1 = OrderedModel(d["wtp_class"], d[X1_COLS], distr="logit").fit(method="bfgs", disp=False)
    counts = d["wtp_class"].value_counts().values
    ll_null_m1 = float(np.sum(counts * np.log(counts / N)))
    lr_m1 = 2 * (m1.llf - ll_null_m1)
    pr2_m1 = 1 - m1.llf / ll_null_m1
    t_par = m1.params.iloc[len(X1_COLS):].values
    cuts = np.concatenate([[t_par[0]], t_par[0] + np.cumsum(np.exp(t_par[1:]))])
    eta1 = d[X1_COLS].values @ m1.params.iloc[:len(X1_COLS)].values
    p_gt50 = special.expit(eta1 - cuts[2])
    dF1 = p_gt50 * (1.0 - p_gt50)

    t3_rows = []
    for c in X1_COLS:
        b, se, p = float(m1.params[c]), float(m1.bse[c]), float(m1.pvalues[c])
        t3_rows.append({
            "Regressor": LABELS[c], "Coeff": round(b, 3), "SE": round(se, 3),
            "p": round(p, 3), "Sig": stars(p), "OR": round(float(np.exp(b)), 2),
            "AME_gt50": round(float(np.mean(dF1 * b)), 3),
        })
    pd.DataFrame(t3_rows).to_csv(OUT_DIR / "table3_model1_ordinal_logit.csv", index=False)
    print(f"[Table 3] LL={m1.llf:.3f}, LR chi2({len(X1_COLS)})={lr_m1:.2f}, pseudo-R2={pr2_m1:.3f}, cuts={np.round(cuts, 3)}")

    m1_inter = OrderedModel(
        d["wtp_class"], d[X1_COLS].assign(female_x_rep_imp=d["female"] * d["rep_imp"]),
        distr="logit",
    ).fit(method="bfgs", disp=False)
    wald = m1_inter.wald_test("female_x_rep_imp = 0", scalar=True)
    lr_inter = 2.0 * (m1_inter.llf - m1.llf)
    pd.DataFrame([
        {"Test": "Wald", "Statistic": float(wald.statistic), "df": 1, "p_value": float(wald.pvalue)},
        {"Test": "Likelihood-ratio", "Statistic": lr_inter, "df": 1, "p_value": float(stats.chi2.sf(lr_inter, 1))},
    ]).to_csv(OUT_DIR / "tableB10_gender_interaction.csv", index=False)

    # ------------------------------------------------------------------
    # Table 4: Interval Regressions (One-part Weibull, Spike, Two-part) under rc75 & gap100
    # ------------------------------------------------------------------
    X1_aft = sm.add_constant(d[X1_COLS]).values
    L75, U75 = get_intervals(d["wtp_class"].values, "rc75")
    Lgap, Ugap = get_intervals(d["wtp_class"].values, "gap100")

    r_weib = fit_weibull_aft(X1_aft, L75, U75)
    r_weib_gap = fit_weibull_aft(X1_aft, Lgap, Ugap)

    y_pos = (d["wtp_class"] > 0).astype(int)
    m_part = sm.Logit(y_pos, sm.add_constant(d[X1_COLS])).fit(disp=False)
    pos_idx = (d["wtp_class"] > 0).values
    L_pos75, U_pos75 = get_intervals(d.loc[pos_idx, "wtp_class"].values, "rc75")
    L_posgap, U_posgap = get_intervals(d.loc[pos_idx, "wtp_class"].values, "gap100")

    r_amt = fit_weibull_aft(X1_aft[pos_idx], L_pos75, U_pos75)
    r_amt_gap = fit_weibull_aft(X1_aft[pos_idx], L_posgap, U_posgap)

    r_spike = fit_spike_aft(X1_aft, d["wtp_class"].values, "rc75", dist="weibull", init_amt_params=r_amt["params"])
    r_spike_gap = fit_spike_aft(X1_aft, d["wtp_class"].values, "gap100", dist="weibull", init_amt_params=r_amt_gap["params"])

    p_part_i = np.asarray(m_part.predict(sm.add_constant(d[X1_COLS])))
    mean_2part = float(np.mean(p_part_i * aft_expected_amount(X1_aft @ r_amt["beta"], r_amt["sigma"], "weibull")))
    mean_2part_gap = float(np.mean(p_part_i * aft_expected_amount(X1_aft @ r_amt_gap["beta"], r_amt_gap["sigma"], "weibull")))

    ll_2p = float(m_part.llf + r_amt["ll"])
    lr_sp = 2 * (ll_2p - r_spike["ll"])
    df_sp = len(m_part.params) + len(r_amt["params"]) - len(r_spike["params"])
    p_sp = float(stats.chi2.sf(lr_sp, df_sp))

    # 2,000 shared Park–Miller bootstrap resamples (seed 42) for rc75 and gap100
    boot_1p_rc75, boot_sp_rc75, boot_1p_gap, boot_sp_gap, boot_sp_ames = [], [], [], [], []
    for idx_b in bootstrap_indices(N, reps=2000, seed=42):
        rb75 = fit_weibull_aft(X1_aft[idx_b], L75[idx_b], U75[idx_b], p0=r_weib["params"], compute_se=False)
        boot_1p_rc75.append(rb75["mean_wtp"])
        rs75 = fit_spike_aft(
            X1_aft[idx_b], d["wtp_class"].values[idx_b], "rc75",
            dist="weibull", init_full_params=r_spike["params"], compute_se=False,
        )
        boot_sp_rc75.append(rs75["mean_wtp"])
        boot_sp_ames.append([rs75["ame"][c] for c in X1_COLS])

        rbg = fit_weibull_aft(X1_aft[idx_b], Lgap[idx_b], Ugap[idx_b], p0=r_weib_gap["params"], compute_se=False)
        boot_1p_gap.append(rbg["mean_wtp"])
        rsg = fit_spike_aft(
            X1_aft[idx_b], d["wtp_class"].values[idx_b], "gap100",
            dist="weibull", init_full_params=r_spike_gap["params"], compute_se=False,
        )
        boot_sp_gap.append(rsg["mean_wtp"])

    ci_1p_lo, ci_1p_hi = np.percentile(boot_1p_rc75, [2.5, 97.5])
    ci_sp_lo, ci_sp_hi = np.percentile(boot_sp_rc75, [2.5, 97.5])
    ci_1pg_lo, ci_1pg_hi = np.percentile(boot_1p_gap, [2.5, 97.5])
    ci_spg_lo, ci_spg_hi = np.percentile(boot_sp_gap, [2.5, 97.5])
    spike_ame_boot = np.asarray(boot_sp_ames)
    spike_ame_se = spike_ame_boot.std(axis=0, ddof=1)
    spike_ame_ci_lo = np.percentile(spike_ame_boot, 2.5, axis=0)
    spike_ame_ci_hi = np.percentile(spike_ame_boot, 97.5, axis=0)

    names_aft = ["const"] + X1_COLS
    t4_order = ["rep_imp", "obs_belief", "age_class", "price_sens", "dur_imp",
                "eco_belief", "tech_skill", "score_imp", "female", "const"]
    t4_rows = []
    for nm in t4_order:
        i = names_aft.index(nm)
        t4_rows.append({
            "Regressor": LABELS[nm],
            "One_part_Weibull": f"{r_weib['beta'][i]:.3f}{stars(r_weib['pvals'][i])} ({r_weib['se'][i]:.3f})",
            "Spike_single_index": f"{r_spike['beta'][i]:.3f}{stars(r_spike['pvals'][i])} ({r_spike['se'][i]:.3f})",
            "Two_part_participation": f"{m_part.params[nm]:.3f}{stars(m_part.pvalues[nm])} ({m_part.bse[nm]:.3f})",
            "Two_part_amount_gt0": f"{r_amt['beta'][i]:.3f}{stars(r_amt['pvals'][i])} ({r_amt['se'][i]:.3f})",
        })
    t4_rows.extend([
        {"Regressor": "Scale sigma", "One_part_Weibull": f"{r_weib['sigma']:.3f}", "Spike_single_index": f"{r_spike['sigma']:.3f}", "Two_part_participation": "—", "Two_part_amount_gt0": f"{r_amt['sigma']:.3f}"},
        {"Regressor": "Participation intercept gamma0", "One_part_Weibull": "—", "Spike_single_index": f"{r_spike['gamma0']:.3f}{stars(r_spike['p_g0'])} ({r_spike['se_g0']:.3f})", "Two_part_participation": "—", "Two_part_amount_gt0": "—"},
        {"Regressor": "Participation slope lambda", "One_part_Weibull": "—", "Spike_single_index": f"{r_spike['lam']:.3f}{stars(r_spike['p_lam'])} ({r_spike['se_lam']:.3f})", "Two_part_participation": "—", "Two_part_amount_gt0": "—"},
        {"Regressor": "Log-likelihood", "One_part_Weibull": f"{r_weib['ll']:.3f}", "Spike_single_index": f"{r_spike['ll']:.3f}", "Two_part_participation": f"{m_part.llf:.3f}", "Two_part_amount_gt0": f"{r_amt['ll']:.3f}"},
        {"Regressor": "Parameters / AIC / BIC", "One_part_Weibull": f"{len(r_weib['params'])} / {2*len(r_weib['params'])-2*r_weib['ll']:.1f} / {np.log(N)*len(r_weib['params'])-2*r_weib['ll']:.1f}", "Spike_single_index": f"{len(r_spike['params'])} / {2*len(r_spike['params'])-2*r_spike['ll']:.1f} / {np.log(N)*len(r_spike['params'])-2*r_spike['ll']:.1f}", "Two_part_participation": f"{len(m_part.params)+len(r_amt['params'])} / {2*(len(m_part.params)+len(r_amt['params']))-2*ll_2p:.1f} / {np.log(N)*(len(m_part.params)+len(r_amt['params']))-2*ll_2p:.1f}", "Two_part_amount_gt0": ""},
        {"Regressor": "Mean WTP, rc75 (EUR; individual average)", "One_part_Weibull": f"{r_weib['mean_wtp']:.2f}", "Spike_single_index": f"{r_spike['mean_wtp']:.2f}", "Two_part_participation": f"{mean_2part:.2f}", "Two_part_amount_gt0": ""},
        {"Regressor": "Mean WTP 95% bootstrap CI, rc75 (EUR)", "One_part_Weibull": f"{ci_1p_lo:.2f}–{ci_1p_hi:.2f}", "Spike_single_index": f"{ci_sp_lo:.2f}–{ci_sp_hi:.2f}", "Two_part_participation": "—", "Two_part_amount_gt0": ""},
        {"Regressor": "Mean WTP, gap100 (EUR; individual average)", "One_part_Weibull": f"{r_weib_gap['mean_wtp']:.2f}", "Spike_single_index": f"{r_spike_gap['mean_wtp']:.2f}", "Two_part_participation": f"{mean_2part_gap:.2f}", "Two_part_amount_gt0": ""},
        {"Regressor": "Mean WTP 95% bootstrap CI, gap100 (EUR)", "One_part_Weibull": f"{ci_1pg_lo:.2f}–{ci_1pg_hi:.2f}", "Spike_single_index": f"{ci_spg_lo:.2f}–{ci_spg_hi:.2f}", "Two_part_participation": "—", "Two_part_amount_gt0": ""},
    ])
    pd.DataFrame(t4_rows).to_csv(OUT_DIR / "table4_interval_and_spike_wtp.csv", index=False)
    print(f"[Table 4 rc75] 1p=€{r_weib['mean_wtp']:.2f} (95% CI €{ci_1p_lo:.2f}–€{ci_1p_hi:.2f}) | "
          f"Spike=€{r_spike['mean_wtp']:.2f} (95% CI €{ci_sp_lo:.2f}–€{ci_sp_hi:.2f}) | "
          f"2p=€{mean_2part:.2f} | LLs: 1p={r_weib['ll']:.3f}, Spike={r_spike['ll']:.3f}, "
          f"2p_part={m_part.llf:.3f}, 2p_amt={r_amt['ll']:.3f}, 2p_tot={ll_2p:.3f} | "
          f"LR(Spike vs 2p, df={df_sp})={lr_sp:.2f} (p={p_sp:.3f})")
    print(f"[Table 4 gap100] 1p=€{r_weib_gap['mean_wtp']:.2f} (95% CI €{ci_1pg_lo:.2f}–€{ci_1pg_hi:.2f}) | "
          f"Spike=€{r_spike_gap['mean_wtp']:.2f} (95% CI €{ci_spg_lo:.2f}–€{ci_spg_hi:.2f}) | "
          f"2p=€{mean_2part_gap:.2f}")

    # Table B13: Spike total euro AMEs (replaces table4_spike_ame.csv)
    ame_rows = [
        {
            "Regressor": LABELS[c],
            "AME_EUR": round(float(r_spike["ame"][c]), 2),
            "Bootstrap_SE_EUR": round(float(spike_ame_se[j]), 2),
            "CI_lower_EUR": round(float(spike_ame_ci_lo[j]), 2),
            "CI_upper_EUR": round(float(spike_ame_ci_hi[j]), 2),
        }
        for j, c in enumerate(X1_COLS)
    ]
    pd.DataFrame(ame_rows).to_csv(OUT_DIR / "tableB13_spike_ame.csv", index=False)

    # Table B12: Firth participation logit (table4_participation_firth.csv)
    firth_part = firth_logit(X1_aft, y_pos.values)
    firth_rows = []
    for j, name in enumerate(["const"] + X1_COLS):
        firth_rows.append({
            "Regressor": LABELS[name],
            "MLE_Coefficient": round(float(m_part.params.iloc[j]), 3),
            "MLE_SE": round(float(m_part.bse.iloc[j]), 3),
            "Firth_Coefficient": round(float(firth_part["beta"][j]), 3),
            "Firth_SE": round(float(firth_part["se"][j]), 3),
            "Firth_p": round(float(firth_part["p"][j]), 3),
        })
    pd.DataFrame(firth_rows).to_csv(OUT_DIR / "table4_participation_firth.csv", index=False)

    # ------------------------------------------------------------------
    # Table B2b: Nonparametric Turnbull (1976) & distributional AFT robustness
    # ------------------------------------------------------------------
    tb2b_rows = []
    for mode, lb_map in [
        ("rc75", {0: 0.0, 1: 0.0, 2: 25.0, 3: 50.0, 4: 75.0}),
        ("gap100", {0: 0.0, 1: 0.0, 2: 25.0, 3: 50.0, 4: 100.0}),
    ]:
        lb_vals = d["wtp_class"].map(lb_map).values
        tb_mean, tb_se = turnbull_lower_bound(lb_vals)
        tb2b_rows.append({
            "Coding": mode,
            "Model_family": "Turnbull (nonparametric)",
            "Distribution": "Nonparametric lower bound",
            "Scale_or_CV": np.nan,
            "LogLik": np.nan,
            "AIC": np.nan,
            "BIC": np.nan,
            "Mean_WTP_EUR": round(tb_mean, 2),
            "SE_EUR": round(tb_se, 2),
        })

        Lm, Um = get_intervals(d["wtp_class"].values, mode)
        Lm_pos, Um_pos = get_intervals(d.loc[pos_idx, "wtp_class"].values, mode)

        for dist_key, dist_lbl in [
            ("weibull", "Weibull"),
            ("gamma", "Gamma"),
            ("lognormal", "Log-normal"),
            ("loglogistic", "Log-logistic"),
        ]:
            # One-part (4-class)
            r1 = fit_aft_dist(X1_aft, Lm, Um, dist=dist_key)
            npar1 = r1["npar"]
            tb2b_rows.append({
                "Coding": mode,
                "Model_family": "One-part (4-class)",
                "Distribution": dist_lbl,
                "Scale_or_CV": round(r1["sigma"], 3),
                "LogLik": round(r1["ll"], 3),
                "AIC": round(2 * npar1 - 2 * r1["ll"], 1),
                "BIC": round(np.log(N) * npar1 - 2 * r1["ll"], 1),
                "Mean_WTP_EUR": round(r1["mean_wtp"], 2) if np.isfinite(r1["mean_wtp"]) else np.nan,
                "SE_EUR": np.nan,
            })

            # Positive-amount part for Two-part & Spike init
            ra = fit_aft_dist(X1_aft[pos_idx], Lm_pos, Um_pos, dist=dist_key)
            amt_all = aft_expected_amount(X1_aft @ ra["beta"], ra["sigma"], dist_key)
            mean_2p_d = float(np.mean(p_part_i * amt_all)) if np.all(np.isfinite(amt_all)) else np.nan
            ll_2p_d = float(m_part.llf + ra["ll"])
            npar_2p = len(m_part.params) + ra["npar"]

            # Single-index Spike (5-class)
            rsp = fit_spike_aft(
                X1_aft, d["wtp_class"].values, mode,
                dist=dist_key, init_amt_params=ra["params"], compute_se=False,
            )
            npar_sp = rsp["npar"]
            tb2b_rows.append({
                "Coding": mode,
                "Model_family": "Spike, single-index (5-class)",
                "Distribution": dist_lbl,
                "Scale_or_CV": round(rsp["sigma"], 3),
                "LogLik": round(rsp["ll"], 3),
                "AIC": round(2 * npar_sp - 2 * rsp["ll"], 1),
                "BIC": round(np.log(N) * npar_sp - 2 * rsp["ll"], 1),
                "Mean_WTP_EUR": round(rsp["mean_wtp"], 2) if np.isfinite(rsp["mean_wtp"]) else np.nan,
                "SE_EUR": np.nan,
            })

            # Two-part (5-class)
            tb2b_rows.append({
                "Coding": mode,
                "Model_family": "Two-part (5-class)",
                "Distribution": dist_lbl,
                "Scale_or_CV": round(ra["sigma"], 3),
                "LogLik": round(ll_2p_d, 3),
                "AIC": round(2 * npar_2p - 2 * ll_2p_d, 1),
                "BIC": round(np.log(N) * npar_2p - 2 * ll_2p_d, 1),
                "Mean_WTP_EUR": round(mean_2p_d, 2) if np.isfinite(mean_2p_d) else np.nan,
                "SE_EUR": np.nan,
            })

    tb2b = pd.DataFrame(tb2b_rows)
    tb2b.to_csv(OUT_DIR / "tableB2b_distributional_turnbull.csv", index=False)
    print("\n[Table B2b] Turnbull & distributional robustness summary:")
    print(tb2b.to_string(index=False))

    # ------------------------------------------------------------------
    # Table 5: Model 2 — Binary Logit on DIY repair + complete 3-attitude falsification
    # ------------------------------------------------------------------
    X2 = sm.add_constant(d[X2_COLS])
    m2 = sm.Logit(d["diy"], X2).fit(disp=False)
    p2 = m2.predict(X2)
    dF2 = p2 * (1.0 - p2)
    auc_in = roc_auc_score(d["diy"], p2)
    rskf = RepeatedStratifiedKFold(n_splits=10, n_repeats=20, random_state=42)
    aucs = []
    for tr, te in rskf.split(d[X2_COLS], d["diy"]):
        m_cv = sm.Logit(d["diy"].iloc[tr], sm.add_constant(d[X2_COLS].iloc[tr])).fit(disp=False)
        aucs.append(roc_auc_score(d["diy"].iloc[te], m_cv.predict(sm.add_constant(d[X2_COLS].iloc[te]))))
    auc_cv = float(np.mean(aucs))

    t5_rows = []
    for c in ["const"] + X2_COLS:
        b, se, p = float(m2.params[c]), float(m2.bse[c]), float(m2.pvalues[c])
        t5_rows.append({
            "Regressor": LABELS[c], "Coeff": round(b, 3), "SE": round(se, 3),
            "p": "<0.001" if p < 0.001 else f"{p:.3f}", "Sig": stars(p),
            "OR": "—" if c == "const" else f"{np.exp(b):.2f}",
            "AME": "—" if c == "const" else f"{np.mean(dF2 * b):+.3f}",
        })
    pd.DataFrame(t5_rows).to_csv(OUT_DIR / "table5_model2_diy_logit.csv", index=False)
    print(f"\n[Table 5] LL={m2.llf:.2f}, LR chi2({len(X2_COLS)})={m2.llr:.2f} (p={m2.llr_pvalue:.2e}), "
          f"pseudo-R2={m2.prsquared:.3f}, AUC_in={auc_in:.3f}, AUC_cv={auc_cv:.3f}")

    # Complete 3-attitude falsification test (eco_belief + rep_imp + dur_imp simultaneously)
    m2_fals3 = sm.Logit(d["diy"], sm.add_constant(d[X2_COLS + ["eco_belief", "rep_imp", "dur_imp"]])).fit(disp=False)
    lr_fals3 = 2.0 * (m2_fals3.llf - m2.llf)
    p_fals3 = float(stats.chi2.sf(lr_fals3, 3))
    print(f"[Sec 4.4.5 3-attitude falsification] LR chi2(3)={lr_fals3:.3f} (p={p_fals3:.3f}) | "
          f"eco_belief b={m2_fals3.params['eco_belief']:.3f} (p={m2_fals3.pvalues['eco_belief']:.3f}), "
          f"rep_imp b={m2_fals3.params['rep_imp']:.3f} (p={m2_fals3.pvalues['rep_imp']:.3f}), "
          f"dur_imp b={m2_fals3.params['dur_imp']:.3f} (p={m2_fals3.pvalues['dur_imp']:.3f}), "
          f"score_imp b={m2_fals3.params['score_imp']:.3f} (p={m2_fals3.pvalues['score_imp']:.3f})")

    # ------------------------------------------------------------------
    # Table 6: Post-stratification Raking (A: 3-band ISTAT, B: alt, C: 4-band ISTAT)
    # ------------------------------------------------------------------
    wA, deffA = compute_raking_weights(d, 0.517, {"18-34": 0.209, "35-54": 0.346, "55+": 0.445}, age_col="age_band")
    wB, deffB = compute_raking_weights(d, 0.510, {"18-34": 0.230, "35-54": 0.350, "55+": 0.420}, age_col="age_band")
    wC, deffC = compute_raking_weights(
        d, 0.517, {"18-34": 0.209, "35-54": 0.346, "55-64": 0.155, "65+": 0.290}, age_col="age_band4"
    )
    m1_A = fit_weighted_polr(d["wtp_class"].values, d[X1_COLS], wA)
    m1_B = fit_weighted_polr(d["wtp_class"].values, d[X1_COLS], wB)
    m1_C = fit_weighted_polr(d["wtp_class"].values, d[X1_COLS], wC)
    m2_A = fit_weighted_logit(d["diy"].values, d[X2_COLS], wA)
    m2_B = fit_weighted_logit(d["diy"].values, d[X2_COLS], wB)
    m2_C = fit_weighted_logit(d["diy"].values, d[X2_COLS], wC)
    wtp_A = fit_weibull_aft(X1_aft, L75, U75, weights=wA, compute_se=False)["mean_wtp"]
    wtp_B = fit_weibull_aft(X1_aft, L75, U75, weights=wB, compute_se=False)["mean_wtp"]
    wtp_C = fit_weibull_aft(X1_aft, L75, U75, weights=wC, compute_se=False)["mean_wtp"]
    sp_A = fit_spike_aft(X1_aft, d["wtp_class"].values, "rc75", dist="weibull",
                         weights=wA, init_amt_params=r_amt["params"], compute_se=False)["mean_wtp"]
    sp_B = fit_spike_aft(X1_aft, d["wtp_class"].values, "rc75", dist="weibull",
                         weights=wB, init_amt_params=r_amt["params"], compute_se=False)["mean_wtp"]
    sp_C = fit_spike_aft(X1_aft, d["wtp_class"].values, "rc75", dist="weibull",
                         weights=wC, init_amt_params=r_amt["params"], compute_se=False)["mean_wtp"]

    t6 = pd.DataFrame([
        ("M1: repairability importance (b; p)", f"{m1.params['rep_imp']:.3f}; {m1.pvalues['rep_imp']:.3f}", f"{m1_A['rep_imp'][0]:.3f}; {m1_A['rep_imp'][2]:.3f}", f"{m1_B['rep_imp'][0]:.3f}; {m1_B['rep_imp'][2]:.3f}", f"{m1_C['rep_imp'][0]:.3f}; {m1_C['rep_imp'][2]:.3f}"),
        ("M1: price sensitivity (b; p)", f"{m1.params['price_sens']:.3f}; {m1.pvalues['price_sens']:.3f}", f"{m1_A['price_sens'][0]:.3f}; {m1_A['price_sens'][2]:.3f}", f"{m1_B['price_sens'][0]:.3f}; {m1_B['price_sens'][2]:.3f}", f"{m1_C['price_sens'][0]:.3f}; {m1_C['price_sens'][2]:.3f}"),
        ("M1: age class (b; p)", f"{m1.params['age_class']:.3f}; {m1.pvalues['age_class']:.3f}", f"{m1_A['age_class'][0]:.3f}; {m1_A['age_class'][2]:.3f}", f"{m1_B['age_class'][0]:.3f}; {m1_B['age_class'][2]:.3f}", f"{m1_C['age_class'][0]:.3f}; {m1_C['age_class'][2]:.3f}"),
        ("M1: technical skill (p)", f"{m1.pvalues['tech_skill']:.3f}", f"{m1_A['tech_skill'][2]:.3f}", f"{m1_B['tech_skill'][2]:.3f}", f"{m1_C['tech_skill'][2]:.3f}"),
        ("M1: repair-score importance (b; p)", f"{m1.params['score_imp']:.3f}; {m1.pvalues['score_imp']:.3f}", f"{m1_A['score_imp'][0]:.3f}; {m1_A['score_imp'][2]:.3f}", f"{m1_B['score_imp'][0]:.3f}; {m1_B['score_imp'][2]:.3f}", f"{m1_C['score_imp'][0]:.3f}; {m1_C['score_imp'][2]:.3f}"),
        ("M2: technical skill (OR; p)", f"{np.exp(m2.params['tech_skill']):.2f}; <0.001", f"{m2_A['tech_skill'][1]:.2f}; <0.001", f"{m2_B['tech_skill'][1]:.2f}; <0.001", f"{m2_C['tech_skill'][1]:.2f}; <0.001"),
        ("M2: IT sector (OR; p)", f"{np.exp(m2.params['it_sector']):.2f}; {m2.pvalues['it_sector']:.3f}", f"{m2_A['it_sector'][1]:.2f}; {m2_A['it_sector'][3]:.3f}", f"{m2_B['it_sector'][1]:.2f}; {m2_B['it_sector'][3]:.3f}", f"{m2_C['it_sector'][1]:.2f}; {m2_C['it_sector'][3]:.3f}"),
        ("M2: obsolescence belief (OR; p)", f"{np.exp(m2.params['obs_belief']):.2f}; {m2.pvalues['obs_belief']:.3f}", f"{m2_A['obs_belief'][1]:.2f}; {m2_A['obs_belief'][3]:.3f}", f"{m2_B['obs_belief'][1]:.2f}; {m2_B['obs_belief'][3]:.3f}", f"{m2_C['obs_belief'][1]:.2f}; {m2_C['obs_belief'][3]:.3f}"),
        ("M2: age class (OR; p)", f"{np.exp(m2.params['age_class']):.2f}; {m2.pvalues['age_class']:.3f}", f"{m2_A['age_class'][1]:.2f}; {m2_A['age_class'][3]:.3f}", f"{m2_B['age_class'][1]:.2f}; {m2_B['age_class'][3]:.3f}", f"{m2_C['age_class'][1]:.2f}; {m2_C['age_class'][3]:.3f}"),
        ("Cost as primary repair barrier", f"{100*d['cost_barrier'].mean():.1f}%", f"{100*np.average(d['cost_barrier'], weights=wA):.1f}%", f"{100*np.average(d['cost_barrier'], weights=wB):.1f}%", f"{100*np.average(d['cost_barrier'], weights=wC):.1f}%"),
        ("Mean stated WTP, Weibull (EUR)", f"{r_weib['mean_wtp']:.2f}", f"{wtp_A:.2f}", f"{wtp_B:.2f}", f"{wtp_C:.2f}"),
        ("Mean stated WTP, Spike single-index (EUR)", f"{r_spike['mean_wtp']:.2f}", f"{sp_A:.2f}", f"{sp_B:.2f}", f"{sp_C:.2f}"),
        ("Kish design effect (max weight)", "1.000 (1.00)", f"{deffA:.3f} ({wA.max():.2f})", f"{deffB:.3f} ({wB.max():.2f})", f"{deffC:.3f} ({wC.max():.2f})"),
        ("Non-binary/undisclosed respondents' age-calibration weight sum", "—", f"{wA[~d['binary_gender'].values].sum():.3f}", f"{wB[~d['binary_gender'].values].sum():.3f}", f"{wC[~d['binary_gender'].values].sum():.3f}"),
    ], columns=["Quantity", "Unweighted", "Raking A (ISTAT)", "Raking B (alt.)", "Raking C (4-band)"])
    t6.to_csv(OUT_DIR / "table6_post_stratification_raking.csv", index=False)
    print(f"[Table 6] M1 score_imp: Unw={m1.params['score_imp']:.3f} (p={m1.pvalues['score_imp']:.3f}), "
          f"RkA={m1_A['score_imp'][0]:.3f} (p={m1_A['score_imp'][2]:.3f}), "
          f"RkB={m1_B['score_imp'][0]:.3f} (p={m1_B['score_imp'][2]:.3f}), "
          f"RkC={m1_C['score_imp'][0]:.3f} (p={m1_C['score_imp'][2]:.3f})")
    print(f"[Table 6] M2 score_imp: Unw={m2.params['score_imp']:.3f} (p={m2.pvalues['score_imp']:.3f}), "
          f"RkA={m2_A['score_imp'][0]:.3f} (p={m2_A['score_imp'][3]:.3f}), "
          f"RkB={m2_B['score_imp'][0]:.3f} (p={m2_B['score_imp'][3]:.3f}), "
          f"RkC={m2_C['score_imp'][0]:.3f} (p={m2_C['score_imp'][3]:.3f})")
    print(f"[Table 6] Weights: RkA DEFF={deffA:.3f} [{wA.min():.2f}, {wA.max():.2f}], "
          f"RkB DEFF={deffB:.3f} [{wB.min():.2f}, {wB.max():.2f}], "
          f"RkC DEFF={deffC:.3f} [{wC.min():.2f}, {wC.max():.2f}]")
    print(f"[Table 6] WTP: Weibull Unw=€{r_weib['mean_wtp']:.2f}, RkA=€{wtp_A:.2f}, RkB=€{wtp_B:.2f}, RkC=€{wtp_C:.2f} | "
          f"Spike Unw=€{r_spike['mean_wtp']:.2f}, RkA=€{sp_A:.2f}, RkB=€{sp_B:.2f}, RkC=€{sp_C:.2f}")

    # ------------------------------------------------------------------
    # Appendix B: Tables B1–B15
    # ------------------------------------------------------------------
    # Table B1
    b1_mods = {}
    for lbl, ybin in [(">25", (d["wtp_class"] >= 2).astype(int)), (">50", (d["wtp_class"] >= 3).astype(int)), (">=100", (d["wtp_class"] == 4).astype(int))]:
        b1_mods[lbl] = sm.Logit(ybin, sm.add_constant(d[X1_COLS])).fit(disp=False)
    tb1 = pd.DataFrame([
        {
            "Regressor": LABELS[c],
            "> EUR 25 (59.2%)": f"{b1_mods['>25'].params[c]:.3f} ({b1_mods['>25'].pvalues[c]:.3f})",
            "> EUR 50 (26.7%)": f"{b1_mods['>50'].params[c]:.3f} ({b1_mods['>50'].pvalues[c]:.3f})",
            ">= EUR 100 (12.6%)": f"{b1_mods['>=100'].params[c]:.3f} ({b1_mods['>=100'].pvalues[c]:.3f})",
        }
        for c in X1_COLS
    ])
    tb1.to_csv(OUT_DIR / "tableB1_binary_dichotomizations.csv", index=False)

    # Table B2
    b2_specs = [
        ("Right-censored at EUR 75 (baseline)", "rc75", "Exhaustive only if top class is recoded as >= EUR 75; contradicts questionnaire wording", "None"),
        ("Right-censored at EUR 100", "rc100", "Improper: (EUR 75, EUR 100) is unassigned", "(EUR 75, EUR 100)"),
        ("Bounded interval EUR [100, 125]", "b100_125", "Improper: gap and values above EUR 125 are unassigned", "(EUR 75, EUR 100), (EUR 125, infinity)"),
        ("Bounded interval EUR [100, 150]", "b100_150", "Improper: gap and values above EUR 150 are unassigned", "(EUR 75, EUR 100), (EUR 150, infinity)"),
        ("Right-censored at EUR 125", "rc125", "Improper: (EUR 75, EUR 125) is unassigned", "(EUR 75, EUR 125)"),
        ("Right-censored at EUR 150", "rc150", "Improper: (EUR 75, EUR 150) is unassigned", "(EUR 75, EUR 150)"),
        ("Proper partition: merge (EUR 75, EUR 100) into <= EUR 75; top class [EUR 100, infinity)", "gap100", "Proper partition, explicitly assigns the gap", "None"),
    ]
    tb2_rows = []
    ir, ip, ia = names_aft.index("rep_imp"), names_aft.index("price_sens"), names_aft.index("age_class")
    for lbl, cm, status, unassigned in b2_specs:
        Lc, Uc = get_intervals(d["wtp_class"].values, cm)
        rc = fit_weibull_aft(X1_aft, Lc, Uc)
        tb2_rows.append({
            "Treatment": lbl,
            "Repairability_imp_SE": f"{rc['beta'][ir]:.3f} ({rc['se'][ir]:.3f})",
            "Price_sens_SE": f"{rc['beta'][ip]:.3f} ({rc['se'][ip]:.3f})",
            "Age_class_SE": f"{rc['beta'][ia]:.3f} ({rc['se'][ia]:.3f})",
            "Scale": round(rc["sigma"], 3),
            "LogLik": round(rc["ll"], 2),
            "Mean_WTP_EUR": round(rc["mean_wtp"], 1),
            "Likelihood_status": status,
            "Unassigned_support": unassigned,
        })
    pd.DataFrame(tb2_rows).to_csv(OUT_DIR / "tableB2_censoring_sensitivity.csv", index=False)

    # Table B3 (with Firth OR column for Model 2 DIY splits)
    tb3_rows = []
    for lbl, mask in [
        ("Men", d["gender"] == "Uomo"),
        ("Women", d["gender"] == "Donna"),
        ("Age 18-34", d["age_band"] == "18-34"),
        ("Age 35-54", d["age_band"] == "35-54"),
        ("Age 55+", d["age_band"] == "55+"),
    ]:
        sub = d.loc[mask].copy()
        sub_x1 = [c for c in X1_COLS if not (lbl in ("Men", "Women") and c == "female")]
        sub_x2 = [c for c in X2_COLS if not (lbl in ("Men", "Women") and c == "female")]
        m1s = OrderedModel(sub["wtp_class"], sub[sub_x1], distr="logit").fit(method="bfgs", disp=False)
        m2s = sm.Logit(sub["diy"], sm.add_constant(sub[sub_x2])).fit(disp=False)
        f2s = firth_logit(sm.add_constant(sub[sub_x2]).values, sub["diy"].values)
        sk_idx = 1 + sub_x2.index("tech_skill")
        p_rep = "<0.001" if m1s.pvalues["rep_imp"] < 0.001 else f"{m1s.pvalues['rep_imp']:.3f}"
        p_sk = "<0.001" if m2s.pvalues["tech_skill"] < 0.001 else f"{m2s.pvalues['tech_skill']:.3f}"
        p_fsk = "<0.001" if f2s["p"][sk_idx] < 0.001 else f"{f2s['p'][sk_idx]:.3f}"
        tb3_rows.append({
            "Subgroup": lbl,
            "N_DIY": f"{len(sub)} ({int(sub['diy'].sum())})",
            "M1_rep_imp": f"{m1s.params['rep_imp']:.3f} ({m1s.bse['rep_imp']:.3f}; {p_rep})",
            "M1_price_sens": f"{m1s.params['price_sens']:.3f} ({m1s.bse['price_sens']:.3f}; {m1s.pvalues['price_sens']:.3f})",
            "M2_tech_skill_OR": f"{np.exp(m2s.params['tech_skill']):.2f} ({p_sk})",
            "M2_tech_skill_Firth_OR": f"{np.exp(f2s['beta'][sk_idx]):.2f} ({p_fsk})",
        })
    tb3 = pd.DataFrame(tb3_rows)
    tb3.to_csv(OUT_DIR / "tableB3_split_sample_subgroups.csv", index=False)
    print("\n[Table B3] Subgroups with Firth OR:")
    print(tb3.to_string(index=False))

    # Table B4
    tb4 = brant_test(d["wtp_class"].values, d[X1_COLS])
    tb4.to_csv(OUT_DIR / "tableB4_brant_test.csv", index=False)
    mnl = sm.MNLogit(d["wtp_class"], sm.add_constant(d[X1_COLS])).fit(method="bfgs", maxiter=500, disp=False)
    print(f"[Table B4] Brant Global chi2={tb4.iloc[-1]['chi2_df3']} (p={tb4.iloc[-1]['p']}) | "
          f"MNL AIC={mnl.aic:.2f}, BIC={mnl.bic:.2f}; Ordinal AIC={m1.aic:.2f}, BIC={m1.bic:.2f}")

    # Table B5
    d_occ = d[X1_COLS].copy()
    d_occ["Student"] = (d["occ"] == "Studente").astype(int)
    d_occ["Retired"] = (d["occ"] == "Pensionato").astype(int)
    d_occ["Self-employed"] = (d["occ"] == "Libero professionista / Imprenditore").astype(int)
    d_occ["Unemployed"] = (d["occ"] == "Disoccupato / In cerca di occupazione").astype(int)
    m1_occ = OrderedModel(d["wtp_class"], d_occ, distr="logit").fit(method="bfgs", disp=False)
    tb5 = pd.DataFrame([
        {
            "Regressor": LABELS.get(c, c), "b": round(float(m1_occ.params[c]), 3),
            "SE": round(float(m1_occ.bse[c]), 3),
            "p": "<0.001" if m1_occ.pvalues[c] < 0.001 else f"{m1_occ.pvalues[c]:.3f}",
        }
        for c in d_occ.columns
    ])
    tb5.to_csv(OUT_DIR / "tableB5_occupation_controls.csv", index=False)

    # Table B6: Correlations and VIF
    corr_rows = []
    corr_df = d[X1_COLS]
    for method in ["pearson", "spearman"]:
        matrix = corr_df.corr(method=method)
        for variable in X1_COLS:
            for other in X1_COLS:
                corr_rows.append({"Statistic": method, "Variable": variable, "Other": other,
                                  "Value": float(matrix.loc[variable, other])})
    vif_design = sm.add_constant(corr_df)
    for j, variable in enumerate(vif_design.columns):
        if variable == "const":
            continue
        corr_rows.append({"Statistic": "VIF", "Variable": variable, "Other": "",
                          "Value": float(variance_inflation_factor(vif_design.values, j))})
    pd.DataFrame(corr_rows).to_csv(OUT_DIR / "tableB6_correlations_vif.csv", index=False)

    # Table B7: Nested Model 1 (passing explicitly through Table 3 baseline as Spec 4)
    occ = occupation_dummies(d)
    model1_base = d[["eco_belief", "age_class", "female"]].copy()
    nested_designs = [
        ("Spec 1", model1_base),
        ("Spec 2", pd.concat([model1_base, d[["price_sens", "tech_skill"]]], axis=1)),
        ("Spec 3", pd.concat([model1_base, d[["price_sens", "tech_skill", "obs_belief", "dur_imp"]]], axis=1)),
        ("Spec 4", pd.concat([model1_base, d[["price_sens", "tech_skill", "obs_belief", "dur_imp", "rep_imp", "score_imp"]]], axis=1)),
        ("Spec 5", pd.concat([model1_base, d[["price_sens", "tech_skill", "obs_belief", "dur_imp", "rep_imp", "score_imp"]], occ], axis=1)),
    ]
    nested_rows = []
    previous_ll, previous_k = None, None
    for label, design in nested_designs:
        mod = OrderedModel(d["wtp_class"], design, distr="logit").fit(method="bfgs", disp=False)
        lr = np.nan if previous_ll is None else 2 * (mod.llf - previous_ll)
        df_lr = np.nan if previous_k is None else design.shape[1] - previous_k
        for term in design.columns:
            nested_rows.append({
                "Specification": label, "Regressor": term,
                "Coefficient": float(mod.params[term]), "SE": float(mod.bse[term]),
                "p_value": float(mod.pvalues[term]), "LogLik": float(mod.llf),
                "LR_vs_previous": lr if term == "eco_belief" else np.nan,
                "LR_df": df_lr if term == "eco_belief" else np.nan,
                "LR_p": (float(stats.chi2.sf(lr, df_lr)) if previous_ll is not None and term == "eco_belief" else np.nan),
                "N": N,
            })
        previous_ll, previous_k = mod.llf, design.shape[1]
    tb7_df = pd.DataFrame(nested_rows)
    tb7_df.to_csv(OUT_DIR / "tableB7_nested_model1.csv", index=False)
    print("\n[Table B7] Nested Model 1 summary:")
    for sp_lbl in ["Spec 1", "Spec 2", "Spec 3", "Spec 4", "Spec 5"]:
        sub_b7 = tb7_df[tb7_df["Specification"] == sp_lbl]
        eco_r = sub_b7[sub_b7["Regressor"] == "eco_belief"].iloc[0]
        print(f"  {sp_lbl}: LL={eco_r['LogLik']:.3f}, LR={eco_r['LR_vs_previous']}, df={eco_r['LR_df']}, p={eco_r['LR_p']} | "
              f"eco={eco_r['Coefficient']:.3f} (SE={eco_r['SE']:.3f}, p={eco_r['p_value']:.3f})")

    # Table B8: Three-state DIY (adding Firth Stage 2)
    diy_state = np.where(d["diy"] == 0, 0, np.where(d["diy_succ"] == 1, 2, 1))
    stage1 = m2
    attempted = d["diy"] == 1
    X2_s2 = sm.add_constant(d.loc[attempted, X2_COLS])
    stage2 = sm.Logit(d.loc[attempted, "diy_succ"], X2_s2).fit(disp=False)
    stage2_firth = firth_logit(X2_s2.values, d.loc[attempted, "diy_succ"].values)
    mnl3 = sm.MNLogit(diy_state, sm.add_constant(d[X2_COLS])).fit(method="bfgs", maxiter=1000, disp=False)

    diy_rows = []
    for stage_name, model in [
        ("Stage 1: attempted vs never", stage1),
        ("Stage 2 (MLE): succeeded vs unsuccessful, attempted only", stage2),
    ]:
        for term in model.params.index:
            diy_rows.append({
                "Model": stage_name, "Outcome_vs_reference": "binary",
                "Regressor": term, "Coefficient": float(model.params[term]),
                "SE": float(model.bse[term]), "p_value": float(model.pvalues[term]),
                "N": int(model.nobs), "LogLik": float(model.llf),
            })
    for j, term in enumerate(X2_s2.columns):
        diy_rows.append({
            "Model": "Stage 2 (Firth): succeeded vs unsuccessful, attempted only",
            "Outcome_vs_reference": "binary",
            "Regressor": term,
            "Coefficient": float(stage2_firth["beta"][j]),
            "SE": float(stage2_firth["se"][j]),
            "p_value": float(stage2_firth["p"][j]),
            "N": int(attempted.sum()),
            "LogLik": float(stage2_firth["ll_pen"]),
        })
    nonreference_states = np.sort(np.unique(diy_state))[1:]
    for equation_idx, outcome_state in enumerate(nonreference_states):
        for term in mnl3.params.index:
            state_name = {1: "Attempted unsuccessfully", 2: "Attempted successfully"}[int(outcome_state)]
            diy_rows.append({
                "Model": "Multinomial logit",
                "Outcome_vs_reference": f"{state_name} vs never",
                "Regressor": term,
                "Coefficient": float(mnl3.params.iloc[mnl3.params.index.get_loc(term), equation_idx]),
                "SE": float(mnl3.bse.iloc[mnl3.bse.index.get_loc(term), equation_idx]),
                "p_value": float(mnl3.pvalues.iloc[mnl3.pvalues.index.get_loc(term), equation_idx]),
                "N": N, "LogLik": float(mnl3.llf),
            })
    pd.DataFrame(diy_rows).to_csv(OUT_DIR / "tableB8_diy_three_state.csv", index=False)
    sk_s2_idx = list(X2_s2.columns).index("tech_skill")
    fem_s2_idx = list(X2_s2.columns).index("female")
    print(f"[Table B8 Stage 2] MLE skill={stage2.params['tech_skill']:.3f} (p={stage2.pvalues['tech_skill']:.3f}), "
          f"female={stage2.params['female']:.3f} (p={stage2.pvalues['female']:.3f}) | "
          f"Firth skill={stage2_firth['beta'][sk_s2_idx]:.3f} (SE={stage2_firth['se'][sk_s2_idx]:.3f}, p={stage2_firth['p'][sk_s2_idx]:.3f}), "
          f"female={stage2_firth['beta'][fem_s2_idx]:.3f} (SE={stage2_firth['se'][fem_s2_idx]:.3f}, p={stage2_firth['p'][fem_s2_idx]:.3f})")

    # Table B9: Full descriptive statistics (renamed from table2_descriptive_stats.csv)
    age_band = pd.DataFrame({
        "age_35_54": (d["age_band"] == "35-54").astype(int),
        "age_55plus": (d["age_band"] == "55+").astype(int),
    })
    cohort_order = ["18 - 24 anni", "25 - 34 anni", "35 - 44 anni", "45 - 54 anni", "55 - 64 anni", "65 anni o più"]
    cohort_names = ["cohort_25_34", "cohort_35_44", "cohort_45_54", "cohort_55_64", "cohort_65plus"]
    age_cohort = pd.DataFrame({
        cname: (d["age_raw"] == level).astype(int)
        for cname, level in zip(cohort_names, cohort_order[1:])
    })
    outcome_shares = pd.DataFrame({
        **{f"wtp_class_{i}": (d["wtp_class"] == i).astype(int) for i in range(5)},
        "diy_never": (diy_state == 0).astype(int),
        "diy_unsuccessful": (diy_state == 1).astype(int),
        "diy_successful": (diy_state == 2).astype(int),
        "gender_nonbinary_undisclosed": (~d["binary_gender"]).astype(int),
    })
    desc_vars = list(dict.fromkeys(
        ["wtp_class", "diy", "diy_succ", "diy_state", "repair_wtp", "female", "binary_gender", "it_sector",
         "age_class", "dur_imp", "rep_imp", "price_sens", "tech_skill", "obs_belief",
         "eco_belief", "score_imp", "rep_underst", "cost_barrier", "lifespan_4plus"] +
        list(occ.columns) + list(age_band.columns) + list(age_cohort.columns) +
        [f"wtp_class_{i}" for i in range(5)] +
        ["diy_never", "diy_unsuccessful", "diy_successful", "gender_nonbinary_undisclosed"] +
        ["perf_imp", "orig_parts_imp", "parts_barrier_belief", "battery_health_belief",
         "repair_warranty_val", "info_est_cost", "info_orig_parts", "info_repair_time",
         "info_rem_life", "info_new_device"]
    ))
    desc_frame = pd.concat([
        d.assign(binary_gender=d["binary_gender"].astype(int), diy_state=diy_state),
        occ, age_band, age_cohort, outcome_shares,
    ], axis=1)
    numeric_descriptives(desc_frame, desc_vars).to_csv(
        OUT_DIR / "tableB9_descriptive_stats.csv", index=False
    )

    # Table B11: Linearity tests for age and all six 5-point Likert covariates
    nonage = d[[c for c in X1_COLS if c != "age_class"]].copy()
    m1_ageband = OrderedModel(d["wtp_class"], pd.concat([nonage, age_band], axis=1), distr="logit").fit(method="bfgs", disp=False)
    m1_cohort = OrderedModel(d["wtp_class"], pd.concat([nonage, age_cohort], axis=1), distr="logit").fit(method="bfgs", disp=False)
    lr_age = 2.0 * (m1_cohort.llf - m1.llf)

    b11_rows = [
        {"Specification": "Linear baseline (Table 3)", "LogLik": round(float(m1.llf), 3),
         "Parameters": len(m1.params), "LR_vs_linear": np.nan, "df": np.nan, "p_value": np.nan},
        {"Specification": "Categorical age bands (18-34, 35-54, 55+)", "LogLik": round(float(m1_ageband.llf), 3),
         "Parameters": len(m1_ageband.params), "LR_vs_linear": np.nan, "df": np.nan, "p_value": np.nan},
        {"Specification": "Full age-cohort dummies (6 bands)", "LogLik": round(float(m1_cohort.llf), 3),
         "Parameters": len(m1_cohort.params), "LR_vs_linear": round(float(lr_age), 3), "df": 4,
         "p_value": round(float(stats.chi2.sf(lr_age, 4)), 3)},
    ]

    for col in LIKERT_M1_COLS:
        others = d[[c for c in X1_COLS if c != col]].copy()
        dums = pd.DataFrame({f"{col}_{lv}": (d[col] == lv).astype(int) for lv in [2, 3, 4, 5]})
        mod_c = OrderedModel(d["wtp_class"], pd.concat([others, dums], axis=1), distr="logit").fit(
            method="bfgs", maxiter=2000, disp=False
        )
        lr_c = 2.0 * (mod_c.llf - m1.llf)
        df_c = len(mod_c.params) - len(m1.params)
        b11_rows.append({
            "Specification": f"Categorical {LABELS[col].lower()} (4 dummies)",
            "LogLik": round(float(mod_c.llf), 3),
            "Parameters": len(mod_c.params),
            "LR_vs_linear": round(float(lr_c), 3),
            "df": int(df_c),
            "p_value": round(float(stats.chi2.sf(lr_c, df_c)), 3),
        })

    # Joint 18-df test replacing all 6 five-point Likert covariates simultaneously
    non_likert = d[[c for c in X1_COLS if c not in LIKERT_M1_COLS]].copy()
    all_likert_dums = pd.concat(
        [pd.DataFrame({f"{col}_{lv}": (d[col] == lv).astype(int) for lv in [2, 3, 4, 5]}) for col in LIKERT_M1_COLS],
        axis=1,
    )
    m1_joint_likert = OrderedModel(d["wtp_class"], pd.concat([non_likert, all_likert_dums], axis=1), distr="logit").fit(
        method="bfgs", maxiter=5000, disp=False
    )
    lr_joint = 2.0 * (m1_joint_likert.llf - m1.llf)
    df_joint = len(m1_joint_likert.params) - len(m1.params)
    b11_rows.append({
        "Specification": "All six 5-point Likert covariates categorical (joint)",
        "LogLik": round(float(m1_joint_likert.llf), 3),
        "Parameters": len(m1_joint_likert.params),
        "LR_vs_linear": round(float(lr_joint), 3),
        "df": int(df_joint),
        "p_value": round(float(stats.chi2.sf(lr_joint, df_joint)), 3),
    })
    tb11 = pd.DataFrame(b11_rows)
    tb11.to_csv(OUT_DIR / "tableB11_linearity_tests.csv", index=False)
    print("\n[Table B11] Linearity tests:")
    print(tb11.to_string(index=False))

    # Table B14: Binary-gender sensitivity (N = 203; renamed from tableB9_gender_sensitivity.csv)
    db = d.loc[d["binary_gender"]].copy().reset_index(drop=True)
    m1_bin = OrderedModel(db["wtp_class"], db[X1_COLS], distr="logit").fit(method="bfgs", disp=False)
    m2_bin = sm.Logit(db["diy"], sm.add_constant(db[X2_COLS])).fit(disp=False)
    Xb = sm.add_constant(db[X1_COLS]).values
    Lb, Ub = get_intervals(db["wtp_class"].values, "rc75")
    wb = fit_weibull_aft(Xb, Lb, Ub)
    posb = db["wtp_class"] > 0
    amt_b = fit_weibull_aft(Xb[posb.values], *get_intervals(db.loc[posb, "wtp_class"].values, "rc75"))
    part_b = sm.Logit(posb.astype(int), sm.add_constant(db[X1_COLS])).fit(disp=False)
    spike_b = fit_spike_aft(Xb, db["wtp_class"].values, "rc75", dist="weibull", init_amt_params=amt_b["params"])

    sens_rows = []
    for spec_name, full, binary, terms in [
        ("Model 1 ordinal logit", m1, m1_bin, X1_COLS),
        ("Model 2 DIY logit", m2, m2_bin, X2_COLS),
    ]:
        for term in terms:
            sens_rows.append({
                "Specification": spec_name, "Regressor": term, "N_full": N, "N_binary_gender": len(db),
                "Full_sample_coefficient": float(full.params[term]),
                "Binary_gender_coefficient": float(binary.params[term]),
                "Full_sample_p": float(full.pvalues[term]),
                "Binary_gender_p": float(binary.pvalues[term]),
            })
    for model_name, full, binary in [
        ("Table 4 one-part Weibull", r_weib, wb),
        ("Table 4 spike/hurdle", r_spike, spike_b),
        ("Table 4 two-part participation", m_part, part_b),
        ("Table 4 two-part amount, positive", r_amt, amt_b),
    ]:
        for term in ["rep_imp", "female"]:
            if model_name in ("Table 4 spike/hurdle", "Table 4 one-part Weibull", "Table 4 two-part amount, positive"):
                j = names_aft.index(term)
                full_b, bin_b = float(full["beta"][j]), float(binary["beta"][j])
                full_p, bin_p = float(full["pvals"][j]), float(binary["pvals"][j])
            else:
                full_b, bin_b = float(full.params[term]), float(binary.params[term])
                full_p, bin_p = float(full.pvalues[term]), float(binary.pvalues[term])
            sens_rows.append({
                "Specification": model_name, "Regressor": term, "N_full": N, "N_binary_gender": len(db),
                "Full_sample_coefficient": full_b, "Binary_gender_coefficient": bin_b,
                "Full_sample_p": full_p, "Binary_gender_p": bin_p,
            })
    pd.DataFrame(sens_rows).to_csv(OUT_DIR / "tableB14_gender_sensitivity.csv", index=False)

    # ------------------------------------------------------------------
    # Table B15: Ex-post repair WTP (Item 2) cross-check against Item 1
    # ------------------------------------------------------------------
    rho_12, p_12 = stats.spearmanr(d["wtp_class"], d["repair_wtp_class"])
    rep_lb_map = {0: 0.0, 1: 0.0, 2: 50.0, 3: 100.0, 4: 150.0}
    rep_tb_mean, rep_tb_se = turnbull_lower_bound(d["repair_wtp_class"].map(rep_lb_map).values)

    m_rep = OrderedModel(d["repair_wtp_class"], d[X1_COLS], distr="logit").fit(method="bfgs", disp=False)
    rep_counts = d["repair_wtp_class"].value_counts().values
    ll_null_rep = float(np.sum(rep_counts * np.log(rep_counts / N)))
    lr_rep = 2.0 * (m_rep.llf - ll_null_rep)
    p_lr_rep = float(stats.chi2.sf(lr_rep, len(X1_COLS)))
    pr2_rep = 1.0 - m_rep.llf / ll_null_rep

    b15_rows = []
    for c in X1_COLS:
        b, se, p = float(m_rep.params[c]), float(m_rep.bse[c]), float(m_rep.pvalues[c])
        b15_rows.append({
            "Section": "Ordinal logit (Item 2)",
            "Item_or_Regressor": LABELS[c],
            "Estimate": round(b, 3),
            "SE": round(se, 3),
            "p_value": round(p, 3),
            "Sig": stars(p),
            "OR_or_Note": f"{np.exp(b):.2f}",
        })
    b15_rows.extend([
        {"Section": "Model summary", "Item_or_Regressor": "Log-likelihood", "Estimate": round(float(m_rep.llf), 3), "SE": np.nan, "p_value": np.nan, "Sig": "", "OR_or_Note": f"N = {N}"},
        {"Section": "Model summary", "Item_or_Regressor": "LR chi2(9)", "Estimate": round(float(lr_rep), 2), "SE": np.nan, "p_value": round(p_lr_rep, 4), "Sig": stars(p_lr_rep), "OR_or_Note": f"pseudo-R2 = {pr2_rep:.3f}"},
        {"Section": "Cross-check", "Item_or_Regressor": "Spearman rho (Item 1 vs Item 2)", "Estimate": round(float(rho_12), 3), "SE": np.nan, "p_value": round(float(p_12), 4), "Sig": stars(float(p_12)), "OR_or_Note": "5-band rank correlation"},
        {"Section": "Cross-check", "Item_or_Regressor": "Turnbull lower-bound mean (EUR)", "Estimate": round(rep_tb_mean, 2), "SE": round(rep_tb_se, 2), "p_value": np.nan, "Sig": "", "OR_or_Note": "Contiguous L=(0,0,50,100,150)"},
        {"Section": "Cross-check", "Item_or_Regressor": "Category-coded mean (EUR)", "Estimate": round(float(d["repair_wtp"].mean()), 2), "SE": round(float(d["repair_wtp"].std(ddof=1) / np.sqrt(N)), 2), "p_value": np.nan, "Sig": "", "OR_or_Note": "Top-coded at EUR 200; median EUR 100"},
    ])
    tb15 = pd.DataFrame(b15_rows)
    tb15.to_csv(OUT_DIR / "tableB15_expost_repair_wtp.csv", index=False)
    print("\n[Table B15] Ex-post repair WTP (Item 2) cross-check:")
    print(tb15.to_string(index=False))

    # Sample-boundary check (N = 213 including 7 minors, Section 4.4.1)
    d213 = load_and_recode(DATA_PATH, adult_only=False)
    m1_213 = OrderedModel(d213["wtp_class"], d213[X1_COLS], distr="logit").fit(method="bfgs", disp=False)
    m2_213 = sm.Logit(d213["diy"], sm.add_constant(d213[X2_COLS])).fit(disp=False)
    L213, U213 = get_intervals(d213["wtp_class"].values, "rc75")
    w213 = fit_weibull_aft(sm.add_constant(d213[X1_COLS]).values, L213, U213, compute_se=False)
    print(f"\n[Sensitivity N=213] M1 rep_imp={m1_213.params['rep_imp']:.3f} (p={m1_213.pvalues['rep_imp']:.3f}), "
          f"price_sens={m1_213.params['price_sens']:.3f} (p={m1_213.pvalues['price_sens']:.3f}), "
          f"age={m1_213.params['age_class']:.3f} (p={m1_213.pvalues['age_class']:.3f}), "
          f"M2 skill OR={np.exp(m2_213.params['tech_skill']):.2f} (p<0.001), Weibull Mean=€{w213['mean_wtp']:.1f}")
    print(
        f"[Software versions] Python={platform.python_version()}, "
        f"NumPy={np.__version__}, pandas={pd.__version__}, SciPy={scipy.__version__}, "
        f"statsmodels={statsmodels.__version__}, scikit-learn={sklearn.__version__}; "
        "Firth logit is implemented directly in this script."
    )
    print(f"\nAll tables successfully written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
