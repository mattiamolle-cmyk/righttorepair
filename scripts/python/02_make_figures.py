#!/usr/bin/env python3
"""
Figure Generation Script (Python)
=================================
Generates three publication-ready figures (300 DPI) from the adult analytic sample (N = 206):
  1. fig1_wtp_and_barriers.png  : Out-of-warranty repair barriers & WTP premium distribution
  2. fig2_diy_skill_gradient.png: DIY repair attempt rate across technical skill (1–10)
  3. fig3_model1_coefficients.png: Model 1 ordinal logit log-odds (Unweighted vs ISTAT Raking A)

Usage:
    python scripts/python/02_make_figures.py
"""

from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.miscmodels.ordinal_model import OrderedModel

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw" / "survey_responses_anonymized.csv"
FIG_DIR = ROOT / "output" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Load helpers directly from 01_replicate_all.py
spec = importlib.util.spec_from_file_location("rep", Path(__file__).resolve().parent / "01_replicate_all.py")
rep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rep)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
})


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def main():
    d = rep.load_and_recode(DATA_PATH, adult_only=True)
    N = len(d)

    # ------------------------------------------------------------------
    # Figure 1: Out-of-warranty barriers & Stated WTP premium distribution
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)

    # Panel A: Primary obstacle
    obs_map = {
        "Il costo della riparazione è troppo vicino al prezzo del nuovo.": "Quote close to\nnew device price",
        "Paura che la riparazione comprometta altre funzioni (es. impermeabilità).": "Functional risk",
        "Tempi di attesa troppo lunghi per riavere il dispositivo.": "Waiting times",
        "Non mi fido dei centri di riparazione non ufficiali.": "Distrust of\nindependent shops",
        "Mancanza di pezzi di ricambio reperibili.": "Parts availability",
        "Preferisco comunque avere il modello più recente.": "Prefer newer model",
    }
    obs_counts = d["obstacle"].map(obs_map).value_counts()
    obs_pct = 100 * obs_counts / N
    colors_a = ["#1B4F72"] + ["#95A5A6"] * (len(obs_pct) - 1)
    y_pos = np.arange(len(obs_pct))[::-1]
    axes[0].barh(y_pos, obs_pct.values, color=colors_a, height=0.62)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(obs_pct.index, fontsize=9)
    axes[0].set_xlabel("Share of adult respondents (%)")
    axes[0].set_xlim(0, 96)
    axes[0].set_title("A. Primary Barrier to Out-of-Warranty Repair", fontweight="bold", loc="left", pad=10)
    for y, v in zip(y_pos, obs_pct.values):
        axes[0].text(v + 1.5, y, f"{v:.1f}%", va="center", fontsize=8.8, fontweight="bold" if v > 50 else "normal")

    # Panel B: Stated WTP premium distribution
    table4 = pd.read_csv(rep.OUT_DIR / "table4_interval_and_spike_wtp.csv")
    tb2b = pd.read_csv(rep.OUT_DIR / "tableB2b_distributional_turnbull.csv")
    mean_row_rc75 = table4.loc[
        table4["Regressor"] == "Mean WTP, rc75 (EUR; individual average)"
    ].iloc[0]
    mean_row_gap = table4.loc[
        table4["Regressor"] == "Mean WTP, gap100 (EUR; individual average)"
    ].iloc[0]
    mean_one_part_rc75 = float(mean_row_rc75["One_part_Weibull"])
    mean_spike_rc75 = float(mean_row_rc75["Spike_single_index"])
    mean_spike_gap100 = float(mean_row_gap["Spike_single_index"])
    tb_rc75 = float(
        tb2b.loc[
            (tb2b["Coding"] == "rc75") & (tb2b["Model_family"] == "Turnbull (nonparametric)"),
            "Mean_WTP_EUR",
        ].iloc[0]
    )
    tb_gap100 = float(
        tb2b.loc[
            (tb2b["Coding"] == "gap100") & (tb2b["Model_family"] == "Turnbull (nonparametric)"),
            "Mean_WTP_EUR",
        ].iloc[0]
    )
    wtp_labels = ["€0", "≤ €25", "≤ €50", "≤ €75", "≥ €100"]
    wtp_counts = d["wtp_class"].value_counts().sort_index().values
    wtp_pct = 100 * wtp_counts / N
    x_pos = np.arange(len(wtp_labels))
    bars = axes[1].bar(x_pos, wtp_pct, color=["#7F8C8D", "#5DADE2", "#2E86C1", "#21618C", "#1B4F72"], width=0.62)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(wtp_labels)
    axes[1].set_ylabel("Share of adult respondents (%)")
    axes[1].set_xlabel("Stated upfront premium class (on a €500 device)")
    axes[1].set_ylim(0, 50)
    axes[1].set_title("B. Stated Premium for Certified Repairability", fontweight="bold", loc="left", pad=10)
    for bar, v, cnt in zip(bars, wtp_pct, wtp_counts):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.1f}%\n(n={cnt})", ha="center", va="bottom", fontsize=8.2)
    axes[1].text(
        0.98, 0.97,
        f"Turnbull LB: €{tb_rc75:.1f} (rc75) / €{tb_gap100:.1f} (gap100)\n"
        f"Weibull Spike: €{mean_spike_rc75:.1f} (rc75) / €{mean_spike_gap100:.1f} (gap100)\n"
        f"Weibull 1-part: €{mean_one_part_rc75:.1f} (rc75)",
        transform=axes[1].transAxes, ha="right", va="top",
        fontsize=7.6, bbox=dict(boxstyle="round,pad=0.35", fc="#F4F6F7", ec="#BDC3C7"),
    )

    fig.suptitle(f"Descriptive Evidence: Limit-Pricing Barrier and Compressed WTP Premium (N = {N})", fontsize=11.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_wtp_and_barriers.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: DIY repair attempt rate across self-assessed technical skill (1–10)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.6, 4.5), dpi=300)
    skills = np.arange(1, 11)
    rates, lo_err, hi_err, ns = [], [], [], []
    for s in skills:
        sub = d[d["tech_skill"] == s]
        k, n = int(sub["diy"].sum()), len(sub)
        p = k / n if n > 0 else np.nan
        lo, hi = wilson_ci(k, n)
        rates.append(100 * p)
        lo_err.append(100 * (p - lo))
        hi_err.append(100 * (hi - p))
        ns.append(n)

    # Fitted univariate logit curve for visual reference
    m_uni = sm.Logit(d["diy"], sm.add_constant(d[["tech_skill"]])).fit(disp=False)
    grid = np.linspace(1, 10, 200)
    pred = 100 * m_uni.predict(sm.add_constant(pd.DataFrame({"tech_skill": grid})))

    ax.plot(grid, pred, color="#1B4F72", linewidth=2.2, label="Fitted logit curve (univariate)")
    ax.errorbar(
        skills, rates, yerr=[lo_err, hi_err], fmt="o", color="#C0392B", ecolor="#95A5A6",
        elinewidth=1.3, capsize=3.5, markersize=6.5, label="Observed DIY share (95% Wilson CI)"
    )
    for s, n in zip(skills, ns):
        ax.text(s, -6.5, f"n={n}", ha="center", va="top", fontsize=7.8, color="#555555")

    ax.set_xticks(skills)
    ax.set_ylim(-14, 108)
    ax.set_xlabel("Self-assessed technical skill (1–10 scale)")
    ax.set_ylabel("Share having attempted DIY repair (%)")
    ax.set_title(f"Capability Stratification in Autonomous Repair (N = {N})", fontweight="bold", loc="left", pad=10)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_diy_skill_gradient.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Model 1 Ordinal Logit Coefficients (Unweighted vs ISTAT Raking A)
    # ------------------------------------------------------------------
    m1 = OrderedModel(d["wtp_class"], d[rep.X1_COLS], distr="logit").fit(method="bfgs", disp=False)
    wA, _ = rep.compute_raking_weights(d, 0.517, {"18-34": 0.209, "35-54": 0.346, "55+": 0.445})
    m1_A = rep.fit_weighted_polr(d["wtp_class"].values, d[rep.X1_COLS], wA)

    order = ["rep_imp", "score_imp", "dur_imp", "obs_belief", "eco_belief", "tech_skill", "age_class", "price_sens", "female"]
    labels = [rep.LABELS[c] for c in order]
    b_unw = [float(m1.params[c]) for c in order]
    se_unw = [float(m1.bse[c]) for c in order]
    b_rk = [float(m1_A[c][0]) for c in order]
    se_rk = [float(m1_A[c][1]) for c in order]

    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=300)
    y = np.arange(len(order))[::-1]
    offset = 0.16
    ax.axvline(0, color="#7F8C8D", linestyle="--", linewidth=1.0)
    ax.errorbar(b_unw, y + offset, xerr=1.96 * np.array(se_unw), fmt="o", color="#1B4F72",
                capsize=3.5, markersize=6, linewidth=1.6, label="Unweighted ML (Table 3)")
    ax.errorbar(b_rk, y - offset, xerr=1.96 * np.array(se_rk), fmt="s", color="#D35400",
                capsize=3.5, markersize=5.5, linewidth=1.6, label="ISTAT Raking A (Table 6)")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Ordinal logit coefficient (log-odds) with 95% confidence interval")
    ax.set_title(f"Correlates of Stated WTP Premium: Unweighted vs. ISTAT-Weighted (N = {N})", fontweight="bold", loc="left", pad=30)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    plt.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(FIG_DIR / "fig3_model1_coefficients.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    print(f"Successfully generated 3 figures in: {FIG_DIR}")


if __name__ == "__main__":
    main()
