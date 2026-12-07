"""
Generate Supplementary Figure S2: External EEG-EMG Validation in Cho2017 (N = 52).
  Panel A: Strict EMG-screened & 20-trial/hand matched (n = 50) 2x2 Task x Metric
           crossover scores in S1, M1, and C3/C4 CSD (dots + mean + 95% t CI).
  Panel B: External validation of trait resting M1 mu power (standalone eyes-open rest, 66.0-66.5 s)
           predicting MI M1 periodic mu lateralization (N = 52, r = -0.573, p = 8.95e-6).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import ttest_rel, pearsonr, linregress, t as student_t
from statsmodels.stats.multitest import multipletests

from figure_exports import export_figure
from paths_config import project_path

FIG_DIR = project_path("figures")
CSV_PATH = project_path("phase5_cho2017_emg_validation.csv")
os.makedirs(FIG_DIR, exist_ok=True)

C_ME = "#E64B35"
C_MI = "#3C5488"
C_AUX = "#00A087"
C_ZERO = "#7A828E"


def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#2F3542",
        "xtick.color": "#2F3542",
        "ytick.color": "#2F3542",
        "text.color": "#1E242B",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "dejavusans",
    })


def crossover_scores(df, roi, mi_tag):
    me_e = df[f"ME_{roi}_Lat_exp"].to_numpy()
    mi_e = df[f"{mi_tag}_{roi}_Lat_exp"].to_numpy()
    me_m = -df[f"ME_{roi}_Lat_mu"].to_numpy()
    mi_m = -df[f"{mi_tag}_{roi}_Lat_mu"].to_numpy()
    e_sd = np.concatenate([me_e, mi_e]).std(ddof=1)
    m_sd = np.concatenate([me_m, mi_m]).std(ddof=1)
    return (me_e - mi_e) / e_sd - (me_m - mi_m) / m_sd


def fmt_p(p):
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10 ** exp)
        return rf"$p_{{\mathrm{{FDR}}}} = {mant:.2f} \times 10^{{{exp}}}$"
    return rf"$p_{{\mathrm{{FDR}}}} = {p:.3f}$" if p >= 0.01 else rf"$p_{{\mathrm{{FDR}}}} = {p:.4f}$"


def main():
    apply_style()
    df = pd.read_csv(CSV_PATH)
    d50 = df[df["strict20_emg15"]].copy().reset_index(drop=True)

    fig = plt.figure(figsize=(7.4, 3.25), dpi=300, facecolor="white")
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.05, 1.0], wspace=0.34, left=0.085, right=0.975, top=0.84, bottom=0.16)

    # ---------------- Panel A: 2x2 Crossover (Strict EMG <=1.5x + 20-trial/hand matched, n=50) ----------------
    axA = fig.add_subplot(gs[0, 0])
    rois = [("S1", "S1\n(source)", C_ME), ("M1", "M1\n(source)", C_MI), ("C34", "C3/C4\n(CSD)", C_AUX)]
    scores_list = [crossover_scores(d50, r, "MI_emg15m") for r, _, _ in rois]
    pvals = [ttest_rel(s, np.zeros_like(s))[1] for s in scores_list]
    _, pfdr, _, _ = multipletests(pvals, method="fdr_bh")

    rng = np.random.default_rng(42)
    axA.axhline(0.0, color=C_ZERO, lw=0.85, ls="--", zorder=1)
    xs = np.arange(len(rois))
    for i, ((_, lbl, col), vals, q) in enumerate(zip(rois, scores_list, pfdr)):
        jit = rng.uniform(-0.14, 0.14, size=len(vals))
        axA.scatter(i + jit, vals, s=16, color=col, alpha=0.45, edgecolors="white", linewidths=0.3, zorder=2)
        m = float(vals.mean())
        sd = float(vals.std(ddof=1))
        lo, hi = student_t.interval(0.95, df=len(vals) - 1, loc=m, scale=sd / np.sqrt(len(vals)))
        axA.bar(i, m, width=0.46, color=col, alpha=0.22, edgecolor=col, linewidth=1.0, zorder=2)
        axA.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="o", color=col, markersize=4.5,
                     ecolor="#1E242B", elinewidth=1.2, capsize=3.5, capthick=1.1, zorder=4)
        dz = m / sd
        # Place clean label above global max (6.952) with clear vertical headroom
        y_top = 8.65
        axA.text(i, y_top, f"{fmt_p(q)}\n$d_z = {dz:.2f}$", ha="center", va="top", fontsize=7.0, color="#1E242B", linespacing=1.18)

    axA.set_xticks(xs)
    axA.set_xticklabels([lbl for _, lbl, _ in rois])
    axA.set_xlim(-0.55, 2.55)
    axA.set_ylim(-3.4, 9.0)
    axA.set_yticks([-2, 0, 2, 4, 6, 8])
    axA.set_ylabel(r"$2 \times 2$ Crossover ($z(\Delta 1/f) - z(-\Delta\mu)$)")
    axA.set_title("Cho2017 EMG-Screened & Matched (n = 50)", pad=8)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    axA.text(-0.16, 1.09, "A", transform=axA.transAxes, fontsize=11, fontweight="bold", va="top")

    # ---------------- Panel B: Standalone Eyes-Open Rest M1 Mu vs MI M1 Mu Lateralization (N = 52) ----------------
    axB = fig.add_subplot(gs[0, 1])
    x = df["Rest_M1_mu"].to_numpy()
    y = df["MI_all_M1_Lat_mu"].to_numpy()
    r, p = pearsonr(x, y)
    reg = linregress(x, y)
    xg = np.linspace(x.min() - 0.02, x.max() + 0.02, 200)
    yg = reg.intercept + reg.slope * xg
    # 95% confidence band of OLS fit
    n = len(x)
    resid = y - (reg.intercept + reg.slope * x)
    s_err = np.sqrt(np.sum(resid ** 2) / (n - 2))
    t_crit = student_t.ppf(0.975, df=n - 2)
    ci = t_crit * s_err * np.sqrt(1.0 / n + (xg - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))

    axB.axhline(0.0, color=C_ZERO, lw=0.8, ls="--", zorder=1)
    axB.fill_between(xg, yg - ci, yg + ci, color=C_MI, alpha=0.16, linewidth=0, zorder=2)
    axB.plot(xg, yg, color=C_MI, lw=1.4, zorder=3)
    axB.scatter(x, y, s=22, color=C_MI, alpha=0.72, edgecolors="white", linewidths=0.4, zorder=4)

    axB.text(
        0.96, 0.94,
        f"$r = -0.573$ ($N = 52$)\n$p = 8.95 \\times 10^{{-6}}$\nEMG-clean: $r = -0.571$",
        transform=axB.transAxes, ha="right", va="top", fontsize=7.2, zorder=5,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F4F6FA", edgecolor="#C5CDD8", linewidth=0.7),
    )
    axB.set_xlabel(r"Standalone Resting M1 Periodic Mu ($\log_{10}$ power)")
    axB.set_ylabel(r"MI M1 Periodic Mu Lateralization ($\log_{10}$)")
    axB.set_title("External Rest\u2013MI Validation (N = 52)", pad=8)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)
    axB.text(-0.16, 1.09, "B", transform=axB.transAxes, fontsize=11, fontweight="bold", va="top")

    out_base = os.path.join(FIG_DIR, "figS2_cho2017_validation")
    export_figure(fig, out_base, ("pdf", "png"), (7.4, 3.25), 300, False)
    plt.close(fig)
    print("Exported:", out_base + ".pdf / .png")


if __name__ == "__main__":
    main()
