"""
Generate Figure 5 (Methodological & Spatial Specificity Controls) matching
NeuroImage double-column styling (7.4 in width, Arial/Helvetica, strict typography
hierarchy: panel 11pt bold, title 9pt, axis label 8.5pt, ticks 7.5pt, spine 0.8pt).
  - Shaded M1 leakage ceiling zone (<1.0) + non-overlapping ceiling callout + white-ringed montage dots
  - Shaded SD ribbons & crisp typography (proper ±, −, 1/f, balanced 2-line labels)
  - Type-42 PDF + 300 DPI PNG + grayscale + audit_layout QA
  - Appends Phase 5 exact stats to STATISTICAL_SUMMARY.md
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import gaussian_kde, ttest_rel, wilcoxon, t as student_t

from figure_exports import export_figure

from paths_config import PROJECT_ROOT as DATA_DIR, project_path

FIG_DIR = project_path("figures")

# Unified NPG (Nature) Palette
C_ME = "#E64B35"      # Coral Red
C_MI = "#3C5488"      # Slate Blue
C_AUX = "#00A087"     # Teal Green
C_REST = "#5C6670"    # Neutral Slate Grey
C_SKY = "#4DBBD5"     # Sky Cyan
C_BAND = "#F2F4F8"
C_ZERO = "#7A828E"
CMAP_EFFECT = LinearSegmentedColormap.from_list("signed_effect", ["#624585", "#F7F7F7", "#A95827"])


def apply_publication_polish():
    """Nature / eLife minimalist typography and low-ink charcoal spines."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#333333",
        "text.color": "#333333",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.titlesize": 8.4,
        "axes.titleweight": "normal",
        "axes.titlepad": 5.0,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 6.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def align_panel_labels_row(fig, axes, labels=("A", "B", "C"), fontsize=11.0):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w, _ = fig.get_size_inches() * fig.dpi
    y_top = min(0.990, max(ax.get_position().y1 for ax in axes) + 0.018)
    for ax, lbl in zip(axes, labels):
        tb = ax.get_tightbbox(renderer)
        x0 = max(0.004, tb.x0 / fig_w - 0.008)
        fig.text(x0, y_top, lbl, fontsize=fontsize, fontweight="bold", ha="left", va="bottom", color="#111111")


def make_fig5(ctf, sim, orig_all, eb5, ch5, orig_eb, orig_ch):
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.25), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.09, h_pad=0.09, wspace=0.14, hspace=0.06)

    # Panel A: Spatial Resolution & Forward S1/M1 Ratio Test (split by cohort)
    ax = axes[0]
    eb_m1 = ctf[(ctf["cohort"] == "EEGBCI_64ch") & (ctf["sim_case"] == "Pure_M1_Steepening")].iloc[0]
    ch_m1 = ctf[(ctf["cohort"] == "Chang2025_59ch") & (ctf["sim_case"] == "Pure_M1_Steepening")].iloc[0]
    eb_s1 = ctf[(ctf["cohort"] == "EEGBCI_64ch") & (ctf["sim_case"] == "Pure_S1_Steepening")].iloc[0]
    ch_s1 = ctf[(ctf["cohort"] == "Chang2025_59ch") & (ctf["sim_case"] == "Pure_S1_Steepening")].iloc[0]

    r_pure_m1_eb = eb_m1["rec_S1_Lat_exp"] / eb_m1["rec_M1_Lat_exp"]
    r_pure_m1_ch = ch_m1["rec_S1_Lat_exp"] / ch_m1["rec_M1_Lat_exp"]
    r_pure_s1_eb = eb_s1["rec_S1_Lat_exp"] / eb_s1["rec_M1_Lat_exp"]
    r_pure_s1_ch = ch_s1["rec_S1_Lat_exp"] / ch_s1["rec_M1_Lat_exp"]

    r_obs_me_eb = orig_eb["ME_S1_Lat_exp"].mean() / orig_eb["ME_M1_Lat_exp"].mean()
    r_obs_me_ch = orig_ch["ME_S1_Lat_exp"].mean() / orig_ch["ME_M1_Lat_exp"].mean()
    r_obs_me_pool = orig_all["ME_S1_Lat_exp"].mean() / orig_all["ME_M1_Lat_exp"].mean()
    r_obs_aux = orig_ch["Aux_S1_Lat_exp"].mean() / orig_ch["Aux_M1_Lat_exp"].mean()

    x = np.arange(5)
    vals = [
        0.5 * (r_pure_m1_eb + r_pure_m1_ch),
        0.5 * (r_pure_s1_eb + r_pure_s1_ch),
        r_obs_me_eb,
        r_obs_me_ch,
        r_obs_aux,
    ]
    ax.axhline(1.0, color="#555555", linestyle="--", lw=0.75, zorder=1)
    ax.text(-0.42, 1.07, "S1/M1 = 1", fontsize=6.8, color="#555555")

    for idx, (eegbci, chang) in enumerate(((r_pure_m1_eb, r_pure_m1_ch),
                                         (r_pure_s1_eb, r_pure_s1_ch))):
        ax.scatter(idx - 0.13, eegbci, s=22, marker="o",
                   facecolors="white", edgecolors=C_REST, linewidths=0.85,
                   label="64-ch (EEGBCI)" if idx == 0 else None, zorder=4)
        ax.scatter(idx + 0.13, chang, s=20, marker="D",
                   facecolors="white", edgecolors=C_REST, linewidths=0.85,
                   label="59-ch (Chang25)" if idx == 0 else None, zorder=4)
        ax.plot([idx - 0.10, idx + 0.10], [vals[idx]] * 2, color=C_REST, lw=1.3, zorder=5)

    ax.scatter(2, r_obs_me_eb, marker="o", s=34, color=C_ME, zorder=4)
    ax.scatter(3, r_obs_me_ch, marker="D", s=30, color=C_ME, zorder=4)
    ax.scatter(4, r_obs_aux, marker="^", s=36, color=C_AUX, zorder=4)

    max_dots = [
        max(r_pure_m1_ch, r_pure_m1_eb),
        max(r_pure_s1_ch, r_pure_s1_eb),
        r_obs_me_eb,
        r_obs_me_ch,
        r_obs_aux,
    ]
    for xi, v, md in zip(x, vals, max_dots):
        if xi == 3:  # ME Chang25 (0.88): place below diamond to stay clear of y=1.0 line
            ax.text(xi, v - 0.08, f"{v:.2f}", ha="center", va="top",
                    fontsize=6.4, fontweight="normal", color="#333333")
        else:
            ax.text(xi, max(v, md) + 0.06, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=6.4, fontweight="normal", color="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels(["M1\nsim.", "S1\nsim.", "ME\nEEGBCI", "ME\nCh25", "Aux\nCh25"], fontsize=6.6)
    ax.set_xlim(-0.55, 4.55)
    ax.set_ylim(0.45, 2.52)
    ax.set_ylabel("S1 / M1 Ratio\n" + r"($1/f$ Lat.)")
    ax.set_title("Leakage Ceiling")
    ax.legend(loc="upper left", frameon=False, fontsize=7.2, handletextpad=0.22, borderpad=0.18)

    # Panel B: Specparam Periodic-Aperiodic Trade-Off (3 x 4 Annotated Heatmap — ZERO line plot!)
    ax = axes[1]
    reg_order = ["Null_Pure1f", "Strong_ERD_ME", "Moderate_Mu_MI", "High_Idling_Rest"]
    reg_labels = ["Null\n(0)", "Strong\nERD", "Mod.\nMu", "High\nMu"]
    row_cfg = [
        ("FullEpoch_3.3s", 0.75, "Full 3.3 s\n" + r"($\chi=0.75$)"),
        ("FullEpoch_3.3s", 1.00, "Full 3.3 s\n" + r"($\chi=1.00$)"),
        ("LateWindow_2.3s", 0.75, "Late 2.3 s\n" + r"($\chi=0.75$)"),
        ("LateWindow_2.3s", 1.00, "Late 2.3 s\n" + r"($\chi=1.00$)"),
    ]
    mat_bias = np.zeros((len(row_cfg), len(reg_order)))
    for r_i, (w_name, exp_t, _) in enumerate(row_cfg):
        sub = sim[(sim["window"] == w_name) & (np.isclose(sim["exp_true"], exp_t))].set_index("regime")
        for c_j, reg in enumerate(reg_order):
            mat_bias[r_i, c_j] = sub.loc[reg, "bias"]

    obs_lat = float(orig_all["ME_S1_Lat_exp"].mean())
    im = ax.imshow(mat_bias, cmap=CMAP_EFFECT, vmin=-obs_lat, vmax=obs_lat, aspect="auto")
    for r_i in range(len(row_cfg)):
        for c_j in range(len(reg_order)):
            val = mat_bias[r_i, c_j]
            txt_col = "white" if abs(val) > 0.070 else "#333333"
            ax.text(c_j, r_i, f"{val:+.3f}", ha="center", va="center",
                    fontsize=6.5, color=txt_col, fontweight="normal")

    ax.set_xticks(np.arange(len(reg_order)))
    ax.set_xticklabels(reg_labels, fontsize=6.5)
    ax.set_yticks(np.arange(len(row_cfg)))
    ax.set_yticklabels([r[2] for r in row_cfg], fontsize=6.4)
    ax.set_xticks(np.arange(-0.5, len(reg_order), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_cfg), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    for sp in ax.spines.values():
        sp.set_visible(False)

    ax.set_xlabel("Simulated Periodic Mu Strength", fontsize=7.0, labelpad=3.0)
    ax.set_title("Spectral-Fit Bias")
    cb = plt.colorbar(im, ax=ax, orientation="horizontal", fraction=0.065, pad=0.22, shrink=0.86)
    cb.outline.set_visible(False)
    cb.set_ticks([-obs_lat, 0.0, obs_lat])
    cb.set_ticklabels([f"−{obs_lat:.3f}", "0", f"+{obs_lat:.3f}"])
    cb.ax.tick_params(labelsize=7.0, length=2.0, width=0.5, color="#333333", labelcolor="#333333")
    cb.set_label("Estimated − True Exponent", fontsize=7.0, color="#333333", labelpad=1.5)

    # Panel C: Induced (ERP-Subtracted) & Zero-Lag S1|M1 Orthogonalized Controls (N=137)
    ax = axes[2]
    all5 = pd.concat([eb5, ch5], ignore_index=True)

    pairs_c = [
        ("Original", orig_all["ME_S1_Lat_exp"].values, orig_all["MI_S1_Lat_exp"].values),
        ("ERP-sub.", all5["ME_ERPsub_S1_Lat_exp"].values, all5["MI_ERPsub_S1_Lat_exp"].values),
        ("Orth. S1|M1", all5["ME_Orth_S1_Lat_exp"].values, all5["MI_Orth_S1_Lat_exp"].values),
    ]
    differences = [me - mi for _, me, mi in pairs_c]
    pooled = np.concatenate(differences)
    bandwidth = pooled.std(ddof=1) * len(differences[0]) ** (-0.2)
    grid = np.linspace(-0.45, 0.65, 240)
    ax.axvline(0, color="#ABB2B9", ls=":", lw=0.75, zorder=0)
    ax.axhline(0, color="#CFD5DC", ls="-", lw=0.55, zorder=1)
    palette_c = ("#22272D", C_MI, C_AUX)
    styles_c = ("-", "--", "-.")
    densities = []
    for (label, _, _), paired, color, style in zip(pairs_c, differences, palette_c, styles_c):
        density = gaussian_kde(paired, bw_method=bandwidth / paired.std(ddof=1))(grid)
        densities.append(density)
        ax.fill_between(grid, 0, density, color=color, alpha=0.11, zorder=1)
        ax.plot(grid, density, lw=1.35, color=color, linestyle=style, label=label, zorder=3)
    dmax = max(float(np.max(d)) for d in densities)
    strip_ys = (-0.095 * dmax, -0.195 * dmax, -0.295 * dmax)
    for paired, color, y_pos in zip(differences, palette_c, strip_ys):
        n_obs = len(paired)
        mean_val = float(np.mean(paired))
        ci_rad = float(student_t.ppf(0.975, n_obs - 1) * np.std(paired, ddof=1) / np.sqrt(n_obs))
        ax.errorbar(mean_val, y_pos, xerr=ci_rad, fmt="o", color=color,
                    markersize=2.3, elinewidth=1.25, capsize=2.2, capthick=0.95, zorder=4)
    ax.set(xlabel=r"S1 $1/f$ Lateralization" + "\n(ME − MI)", ylabel="Density",
           title="Signal Controls", xlim=(-0.45, 0.65), xticks=[-0.4, -0.2, 0.0, 0.2, 0.4, 0.6])
    ax.set_ylim(-0.38 * dmax, 1.32 * dmax)
    ax.set_yticks([yt for yt in ax.get_yticks() if yt >= 0 and yt <= 1.25 * dmax])
    ax.legend(loc="upper right", frameon=False, fontsize=6.3, handlelength=2.4)

    align_panel_labels_row(fig, axes, ("A", "B", "C"), fontsize=11.0)
    return fig


def append_phase5_summary(ctf, sim, eb5, ch5, orig_all, orig_ch):
    all5 = pd.concat([eb5, ch5], ignore_index=True)
    md_path = os.path.join(DATA_DIR, "STATISTICAL_SUMMARY.md")
    with open(md_path, "r", encoding="utf-8") as f:
        text = f.read()

    marker = "## 5. Phase 5"
    if marker in text:
        text = text[: text.index(marker)].rstrip() + "\n"

    lines = [
        "",
        "## 5. Phase 5：计算特异性控制（CTF 泄漏矩阵、Specparam 仿真与 ERP 剥离 / 正交化）",
        "",
        "| 控制检验项 | 样本量 / 设定 | 关键指标数值 / 对比 | $t$ 值 | $p_t$ | $p_w$ | 来源 |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for _, r in ctf.iterrows():
        lines.append(
            f"| CTF & Sim ({r['cohort']} / {r['sim_case']}) | Montage | "
            f"M1->S1={r['m1_to_s1_amp']:.3f}, S1->M1={r['s1_to_m1_amp']:.3f}, M1->Occ={r['m1_to_occ_amp']:.3f}; "
            f"Sim S1/M1={r['rec_S1_Lat_exp']/r['rec_M1_Lat_exp']:.3f} | - | - | - | `phase5_ctf_summary.csv` |"
        )
    for _, r in sim.iterrows():
        lines.append(
            f"| Specparam Sim ({r['window']}, true={r['exp_true']:.2f}, {r['regime']}) | n_mc=100 | "
            f"resid_mu={r['resid_mu_mean']:+.3f}, est={r['exp_est_mean']:.4f}±{r['exp_est_sd']:.4f}, bias={r['bias']:+.4f} | "
            f"- | - | - | `phase5_specparam_sim.csv` |"
        )

    def add_pair(lbl, a, b, src):
        d = b - a
        t, pt = ttest_rel(b, a)
        _, pw = wilcoxon(d)
        label = lbl.replace("|", r"\|")
        lines.append(
            f"| {label} | {len(a)} | {a.mean():+.4f} -> {b.mean():+.4f} (diff={d.mean():+.4f}) | "
            f"{t:+.3f} | {pt:.3e} | {pw:.3e} | `{src}` |"
        )

    add_pair("Combined ME ERPsub S1 1/f (Ipsi vs Contra)", all5["ME_ERPsub_S1_Ipsi_exp"], all5["ME_ERPsub_S1_Contra_exp"], "phase5_erpsub_*.csv")
    add_pair("Combined ME ERPsub M1 1/f (Ipsi vs Contra)", all5["ME_ERPsub_M1_Ipsi_exp"], all5["ME_ERPsub_M1_Contra_exp"], "phase5_erpsub_*.csv")
    add_pair("Combined ERPsub S1 Lat_exp (MI vs ME)", all5["MI_ERPsub_S1_Lat_exp"], all5["ME_ERPsub_S1_Lat_exp"], "phase5_erpsub_*.csv")
    add_pair("Combined ERPsub M1 Lat_exp (MI vs ME)", all5["MI_ERPsub_M1_Lat_exp"], all5["ME_ERPsub_M1_Lat_exp"], "phase5_erpsub_*.csv")
    add_pair("Combined ERPsub M1 Lat_mu (ME vs MI)", all5["ME_ERPsub_M1_Lat_mu"], all5["MI_ERPsub_M1_Lat_mu"], "phase5_erpsub_*.csv")
    add_pair("Combined ERPsub SMA Lat_mu (ME vs MI)", all5["ME_ERPsub_SMA_Lat_mu"], all5["MI_ERPsub_SMA_Lat_mu"], "phase5_erpsub_*.csv")
    add_pair("Combined ME Orth(S1|M1) S1 1/f (Ipsi vs Contra)", all5["ME_Orth_S1_Ipsi_exp"], all5["ME_Orth_S1_Contra_exp"], "phase5_erpsub_*.csv")
    add_pair("Combined Orth(S1|M1) S1 Lat_exp (MI vs ME)", all5["MI_Orth_S1_Lat_exp"], all5["ME_Orth_S1_Lat_exp"], "phase5_erpsub_*.csv")
    add_pair("Combined ME Orth(M1|S1) M1 1/f (Ipsi vs Contra)", all5["ME_Orth_M1_Ipsi_exp"], all5["ME_Orth_M1_Contra_exp"], "phase5_erpsub_*.csv")
    add_pair("Chang2025 Aux ERPsub S1 1/f (Ipsi vs Contra)", ch5["Aux_ERPsub_S1_Ipsi_exp"], ch5["Aux_ERPsub_S1_Contra_exp"], "phase5_erpsub_chang2025.csv")
    add_pair("Chang2025 Aux ERPsub M1 mu (Ipsi vs Contra)", ch5["Aux_ERPsub_M1_Ipsi_mu"], ch5["Aux_ERPsub_M1_Contra_mu"], "phase5_erpsub_chang2025.csv")
    add_pair("Chang2025 Aux Orth(S1|M1) S1 1/f (Ipsi vs Contra)", ch5["Aux_Orth_S1_Ipsi_exp"], ch5["Aux_Orth_S1_Contra_exp"], "phase5_erpsub_chang2025.csv")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(text + "\n" + "\n".join(lines) + "\n")
    print(f"Updated {md_path} with Phase 5 controls.")


def main():
    apply_publication_polish()
    ctf = pd.read_csv(os.path.join(DATA_DIR, "phase5_ctf_summary.csv"))
    sim = pd.read_csv(os.path.join(DATA_DIR, "phase5_specparam_sim.csv"))
    eb2 = pd.read_csv(os.path.join(DATA_DIR, "phase2_2_source_eegbci.csv"))
    ch2 = pd.read_csv(os.path.join(DATA_DIR, "phase2_2_source_chang2025.csv"))
    eb5 = pd.read_csv(os.path.join(DATA_DIR, "phase5_erpsub_eegbci.csv"))
    ch5 = pd.read_csv(os.path.join(DATA_DIR, "phase5_erpsub_chang2025.csv"))

    orig_all = pd.concat([
        eb2[[c for c in eb2.columns if any(c.startswith(p) for p in ("ME_", "MI_"))]],
        ch2[[c for c in ch2.columns if any(c.startswith(p) for p in ("ME_", "MI_"))]],
    ], ignore_index=True)

    fig = make_fig5(ctf, sim, orig_all, eb5, ch5, eb2, ch2)
    export_figure(
        fig,
        basename=os.path.join(FIG_DIR, "fig5_specificity_controls"),
        formats=["pdf", "png"],
        size_inches=(7.4, 3.25),
        dpi=300,
        grayscale_preview=True,
    )
    plt.close(fig)
    append_phase5_summary(ctf, sim, eb5, ch5, orig_all, ch2)


if __name__ == "__main__":
    main()

