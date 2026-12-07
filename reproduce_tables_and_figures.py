"""Quick verification entrypoint reproducing Table 1, Table S2, and optional figures.

Run without raw EEG downloads using the exported participant-level CSVs in this
repository:
  python reproduce_tables_and_figures.py
  python reproduce_tables_and_figures.py --figures
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, t as student_t, ttest_rel
from statsmodels.stats.multitest import multipletests

from paths_config import project_path


def _paired_summary(diff_vals):
    """Return n, mean, 95% CI (lo, hi), Cohen's dz, t-stat, and two-sided p."""
    vals = np.asarray(diff_vals, dtype=float)
    n = len(vals)
    mean = float(vals.mean())
    sd = float(vals.std(ddof=1))
    se = sd / np.sqrt(n)
    lo, hi = student_t.interval(0.95, df=n - 1, loc=mean, scale=se)
    dz = mean / sd
    tstat, pval = ttest_rel(vals, np.zeros_like(vals))
    return n, mean, float(lo), float(hi), float(dz), float(tstat), float(pval)


def _crossover_scores(df, roi):
    """Compute Table 1 pooled-SD z-scored 2x2 Task x Metric crossover difference."""
    me_e = df[f"ME_{roi}_Lat_exp"].to_numpy()
    mi_e = df[f"MI_{roi}_Lat_exp"].to_numpy()
    me_m = -df[f"ME_{roi}_Lat_mu"].to_numpy()
    mi_m = -df[f"MI_{roi}_Lat_mu"].to_numpy()
    e_sd = np.concatenate([me_e, mi_e]).std(ddof=1)
    m_sd = np.concatenate([me_m, mi_m]).std(ddof=1)
    return (me_e - mi_e) / e_sd - (me_m - mi_m) / m_sd


def _qc_mask(df):
    """Return 8-cell conjunctive fit-quality mask (R^2 >= 0.70 and exp > 0)."""
    mask = pd.Series(True, index=df.index)
    for task in ("ME", "MI"):
        for roi in ("S1", "M1"):
            for hemi in ("Contra", "Ipsi"):
                mask &= (df[f"{task}_{roi}_{hemi}_r2"] >= 0.70) & (
                    df[f"{task}_{roi}_{hemi}_exp"] > 0.0
                )
    return mask


def _eight_cell_r2_means(df):
    """Compute per-participant mean R^2 across the eight primary S1/M1 cells."""
    cols = [
        f"{task}_{roi}_{hemi}_r2"
        for task in ("ME", "MI")
        for roi in ("S1", "M1")
        for hemi in ("Contra", "Ipsi")
    ]
    return df[cols].mean(axis=1)


def _print_table1(eb, ch, comb):
    """Compute and print Table 1 single-metric and 2x2 interaction families."""
    rois = ["S1", "M1", "SMA", "PMd", "PPC", "Occ"]
    print("=== TABLE 1: Single-Metric Source Dissociations (6-ROI BH-FDR) ===")
    for metric_lbl, col_suffix in [("1/f Lat. (ME - MI)", "exp"), ("Mu Lat. (ME - MI)", "mu")]:
        for cname, df in [("Combined", comb), ("EEGBCI", eb), ("Chang2025", ch)]:
            rows = []
            for roi in rois:
                stats = _paired_summary(
                    df[f"ME_{roi}_Lat_{col_suffix}"] - df[f"MI_{roi}_Lat_{col_suffix}"]
                )
                rows.append((roi, *stats))
            qvals = multipletests([r[7] for r in rows], method="fdr_bh")[1]
            for (roi, n, mean, lo, hi, dz, tval, pval), qval in zip(rows, qvals):
                if roi in ("S1", "M1", "SMA"):
                    print(
                        f"  {roi:3s} {metric_lbl:18s} | {cname:9s} (n={n:3d}) | "
                        f"diff={mean:+.3f} [{lo:+.3f}, {hi:+.3f}] | dz={dz:+.3f} | "
                        f"p={pval:.3e} (q={qval:.3e})"
                    )

    print("\n=== TABLE 1: 2x2 Task x Metric Crossover Interactions (9-Test BH-FDR) ===")
    int_rows = []
    for roi in ("S1", "M1", "SMA"):
        for cname, df in [("Combined", comb), ("EEGBCI", eb), ("Chang2025", ch)]:
            stats = _paired_summary(_crossover_scores(df, roi))
            int_rows.append((roi, cname, *stats))
    qvals = multipletests([r[8] for r in int_rows], method="fdr_bh")[1]
    for (roi, cname, n, mean, lo, hi, dz, tval, pval), qval in zip(int_rows, qvals):
        print(
            f"  {roi:3s} 2x2 (z) | {cname:9s} (n={n:3d}) | "
            f"diff={mean:+.3f} [{lo:+.3f}, {hi:+.3f}] | dz={dz:+.3f} | "
            f"t={tval:+.3f} | p={pval:.3e} (q={qval:.3e})"
        )


def _print_table_s2(eb, ch, pilot_eb):
    """Compute and print Table S2 QC breakdown, EMG MWU, and 2x2 QC replication."""
    m_eb = _qc_mask(eb)
    m_ch = _qc_mask(ch)
    eb_q, ch_q = eb[m_eb].copy(), ch[m_ch].copy()
    comb_q = pd.concat([eb_q, ch_q], ignore_index=True)

    print("\n=== TABLE S2: Eight-Cell Conjunctive QC Retention Breakdown ===")
    for cname, df, mask in [
        ("EEGBCI", eb, m_eb),
        ("Chang2025", ch, m_ch),
        ("Combined", pd.concat([eb, ch], ignore_index=True), pd.concat([m_eb, m_ch], ignore_index=True)),
    ]:
        r2_m = _eight_cell_r2_means(df)
        q25, q50, q75 = np.percentile(r2_m, [25, 50, 75])
        print(
            f"  {cname:9s}: retained {int(mask.sum())}/{len(df)} "
            f"({100.0 * mask.mean():.1f}%), median 8-cell R^2={q50:.3f} "
            f"(IQR {q25:.3f}-{q75:.3f})"
        )

    if pilot_eb is not None:
        hf_rest = pilot_eb["ME_Rest_Temp_hf_emg"]
        exp_rest = pilot_eb["ME_Rest_Temp_exp"]
        excl = ~m_eb.to_numpy()
        _, p_hf = mannwhitneyu(hf_rest[excl], hf_rest[~excl], alternative="two-sided")
        _, p_exp = mannwhitneyu(exp_rest[excl], exp_rest[~excl], alternative="two-sided")
        print(
            f"  EEGBCI excluded vs retained resting temporal EMG log-power: "
            f"median {np.median(hf_rest[excl]):.3f} vs {np.median(hf_rest[~excl]):.3f}, "
            f"MWU p={p_hf:.2e}"
        )
        print(
            f"  EEGBCI excluded vs retained resting temporal 1/f exponent: "
            f"median {np.median(exp_rest[excl]):.3f} vs {np.median(exp_rest[~excl]):.3f}, "
            f"MWU p={p_exp:.2e}"
        )

    print("\n=== TABLE S2: QC Subset 2x2 Task x Metric Interactions (9-Test BH-FDR) ===")
    qc_rows = []
    for roi in ("S1", "M1", "SMA"):
        for cname, df_q in [("Combined", comb_q), ("EEGBCI", eb_q), ("Chang2025", ch_q)]:
            stats = _paired_summary(_crossover_scores(df_q, roi))
            qc_rows.append((roi, cname, *stats))
    qvals = multipletests([r[8] for r in qc_rows], method="fdr_bh")[1]
    for (roi, cname, n, mean, lo, hi, dz, tval, pval), qval in zip(qc_rows, qvals):
        print(
            f"  {roi:3s} 2x2 (z) | {cname:9s} (n={n:3d}) | "
            f"diff={mean:+.3f} [{lo:+.3f}, {hi:+.3f}] | dz={dz:+.3f} | "
            f"t={tval:+.3f} | p={pval:.3e} (q={qval:.3e})"
        )


def _print_table_s4(cho):
    """Compute and print Cho2017 external validation (Table S4 / Fig. S2)."""
    if cho is None:
        return
    d50 = cho[cho["strict20_emg15"]].copy()
    print("\n=== TABLE S4: Cho2017 External EEG-EMG Validation ===")
    print(
        f"  Mean per-participant MI pass rate (EMG <= 1.5x): "
        f"{cho['MI_emg15_keep_pct'].mean():.1f}% (N={len(cho)})"
    )
    rows = []
    for site, lbl in [("S1", "S1"), ("M1", "M1"), ("C34", "C3/C4 CSD")]:
        me_e, mi_e = d50[f"ME_{site}_Lat_exp"].to_numpy(), d50[f"MI_emg15m_{site}_Lat_exp"].to_numpy()
        me_m, mi_m = -d50[f"ME_{site}_Lat_mu"].to_numpy(), -d50[f"MI_emg15m_{site}_Lat_mu"].to_numpy()
        vals = (me_e - mi_e) / np.concatenate([me_e, mi_e]).std(ddof=1) - (
            me_m - mi_m
        ) / np.concatenate([me_m, mi_m]).std(ddof=1)
        stats = _paired_summary(vals)
        rows.append((lbl, *stats))
    qvals = multipletests([r[7] for r in rows], method="fdr_bh")[1]
    for (lbl, n, mean, lo, hi, dz, tval, pval), qval in zip(rows, qvals):
        print(
            f"  {lbl:9s} (n={n}): diff={mean:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
            f"dz={dz:+.3f} | t={tval:+.3f} | p={pval:.3e} (q={qval:.4f})"
        )
    r_all, p_all = pearsonr(cho["Rest_M1_mu"], cho["MI_all_M1_Lat_mu"])
    rho_all, ps_all = spearmanr(cho["Rest_M1_mu"], cho["MI_all_M1_Lat_mu"])
    r_50, p_50 = pearsonr(d50["Rest_M1_mu"], d50["MI_emg15m_M1_Lat_mu"])
    print(
        f"  Standalone Rest M1 mu vs MI Lat: r={r_all:+.3f} (p={p_all:.2e}, N={len(cho)}); "
        f"rho={rho_all:+.3f} (p={ps_all:.2e}); strict n=50 r={r_50:+.3f} (p={p_50:.2e})"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Verify Table 1, Table S2, and Cho2017 Table S4 from exported CSVs and optionally regenerate figures."
    )
    parser.add_argument(
        "--figures",
        action="store_true",
        help="Also regenerate Figures 2-6 and Supplementary Figure S2 from exported CSVs and PSD cache.",
    )
    args = parser.parse_args()

    eb = pd.read_csv(project_path("phase2_2_source_eegbci.csv"))
    ch = pd.read_csv(project_path("phase2_2_source_chang2025.csv"))
    comb = pd.concat([eb, ch], ignore_index=True)

    pilot_path = project_path("pilot_option1_eegbci.csv")
    pilot_eb = pd.read_csv(pilot_path) if os.path.exists(pilot_path) else None
    cho_path = project_path("phase5_cho2017_emg_validation.csv")
    cho = pd.read_csv(cho_path) if os.path.exists(cho_path) else None

    _print_table1(eb, ch, comb)
    _print_table_s2(eb, ch, pilot_eb)
    _print_table_s4(cho)

    if args.figures:
        import phase4_generate_figures
        import phase5_generate_fig5
        import phase6_generate_figS2_cho2017

        print("\nRegenerating Figures 2-5 via phase4_generate_figures...")
        phase4_generate_figures.main()
        print("Regenerating Figure 6 via phase5_generate_fig5...")
        phase5_generate_fig5.main()
        print("Regenerating Supplementary Figure S2 via phase6_generate_figS2_cho2017...")
        phase6_generate_figS2_cho2017.main()


if __name__ == "__main__":
    main()
