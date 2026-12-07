"""
Pilot Validation for Option 1:
Disentangling Periodic Sensorimotor Rhythms (mu/beta) vs. Aperiodic 1/f Activity (E/I Balance)
between Motor Execution (ME) and Motor Imagery (MI) across TWO independent cohorts:
  Cohort 1: EEGBCI (PhysioNet EEGMMI, N=109, 64 ch, 160 Hz; ME runs [3,7,11], MI runs [4,8,12])
  Cohort 2: Chang2025 (N=28, 59 ch, 1000->250 Hz; ME, MI, VR)

Includes strict defense checks against MAJOR flaws:
  1. Specparam fits in BOTH [2, 30] Hz (below EMG band) and [2, 40] Hz, plus 40-70 Hz EMG power covariate.
  2. Spatial specificity: Contralateral M1 (C3/C4) vs Ipsilateral M1 vs Temporal EMG control (T7/T8) vs Parieto-Occipital (PO3/PO4).
  3. Surface Laplacian (CSD) to suppress volume conduction.
  4. R^2 goodness-of-fit QC logging.
"""

import os
import glob
import time
import warnings
import numpy as np
import pandas as pd
import mne
from scipy.signal import welch
from scipy.stats import ttest_rel, wilcoxon, pearsonr
import statsmodels.api as sm
from specparam import SpectralModel

mne.set_log_level("ERROR")
warnings.filterwarnings("ignore")

from paths_config import CHANG_ROOT, EEGBCI_ROOT, project_path

OUT_EEGBCI = project_path("pilot_option1_eegbci.csv")
OUT_CHANG = project_path("pilot_option1_chang2025.csv")

CH_M1_L = ["C3"]
CH_M1_R = ["C4"]
CH_MOT_L = ["FC3", "C3", "CP3"]
CH_MOT_R = ["FC4", "C4", "CP4"]
CH_PO = ["PO3", "PO4", "POz", "O1", "O2"]
CH_TEMP = ["T7", "T8", "FT7", "FT8"]


def fit_specparam_features(freqs, psd, fit_range=(2.0, 30.0)):
    """Fit specparam on a 1D PSD and extract aperiodic + periodic residual features."""
    fm = SpectralModel(
        peak_width_limits=[1.0, 8.0],
        max_n_peaks=5,
        min_peak_height=0.05,
        aperiodic_mode="fixed",
        verbose=False,
    )
    fm.fit(freqs, psd, list(fit_range))
    r2 = float(fm.results.metrics.results.get("gof_rsquared", np.nan))
    exp = float(fm.get_params("aperiodic", "exponent"))
    off = float(fm.get_params("aperiodic", "offset"))

    # Compute aperiodic-subtracted residual spectrum in log10 space
    f_mask = (freqs >= fit_range[0]) & (freqs <= fit_range[1])
    f_sub = freqs[f_mask]
    log_psd = np.log10(np.maximum(psd[f_mask], 1e-30))
    log_ap = off - exp * np.log10(f_sub)
    resid = log_psd - log_ap

    mu_m = (f_sub >= 8.0) & (f_sub <= 13.0)
    be_m = (f_sub >= 13.0) & (f_sub <= 30.0)
    hf_m = (freqs >= 40.0) & (freqs <= 55.0)

    return {
        "exp": exp,
        "off": off,
        "r2": r2,
        "per_mu": float(np.mean(resid[mu_m])),
        "per_beta": float(np.mean(resid[be_m])),
        "raw_mu": float(np.mean(log_psd[mu_m])),
        "raw_beta": float(np.mean(log_psd[be_m])),
        "hf_emg": float(np.mean(np.log10(np.maximum(psd[hf_m], 1e-30)))) if np.any(hf_m) else np.nan,
    }


def compute_epoch_psds(ep_csd, idx_mask, sfreq):
    """Average Welch PSD across selected trials for every channel."""
    data = ep_csd.get_data()[idx_mask]  # (n_trials, n_ch, n_times)
    nperseg = min(int(2.0 * sfreq), data.shape[-1])
    freqs, psds = welch(data, fs=sfreq, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
    # Mean PSD across trials: (n_ch, n_freqs)
    return freqs, np.mean(psds, axis=0)


def extract_roi_metrics(freqs, psd_ch, ch_names, prefix):
    """Extract specparam features on M1_L, M1_R, Mot_L, Mot_R, PO, Temp in [2,30] and [2,40] Hz."""
    def avg_psd(chs):
        idxs = [ch_names.index(c) for c in chs if c in ch_names]
        return np.mean(psd_ch[idxs], axis=0)

    out = {}
    for rname, chs in [
        ("C3", CH_M1_L),
        ("C4", CH_M1_R),
        ("MotL", CH_MOT_L),
        ("MotR", CH_MOT_R),
        ("PO", CH_PO),
        ("Temp", CH_TEMP),
    ]:
        p = avg_psd(chs)
        res30 = fit_specparam_features(freqs, p, (2.0, 30.0))
        res40 = fit_specparam_features(freqs, p, (2.0, 40.0))
        for k, v in res30.items():
            out[f"{prefix}_{rname}_{k}"] = v
        out[f"{prefix}_{rname}_exp40"] = res40["exp"]
        out[f"{prefix}_{rname}_r2_40"] = res40["r2"]
    return out


def process_eegbci_subject(sub, montage):
    sdir = os.path.join(EEGBCI_ROOT, sub)
    row = {"subject": sub}

    for cond, runs in [("ME", [3, 7, 11]), ("MI", [4, 8, 12])]:
        raws = []
        for r in runs:
            fp = os.path.join(sdir, f"{sub}R{r:02d}.edf")
            if not os.path.exists(fp):
                continue
            raw = mne.io.read_raw_edf(fp, preload=True)
            mne.datasets.eegbci.standardize(raw)
            raw.set_montage(montage, on_missing="ignore")
            raw.set_eeg_reference("average", projection=False)
            raw.filter(1.0, 55.0, fir_design="firwin")
            if raw.info["sfreq"] != 160.0:
                raw.resample(160.0, npad="auto")
            raws.append(raw)
        if not raws:
            return None

        raw_all = mne.concatenate_raws(raws)
        events, ev_id = mne.events_from_annotations(raw_all)
        keep = {k: v for k, v in ev_id.items() if k in ("T0", "T1", "T2")}
        # Use [0.5, 3.8]s inside the ~4.1s trial/rest window
        ep = mne.Epochs(raw_all, events, keep, tmin=0.5, tmax=3.8, baseline=None, preload=True)
        ep_csd = mne.preprocessing.compute_current_source_density(ep)
        sfreq = ep_csd.info["sfreq"]
        ch_names = ep_csd.ch_names

        y = ep_csd.events[:, 2]
        m_rest = y == keep["T0"]
        m_L = y == keep["T1"]
        m_R = y == keep["T2"]
        m_task = m_L | m_R

        for state, mask in [("Rest", m_rest), ("L", m_L), ("R", m_R), ("Task", m_task)]:
            freqs, psd_ch = compute_epoch_psds(ep_csd, mask, sfreq)
            row.update(extract_roi_metrics(freqs, psd_ch, ch_names, f"{cond}_{state}"))

        # Contralateral vs Ipsilateral summary for Left/Right hands
        for metric in ("exp", "exp40", "per_mu", "per_beta", "raw_mu", "raw_beta", "hf_emg"):
            contra = 0.5 * (row[f"{cond}_L_C4_{metric}"] + row[f"{cond}_R_C3_{metric}"])
            ipsi = 0.5 * (row[f"{cond}_L_C3_{metric}"] + row[f"{cond}_R_C4_{metric}"])
            row[f"{cond}_Contra_C34_{metric}"] = contra
            row[f"{cond}_Ipsi_C34_{metric}"] = ipsi
            row[f"{cond}_Lat_C34_{metric}"] = contra - ipsi

            contra_m = 0.5 * (row[f"{cond}_L_MotR_{metric}"] + row[f"{cond}_R_MotL_{metric}"])
            ipsi_m = 0.5 * (row[f"{cond}_L_MotL_{metric}"] + row[f"{cond}_R_MotR_{metric}"])
            row[f"{cond}_Contra_Mot_{metric}"] = contra_m
            row[f"{cond}_Ipsi_Mot_{metric}"] = ipsi_m
            row[f"{cond}_Lat_Mot_{metric}"] = contra_m - ipsi_m

    return row


def process_chang_subject(sub, montage):
    sdir = os.path.join(CHANG_ROOT, sub)
    row = {"subject": sub}

    for cond in ("ME", "MI", "VR"):
        files = sorted(glob.glob(os.path.join(sdir, f"{sub}_{cond}*.set")))
        files = [f for f in files if "Mirror" not in os.path.basename(f)]
        if not files:
            return None
        eps = []
        for f in files:
            raw = mne.io.read_raw_eeglab(f, preload=True)
            raw.set_montage(montage, on_missing="ignore")
            raw.set_eeg_reference("average", projection=False)
            raw.filter(1.0, 55.0, fir_design="firwin")
            raw.resample(250.0, npad="auto")
            events, ev_id = mne.events_from_annotations(raw)
            keep = {k: v for k, v in ev_id.items() if k in ("1", "2")}
            if not keep:
                continue
            ep = mne.Epochs(raw, events, keep, tmin=0.5, tmax=3.8, baseline=None, preload=True)
            eps.append(ep)
        ep_all = mne.concatenate_epochs(eps)
        ep_csd = mne.preprocessing.compute_current_source_density(ep_all)
        sfreq = ep_csd.info["sfreq"]
        ch_names = ep_csd.ch_names

        # Map event codes back cleanly ('1'=L, '2'=R)
        inv = {v: k for k, v in ep_all.event_id.items()}
        lbls = np.array([inv[c] for c in ep_csd.events[:, 2]])
        m_L = lbls == "1"
        m_R = lbls == "2"
        m_task = m_L | m_R

        for state, mask in [("L", m_L), ("R", m_R), ("Task", m_task)]:
            freqs, psd_ch = compute_epoch_psds(ep_csd, mask, sfreq)
            row.update(extract_roi_metrics(freqs, psd_ch, ch_names, f"{cond}_{state}"))

        for metric in ("exp", "exp40", "per_mu", "per_beta", "raw_mu", "raw_beta", "hf_emg"):
            contra = 0.5 * (row[f"{cond}_L_C4_{metric}"] + row[f"{cond}_R_C3_{metric}"])
            ipsi = 0.5 * (row[f"{cond}_L_C3_{metric}"] + row[f"{cond}_R_C4_{metric}"])
            row[f"{cond}_Contra_C34_{metric}"] = contra
            row[f"{cond}_Ipsi_C34_{metric}"] = ipsi
            row[f"{cond}_Lat_C34_{metric}"] = contra - ipsi

            contra_m = 0.5 * (row[f"{cond}_L_MotR_{metric}"] + row[f"{cond}_R_MotL_{metric}"])
            ipsi_m = 0.5 * (row[f"{cond}_L_MotL_{metric}"] + row[f"{cond}_R_MotR_{metric}"])
            row[f"{cond}_Contra_Mot_{metric}"] = contra_m
            row[f"{cond}_Ipsi_Mot_{metric}"] = ipsi_m
            row[f"{cond}_Lat_Mot_{metric}"] = contra_m - ipsi_m

    return row


def paired_stat(df, col_a, col_b, label):
    a, b = df[col_a].values, df[col_b].values
    diff = b - a
    t, pt = ttest_rel(b, a)
    _, pw = wilcoxon(diff)
    print(
        f"  {label:46s}: {a.mean():+.4f} -> {b.mean():+.4f} "
        f"(diff={diff.mean():+.4f}, t={t:+.3f}, p_t={pt:.3e}, p_w={pw:.3e})"
    )


def main():
    t0 = time.time()
    montage = mne.channels.make_standard_montage("standard_1005")

    # --- COHORT 1: EEGBCI (109 subjects) ---
    subs_eb = sorted(d for d in os.listdir(EEGBCI_ROOT) if d.startswith("S"))
    print(f"Running Cohort 1 (EEGBCI, N={len(subs_eb)})...")
    rows_eb = []
    for i, s in enumerate(subs_eb, 1):
        r = process_eegbci_subject(s, montage)
        if r is not None:
            rows_eb.append(r)
        if i % 20 == 0 or i == len(subs_eb):
            pd.DataFrame(rows_eb).to_csv(OUT_EEGBCI, index=False)
            print(f"  [EEGBCI {i:03d}/{len(subs_eb)}] elapsed={time.time()-t0:.1f}s")
    df_eb = pd.DataFrame(rows_eb)
    df_eb.to_csv(OUT_EEGBCI, index=False)

    print("\n================ COHORT 1: EEGBCI (N={}) ================".format(len(df_eb)))
    print(
        f"QC mean R^2 [2-30 Hz]: ME_C3={df_eb['ME_Task_C3_r2'].mean():.4f}, "
        f"MI_C3={df_eb['MI_Task_C3_r2'].mean():.4f}, Rest_C3={df_eb['ME_Rest_C3_r2'].mean():.4f}"
    )

    print("\n--- 1. Rest (T0) -> Task Shift in Periodic & Aperiodic Parameters (Motor ROI) ---")
    paired_stat(df_eb, "ME_Rest_MotL_exp", "ME_Contra_Mot_exp", "ME: Rest -> Contra M1 1/f Exp [2-30]")
    paired_stat(df_eb, "MI_Rest_MotL_exp", "MI_Contra_Mot_exp", "MI: Rest -> Contra M1 1/f Exp [2-30]")
    paired_stat(df_eb, "ME_Rest_MotL_per_mu", "ME_Contra_Mot_per_mu", "ME: Rest -> Contra M1 Periodic Mu")
    paired_stat(df_eb, "MI_Rest_MotL_per_mu", "MI_Contra_Mot_per_mu", "MI: Rest -> Contra M1 Periodic Mu")
    paired_stat(df_eb, "ME_Rest_MotL_per_beta", "ME_Contra_Mot_per_beta", "ME: Rest -> Contra M1 Periodic Beta")
    paired_stat(df_eb, "MI_Rest_MotL_per_beta", "MI_Contra_Mot_per_beta", "MI: Rest -> Contra M1 Periodic Beta")

    print("\n--- 2. Direct ME vs MI Dissociation (Contralateral Motor & Spatial Specificity) ---")
    paired_stat(df_eb, "ME_Contra_Mot_exp", "MI_Contra_Mot_exp", "Contra Motor 1/f Exp [2-30] (ME vs MI)")
    paired_stat(df_eb, "ME_Contra_Mot_exp40", "MI_Contra_Mot_exp40", "Contra Motor 1/f Exp [2-40] (ME vs MI)")
    paired_stat(df_eb, "ME_Contra_Mot_per_mu", "MI_Contra_Mot_per_mu", "Contra Motor Periodic Mu (ME vs MI)")
    paired_stat(df_eb, "ME_Contra_Mot_per_beta", "MI_Contra_Mot_per_beta", "Contra Motor Periodic Beta (ME vs MI)")
    paired_stat(df_eb, "ME_Task_Temp_exp", "MI_Task_Temp_exp", "EMG Ctrl Temporal 1/f Exp (ME vs MI)")
    paired_stat(df_eb, "ME_Task_PO_exp", "MI_Task_PO_exp", "Visual Ctrl PO 1/f Exp (ME vs MI)")

    print("\n--- 3. Contralateral vs Ipsilateral Asymmetry (EMG-Invariant Lateralization!) ---")
    paired_stat(df_eb, "ME_Ipsi_C34_exp", "ME_Contra_C34_exp", "ME: Ipsi vs Contra C3/C4 1/f Exp [2-30]")
    paired_stat(df_eb, "MI_Ipsi_C34_exp", "MI_Contra_C34_exp", "MI: Ipsi vs Contra C3/C4 1/f Exp [2-30]")
    paired_stat(df_eb, "ME_Ipsi_C34_per_mu", "ME_Contra_C34_per_mu", "ME: Ipsi vs Contra C3/C4 Periodic Mu")
    paired_stat(df_eb, "MI_Ipsi_C34_per_mu", "MI_Contra_C34_per_mu", "MI: Ipsi vs Contra C3/C4 Periodic Mu")
    paired_stat(df_eb, "ME_Ipsi_C34_per_beta", "ME_Contra_C34_per_beta", "ME: Ipsi vs Contra C3/C4 Periodic Beta")
    paired_stat(df_eb, "MI_Ipsi_C34_per_beta", "MI_Contra_C34_per_beta", "MI: Ipsi vs Contra C3/C4 Periodic Beta")

    # EMG regression check on ME - MI Contra Mot exp
    d_exp = df_eb["MI_Contra_Mot_exp"] - df_eb["ME_Contra_Mot_exp"]
    d_emg = df_eb["MI_Contra_Mot_hf_emg"] - df_eb["ME_Contra_Mot_hf_emg"]
    d_temp = df_eb["MI_Task_Temp_exp"] - df_eb["ME_Task_Temp_exp"]
    X_reg = sm.add_constant(np.column_stack([d_emg, d_temp]))
    ols = sm.OLS(d_exp, X_reg).fit()
    print(
        f"\n  EMG-controlled OLS for (MI - ME) Contra Motor 1/f Exp: "
        f"intercept={ols.params['const']:+.4f} (t={ols.tvalues['const']:+.3f}, p={ols.pvalues['const']:.3e}), "
        f"beta_hf_emg={ols.params['x1']:+.4f} (p={ols.pvalues['x1']:.3e}), "
        f"beta_temp_exp={ols.params['x2']:+.4f} (p={ols.pvalues['x2']:.3e})"
    )

    # --- COHORT 2: Chang2025 (28 subjects, ME vs MI vs VR) ---
    subs_ch = sorted(
        d for d in os.listdir(CHANG_ROOT)
        if d.startswith("S") and os.path.isdir(os.path.join(CHANG_ROOT, d))
    )
    print(f"\nRunning Cohort 2 (Chang2025, N={len(subs_ch)})...")
    t1 = time.time()
    rows_ch = []
    for i, s in enumerate(subs_ch, 1):
        r = process_chang_subject(s, montage)
        if r is not None:
            rows_ch.append(r)
        if i % 7 == 0 or i == len(subs_ch):
            pd.DataFrame(rows_ch).to_csv(OUT_CHANG, index=False)
            print(f"  [Chang2025 {i:02d}/{len(subs_ch)}] elapsed={time.time()-t1:.1f}s")
    df_ch = pd.DataFrame(rows_ch)
    df_ch.to_csv(OUT_CHANG, index=False)

    print("\n================ COHORT 2: CHANG2025 (N={}) ================".format(len(df_ch)))
    print(
        f"QC mean R^2 [2-30 Hz]: ME_C3={df_ch['ME_Task_C3_r2'].mean():.4f}, "
        f"MI_C3={df_ch['MI_Task_C3_r2'].mean():.4f}, VR_C3={df_ch['VR_Task_C3_r2'].mean():.4f}"
    )
    paired_stat(df_ch, "ME_Contra_Mot_exp", "MI_Contra_Mot_exp", "Chang ME vs MI: Contra Motor 1/f Exp")
    paired_stat(df_ch, "ME_Contra_Mot_per_mu", "MI_Contra_Mot_per_mu", "Chang ME vs MI: Contra Motor Periodic Mu")
    paired_stat(df_ch, "ME_Contra_Mot_per_beta", "MI_Contra_Mot_per_beta", "Chang ME vs MI: Contra Motor Periodic Beta")
    paired_stat(df_ch, "MI_Contra_Mot_exp", "VR_Contra_Mot_exp", "Chang MI vs VR: Contra Motor 1/f Exp")
    paired_stat(df_ch, "MI_Contra_Mot_per_mu", "VR_Contra_Mot_per_mu", "Chang MI vs VR: Contra Motor Periodic Mu")
    paired_stat(df_ch, "MI_Contra_Mot_per_beta", "VR_Contra_Mot_per_beta", "Chang MI vs VR: Contra Motor Periodic Beta")
    paired_stat(df_ch, "MI_Task_PO_exp", "VR_Task_PO_exp", "Chang MI vs VR: PO 1/f Exp")
    paired_stat(df_ch, "MI_Task_PO_per_mu", "VR_Task_PO_per_mu", "Chang MI vs VR: PO Periodic Mu")
    paired_stat(df_ch, "ME_Ipsi_C34_exp", "ME_Contra_C34_exp", "Chang ME: Ipsi vs Contra C3/C4 1/f Exp")
    paired_stat(df_ch, "MI_Ipsi_C34_exp", "MI_Contra_C34_exp", "Chang MI: Ipsi vs Contra C3/C4 1/f Exp")
    paired_stat(df_ch, "VR_Ipsi_C34_exp", "VR_Contra_C34_exp", "Chang VR: Ipsi vs Contra C3/C4 1/f Exp")

    print(f"\nTotal runtime: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
