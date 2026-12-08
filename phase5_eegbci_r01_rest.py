"""
Phase 5 Standalone Resting-State Validation in PhysioNet EEGBCI (R01, eyes open, n = 109).

Processes the 1-minute standalone eyes-open baseline run (R01) across all 109 EEGBCI
participants using the identical eLORETA + Welch + specparam core as phase2_2_source_space.py,
and tests whether standalone resting M1 periodic mu power predicts MI M1 mu lateralization
(directly parallel to Cho2017 standalone eyes-open rest).
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
import mne
from scipy.signal import welch
from scipy.stats import pearsonr, spearmanr
import statsmodels.formula.api as smf

from paths_config import EEGBCI_ROOT, FS_DIR, SUBJECTS_DIR, project_path
from phase2_2_source_space import ROI_ORDER, ROI_PAIRS, build_roi_operator, fit_specparam

mne.set_log_level("ERROR")
warnings.filterwarnings("ignore")

OUT_CSV = project_path("phase5_eegbci_r01_rest.csv")
SRC_CSV = project_path("phase2_2_source_eegbci.csv")


def fisher_ci(r, n):
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    lo, hi = np.tanh(z - 1.959964 * se), np.tanh(z + 1.959964 * se)
    return float(lo), float(hi)


def main():
    t0 = time.time()
    src = mne.read_source_spaces(os.path.join(FS_DIR, "bem", "fsaverage-ico-5-src.fif"))
    bem = os.path.join(FS_DIR, "bem", "fsaverage-5120-5120-5120-bem-sol.fif")
    trans = os.path.join(FS_DIR, "bem", "fsaverage-trans.fif")
    all_labels = mne.read_labels_from_annot("fsaverage", parc="aparc", subjects_dir=SUBJECTS_DIR)
    lbl_dict = {l.name: l for l in all_labels}
    labels_sel = []
    for _, aparc_base in ROI_PAIRS:
        labels_sel.append(lbl_dict[f"{aparc_base}-lh"])
        labels_sel.append(lbl_dict[f"{aparc_base}-rh"])
    montage = mne.channels.make_standard_montage("standard_1005")

    subs = [f"S{i:03d}" for i in range(1, 110)]
    W_cache = {}
    rows = []

    for idx, sub in enumerate(subs, 1):
        fp = os.path.join(EEGBCI_ROOT, sub, f"{sub}R01.edf")
        if not os.path.exists(fp):
            raise FileNotFoundError(f"Missing standalone eyes-open rest file: {fp}")
        raw = mne.io.read_raw_edf(fp, preload=True)
        orig_sfreq = float(raw.info["sfreq"])
        dur_s = float(raw.n_times / orig_sfreq)
        mne.datasets.eegbci.standardize(raw)
        raw.set_montage(montage, on_missing="ignore")
        raw.set_eeg_reference("average", projection=True)
        raw.apply_proj()
        raw.filter(1.0, 45.0, fir_design="firwin")
        if raw.info["sfreq"] != 160.0:
            raw.resample(160.0, npad="auto")

        key = tuple(raw.ch_names)
        if key not in W_cache:
            W_cache[key] = build_roi_operator(raw.info, src, bem, trans, labels_sel)
        W = W_cache[key]

        data = raw.get_data()  # (n_ch, n_times)
        tcs = W @ data  # (12, n_times)
        sfreq = float(raw.info["sfreq"])
        nperseg = int(2.0 * sfreq)
        freqs, psd = welch(tcs, fs=sfreq, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)

        row = {"subject": sub, "orig_sfreq": orig_sfreq, "dur_s": dur_s}
        for short, _ in ROI_PAIRS:
            iL, iR = ROI_ORDER.index(f"{short}_L"), ROI_ORDER.index(f"{short}_R")
            eL, mL, bL, r2L = fit_specparam(freqs, psd[iL], (2.0, 30.0))
            eR, mR, bR, r2R = fit_specparam(freqs, psd[iR], (2.0, 30.0))
            row[f"R01_{short}_exp"] = 0.5 * (eL + eR)
            row[f"R01_{short}_mu"] = 0.5 * (mL + mR)
            row[f"R01_{short}_beta"] = 0.5 * (bL + bR)
            row[f"R01_{short}_r2"] = 0.5 * (r2L + r2R)
        rows.append(row)
        if idx % 25 == 0 or idx == len(subs):
            print(f"  [EEGBCI R01 {idx:03d}/{len(subs)}] elapsed={time.time()-t0:.1f}s")

    df_r01 = pd.DataFrame(rows)
    df_r01.to_csv(OUT_CSV, index=False)

    df_src = pd.read_csv(SRC_CSV)
    m = pd.merge(df_src, df_r01, on="subject", how="inner")
    n = len(m)
    print(f"\n=== EEGBCI Standalone Eyes-Open Rest (R01, n={n}) ===")
    print(f"Duration range: {m['dur_s'].min():.1f}--{m['dur_s'].max():.1f} s; median M1 R2={m['R01_M1_r2'].median():.3f}")

    # 1. R01 M1 mu -> MI M1 mu lateralization
    r_mu, p_mu = pearsonr(m["R01_M1_mu"], m["MI_M1_Lat_mu"])
    lo_mu, hi_mu = fisher_ci(r_mu, n)
    rho_mu, prho_mu = spearmanr(m["R01_M1_mu"], m["MI_M1_Lat_mu"])
    print(f"R01 M1 mu vs MI M1 Lat_mu: r = {r_mu:+.4f}, 95% CI [{lo_mu:+.3f}, {hi_mu:+.3f}], p = {p_mu:.3e} | rho = {rho_mu:+.4f}, p = {prho_mu:.3e}")

    # 2. R01 M1 exp -> ME M1 1/f lateralization (specificity contrast)
    r_exp, p_exp = pearsonr(m["R01_M1_exp"], m["ME_M1_Lat_exp"])
    lo_exp, hi_exp = fisher_ci(r_exp, n)
    m_pos = m[m["R01_M1_exp"] > 0]
    r_exp_p, p_exp_p = pearsonr(m_pos["R01_M1_exp"], m_pos["ME_M1_Lat_exp"])
    print(f"R01 M1 exp vs ME M1 Lat_exp: r = {r_exp:+.4f}, 95% CI [{lo_exp:+.3f}, {hi_exp:+.3f}], p = {p_exp:.4f} | pos exp (n={len(m_pos)}): r = {r_exp_p:+.4f}, p = {p_exp_p:.4f}")

    # 3. Consistency with T0 rest
    r_t0_mi, p_t0_mi = pearsonr(m["R01_M1_mu"], m["MI_Rest_M1_mu"])
    r_t0_me, p_t0_me = pearsonr(m["R01_M1_mu"], m["ME_Rest_M1_mu"])
    print(f"R01 vs T0 M1 mu: MI_T0 r = {r_t0_mi:+.4f} (p={p_t0_mi:.2e}); ME_T0 r = {r_t0_me:+.4f} (p={p_t0_me:.2e})")

    # 4. Hemisphere-level LME with R01 M1 mu
    long_df = pd.concat([
        pd.DataFrame({"subject": m["subject"], "hemi": 0.0, "mu": m["MI_M1_Ipsi_mu"], "rest": m["R01_M1_mu"]}),
        pd.DataFrame({"subject": m["subject"], "hemi": 1.0, "mu": m["MI_M1_Contra_mu"], "rest": m["R01_M1_mu"]}),
    ], ignore_index=True)
    lme = smf.mixedlm("mu ~ hemi * rest", long_df, groups=long_df["subject"]).fit(reml=True)
    print(f"LME Hemi x R01_Rest: beta = {lme.params['hemi:rest']:+.4f}, z = {lme.tvalues['hemi:rest']:+.3f}, p = {lme.pvalues['hemi:rest']:.3e}")


if __name__ == "__main__":
    main()
