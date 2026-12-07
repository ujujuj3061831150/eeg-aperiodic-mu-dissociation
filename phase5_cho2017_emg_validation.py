"""
Phase 5 External Validation: Cho et al. (2017, GigaScience; GigaDB 10.5524/100295, N = 52)
Simultaneous 64-channel EEG + 4-channel forearm EMG validation of the ME-MI 2x2 crossover
interaction and standalone resting-state M1 mu association.

Reads raw MATLAB files (s01.mat..s52.mat) from CHO2017_ROOT (configurable via paths_config.py
or the CHO2017_ROOT environment variable) and exports participant-level metrics to
phase5_cho2017_emg_validation.csv.

Pre-locked protocol:
  - 64-ch BioSemi EEG (512 Hz -> 256 Hz) mapped to standard_1005 montage
  - Source branch: 1-45 Hz FIR, common average reference, fsaverage eLORETA (6 bilateral aparc ROIs)
  - Sensor branch: 1-55 Hz FIR, common average reference, spherical-spline CSD (C3/C4 and 3-ch Mot)
  - Fixed task window: [0.5, 3.0] s post-cue (2.5 s within 3.0 s cue); Welch nperseg = 2.0 s (50% overlap)
  - SpecParam [2, 30] Hz fixed aperiodic mode
  - EMG screening: 4 forearm EMG channels bandpass filtered 20-200 Hz (4th-order zero-phase Butterworth);
    per-trial ratio = task [0.5, 3.0] s RMS / pre-cue [-1.5, -0.2] s baseline RMS (max across 4 channels)
  - Primary strict validation: exclude MI trials with max EMG ratio > 1.5, require >= 20 clean MI trials
    per hand (n = 50/52; S29 and S34 excluded), and average 20 seeded 20-trial/hand draws matching ME (20/hand).
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import butter, filtfilt, welch
from scipy.stats import ttest_rel, wilcoxon, pearsonr, spearmanr, t as student_t
from statsmodels.stats.multitest import multipletests
import mne
from specparam import SpectralModel

from paths_config import CHO2017_ROOT, FS_DIR, SUBJECTS_DIR, project_path

mne.set_log_level("ERROR")
warnings.filterwarnings("ignore")

OUT_CSV = project_path("phase5_cho2017_emg_validation.csv")

ROI_PAIRS = [
    ("M1", "precentral"),
    ("S1", "postcentral"),
    ("SMA", "superiorfrontal"),
    ("PMd", "caudalmiddlefrontal"),
    ("PPC", "superiorparietal"),
    ("Occ", "lateraloccipital"),
]
ROI_ORDER = []
for short, _ in ROI_PAIRS:
    ROI_ORDER.extend([f"{short}_L", f"{short}_R"])

BIOSEMI64_NAMES = mne.channels.make_standard_montage("biosemi64").ch_names
STD1005_MONTAGE = mne.channels.make_standard_montage("standard_1005")


def build_shared_eloreta():
    """Build exact linear eLORETA spatial filter (12, 64) for BioSemi64 on fsaverage."""
    src = mne.read_source_spaces(os.path.join(FS_DIR, "bem", "fsaverage-ico-5-src.fif"))
    bem = os.path.join(FS_DIR, "bem", "fsaverage-5120-5120-5120-bem-sol.fif")
    trans = os.path.join(FS_DIR, "bem", "fsaverage-trans.fif")
    all_labels = mne.read_labels_from_annot("fsaverage", parc="aparc", subjects_dir=SUBJECTS_DIR)
    lbl_dict = {l.name: l for l in all_labels}
    labels_sel = []
    for _, aparc_base in ROI_PAIRS:
        labels_sel.append(lbl_dict[f"{aparc_base}-lh"])
        labels_sel.append(lbl_dict[f"{aparc_base}-rh"])

    info = mne.create_info(BIOSEMI64_NAMES, sfreq=256.0, ch_types="eeg")
    info.set_montage(STD1005_MONTAGE, on_missing="ignore")
    dummy = mne.io.RawArray(np.zeros((64, 100)), info)
    dummy.set_eeg_reference("average", projection=True)
    info = dummy.info

    fwd = mne.make_forward_solution(info, trans=trans, src=src, bem=bem, eeg=True, mindist=5.0, n_jobs=1)
    cov = mne.make_ad_hoc_cov(info)
    inv = mne.minimum_norm.make_inverse_operator(info, fwd, cov, loose=0.2, depth=0.8)
    evk_id = mne.EvokedArray(np.eye(64), info, tmin=0.0)
    stc_id = mne.minimum_norm.apply_inverse(evk_id, inv, lambda2=1.0 / 9.0, method="eLORETA", pick_ori="normal")
    W_roi = mne.extract_label_time_course(stc_id, labels_sel, src, mode="mean_flip")
    return W_roi, info


def fit_specparam(freqs, psd, fit_range=(2.0, 30.0)):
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
    f_mask = (freqs >= fit_range[0]) & (freqs <= fit_range[1])
    f_sub = freqs[f_mask]
    log_psd = np.log10(np.maximum(psd[f_mask], 1e-30))
    resid = log_psd - (off - exp * np.log10(f_sub))
    mu_m = (f_sub >= 8.0) & (f_sub <= 13.0)
    be_m = (f_sub >= 13.0) & (f_sub <= 30.0)
    return exp, float(np.mean(resid[mu_m])), float(np.mean(resid[be_m])), r2


def extract_emg_ratios(arr_68, ev_vec, srate=512.0):
    """Per-trial task [0.5, 3.0] s / pre-cue [-1.5, -0.2] s RMS ratio across 4 EMG channels."""
    b, a = butter(4, [20.0, 200.0], btype="bandpass", fs=srate)
    emg = arr_68[64:68, :].astype(np.float64)
    emg = emg - np.mean(emg, axis=-1, keepdims=True)
    emg_bp = filtfilt(b, a, emg, axis=-1)
    idx = np.where(ev_vec == 1)[0]
    ratios = np.zeros((len(idx), 4), dtype=np.float64)
    for k, i0 in enumerate(idx):
        b0 = max(0, i0 - int(1.5 * srate))
        b1 = max(b0 + 10, i0 - int(0.2 * srate))
        t0 = i0 + int(0.5 * srate)
        t1 = min(emg_bp.shape[1], i0 + int(3.0 * srate))
        b_rms = np.sqrt(np.mean(emg_bp[:, b0:b1] ** 2, axis=-1))
        t_rms = np.sqrt(np.mean(emg_bp[:, t0:t1] ** 2, axis=-1))
        ratios[k] = t_rms / (b_rms + 1e-9)
    return ratios


def preprocess_eeg_epochs(arr_68, ev_vec, srate, W_roi):
    eeg_v = arr_68[:64, :].astype(np.float64) * 1e-6
    eeg_v -= np.mean(eeg_v, axis=-1, keepdims=True)
    idx_orig = np.where(ev_vec == 1)[0]

    info_raw = mne.create_info(BIOSEMI64_NAMES, sfreq=float(srate), ch_types="eeg")
    info_raw.set_montage(STD1005_MONTAGE, on_missing="ignore")

    raw_src = mne.io.RawArray(eeg_v.copy(), info_raw)
    raw_src.set_eeg_reference("average", projection=True)
    raw_src.filter(1.0, 45.0, fir_design="firwin")
    raw_src.resample(256.0, npad="auto")
    raw_src.apply_proj()
    sf = 256.0
    idx_256 = np.round(idx_orig * (sf / float(srate))).astype(int)

    t0_off, t1_off = int(0.5 * sf), int(3.0 * sf)
    data_src = raw_src.get_data()
    ep_list, valid_idx = [], []
    for k, i0 in enumerate(idx_256):
        if i0 + t1_off <= data_src.shape[1]:
            ep_list.append(data_src[:, i0 + t0_off : i0 + t1_off])
            valid_idx.append(k)
    tcs = np.einsum("rc,ect->ert", W_roi, np.stack(ep_list, axis=0))
    nperseg = min(int(2.0 * sf), tcs.shape[-1])
    freqs, psds_src = welch(tcs, fs=sf, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)

    raw_csd = mne.io.RawArray(eeg_v.copy(), info_raw)
    raw_csd.set_eeg_reference("average", projection=False)
    raw_csd.filter(1.0, 55.0, fir_design="firwin")
    raw_csd.resample(256.0, npad="auto")
    events = np.column_stack([idx_256[valid_idx], np.zeros(len(valid_idx), dtype=int), np.ones(len(valid_idx), dtype=int)])
    ep_mne = mne.Epochs(raw_csd, events, {"cue": 1}, tmin=0.5, tmax=3.0, baseline=None, preload=True)
    ep_csd = mne.preprocessing.compute_current_source_density(ep_mne)
    _, psds_csd = welch(ep_csd.get_data(), fs=sf, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
    return freqs, psds_src, psds_csd, np.array(valid_idx)


def summarize_from_psds(freqs, psdL_src, psdR_src, psdL_csd, psdR_csd, prefix, primary_only=False):
    out = {}
    rois = ROI_PAIRS[:2] if primary_only else ROI_PAIRS
    for short, _ in rois:
        iL, iR = ROI_ORDER.index(f"{short}_L"), ROI_ORDER.index(f"{short}_R")
        eL_L, mL_L, bL_L, rL_L = fit_specparam(freqs, psdL_src[iL])
        eL_R, mL_R, bL_R, rL_R = fit_specparam(freqs, psdL_src[iR])
        eR_L, mR_L, bR_L, rR_L = fit_specparam(freqs, psdR_src[iL])
        eR_R, mR_R, bR_R, rR_R = fit_specparam(freqs, psdR_src[iR])
        for feat, (c1, c2, i1, i2) in [
            ("exp", (eL_R, eR_L, eL_L, eR_R)),
            ("mu", (mL_R, mR_L, mL_L, mR_R)),
            ("beta", (bL_R, bR_L, bL_L, bR_R)),
            ("r2", (rL_R, rR_L, rL_L, rR_R)),
        ]:
            contra, ipsi = 0.5 * (c1 + c2), 0.5 * (i1 + i2)
            out[f"{prefix}_{short}_Contra_{feat}"] = contra
            out[f"{prefix}_{short}_Ipsi_{feat}"] = ipsi
            if feat != "r2":
                out[f"{prefix}_{short}_Lat_{feat}"] = contra - ipsi

    iC3, iC4 = BIOSEMI64_NAMES.index("C3"), BIOSEMI64_NAMES.index("C4")
    motL = [BIOSEMI64_NAMES.index(c) for c in ("FC3", "C3", "CP3")]
    motR = [BIOSEMI64_NAMES.index(c) for c in ("FC4", "C4", "CP4")]
    for tag, idxL, idxR in [("C34", [iC3], [iC4]), ("Mot", motL, motR)]:
        eL_L, mL_L, _, rL_L = fit_specparam(freqs, np.mean(psdL_csd[idxL], axis=0))
        eL_R, mL_R, _, rL_R = fit_specparam(freqs, np.mean(psdL_csd[idxR], axis=0))
        eR_L, mR_L, _, rR_L = fit_specparam(freqs, np.mean(psdR_csd[idxL], axis=0))
        eR_R, mR_R, _, rR_R = fit_specparam(freqs, np.mean(psdR_csd[idxR], axis=0))
        out[f"{prefix}_{tag}_Contra_exp"] = 0.5 * (eL_R + eR_L)
        out[f"{prefix}_{tag}_Ipsi_exp"] = 0.5 * (eL_L + eR_R)
        out[f"{prefix}_{tag}_Lat_exp"] = out[f"{prefix}_{tag}_Contra_exp"] - out[f"{prefix}_{tag}_Ipsi_exp"]
        out[f"{prefix}_{tag}_Contra_mu"] = 0.5 * (mL_R + mR_L)
        out[f"{prefix}_{tag}_Ipsi_mu"] = 0.5 * (mL_L + mR_R)
        out[f"{prefix}_{tag}_Lat_mu"] = out[f"{prefix}_{tag}_Contra_mu"] - out[f"{prefix}_{tag}_Ipsi_mu"]
        out[f"{prefix}_{tag}_r2"] = 0.25 * (rL_L + rL_R + rR_L + rR_R)
    return out


def process_subject(sub_num, mat_path, W_roi):
    t0 = time.time()
    eeg = sio.loadmat(mat_path, squeeze_me=True, struct_as_record=False)["eeg"]
    srate = float(eeg.srate)
    row = {"subject": f"S{sub_num:02d}", "srate": srate}

    meL_rat = extract_emg_ratios(eeg.movement_left, eeg.movement_event, srate)
    meR_rat = extract_emg_ratios(eeg.movement_right, eeg.movement_event, srate)
    miL_rat = extract_emg_ratios(eeg.imagery_left, eeg.imagery_event, srate)
    miR_rat = extract_emg_ratios(eeg.imagery_right, eeg.imagery_event, srate)

    freqs, meL_src, meL_csd, v_meL = preprocess_eeg_epochs(eeg.movement_left, eeg.movement_event, srate, W_roi)
    _, meR_src, meR_csd, v_meR = preprocess_eeg_epochs(eeg.movement_right, eeg.movement_event, srate, W_roi)
    _, miL_src, miL_csd, v_miL = preprocess_eeg_epochs(eeg.imagery_left, eeg.imagery_event, srate, W_roi)
    _, miR_src, miR_csd, v_miR = preprocess_eeg_epochs(eeg.imagery_right, eeg.imagery_event, srate, W_roi)

    meL_rat, meR_rat = meL_rat[v_meL], meR_rat[v_meR]
    miL_rat, miR_rat = miL_rat[v_miL], miR_rat[v_miR]

    row["n_me_L"], row["n_me_R"] = len(v_meL), len(v_meR)
    row["n_mi_L"], row["n_mi_R"] = len(v_miL), len(v_miR)
    row["ME_emg_active_med"] = float(0.5 * (np.median(meL_rat[:, :2].max(axis=1)) + np.median(meR_rat[:, 2:].max(axis=1))))
    row["ME_emg_inactive_med"] = float(0.5 * (np.median(meL_rat[:, 2:].max(axis=1)) + np.median(meR_rat[:, :2].max(axis=1))))
    row["MI_emg_active_med"] = float(0.5 * (np.median(miL_rat[:, :2].max(axis=1)) + np.median(miR_rat[:, 2:].max(axis=1))))
    row["MI_emg_max4_med"] = float(0.5 * (np.median(miL_rat.max(axis=1)) + np.median(miR_rat.max(axis=1))))

    row.update(summarize_from_psds(freqs, meL_src.mean(0), meR_src.mean(0), meL_csd.mean(0), meR_csd.mean(0), "ME"))
    row.update(summarize_from_psds(freqs, miL_src.mean(0), miR_src.mean(0), miL_csd.mean(0), miR_csd.mean(0), "MI_all"))

    rng = np.random.default_rng(202600 + sub_num)
    n_draws = 20
    nL_m, nR_m = min(len(v_meL), len(v_miL)), min(len(v_meR), len(v_miR))
    accum = {}
    for _ in range(n_draws):
        iL = rng.choice(len(v_miL), size=nL_m, replace=False)
        iR = rng.choice(len(v_miR), size=nR_m, replace=False)
        res_d = summarize_from_psds(freqs, miL_src[iL].mean(0), miR_src[iR].mean(0), miL_csd[iL].mean(0), miR_csd[iR].mean(0), "MI_match", primary_only=True)
        for k, v in res_d.items():
            accum.setdefault(k, []).append(v)
    for k, vals in accum.items():
        row[k] = float(np.mean(vals))

    maxL, maxR = miL_rat.max(axis=1), miR_rat.max(axis=1)
    for thr, tag in [(1.5, "MI_emg15"), (1.2, "MI_emg12")]:
        keepL, keepR = maxL <= thr, maxR <= thr
        row[f"n_mi_{tag.split('_')[1]}_L"] = int(keepL.sum())
        row[f"n_mi_{tag.split('_')[1]}_R"] = int(keepR.sum())
        row[f"{tag}_keep_pct"] = float(100.0 * (keepL.sum() + keepR.sum()) / (len(keepL) + len(keepR)))
        if keepL.sum() >= 5 and keepR.sum() >= 5:
            row.update(summarize_from_psds(freqs, miL_src[keepL].mean(0), miR_src[keepR].mean(0), miL_csd[keepL].mean(0), miR_csd[keepR].mean(0), tag, primary_only=True))
            if thr == 1.5:
                idx_kL, idx_kR = np.where(keepL)[0], np.where(keepR)[0]
                nL_c, nR_c = min(len(v_meL), len(idx_kL)), min(len(v_meR), len(idx_kR))
                accum_c = {}
                for _ in range(n_draws):
                    iL = rng.choice(idx_kL, size=nL_c, replace=False)
                    iR = rng.choice(idx_kR, size=nR_c, replace=False)
                    res_d = summarize_from_psds(freqs, miL_src[iL].mean(0), miR_src[iR].mean(0), miL_csd[iL].mean(0), miR_csd[iR].mean(0), "MI_emg15m", primary_only=True)
                    for k, v in res_d.items():
                        accum_c.setdefault(k, []).append(v)
                for k, vals in accum_c.items():
                    row[k] = float(np.mean(vals))

    row["strict20_emg15"] = bool((row["n_mi_emg15_L"] >= 20) and (row["n_mi_emg15_R"] >= 20))

    k75L, k75R = maxL <= np.quantile(maxL, 0.75), maxR <= np.quantile(maxR, 0.75)
    row.update(summarize_from_psds(freqs, miL_src[k75L].mean(0), miR_src[k75R].mean(0), miL_csd[k75L].mean(0), miR_csd[k75R].mean(0), "MI_emgq75", primary_only=True))

    if hasattr(eeg, "rest") and isinstance(eeg.rest, np.ndarray) and eeg.rest.shape[0] >= 64:
        r_v = eeg.rest[:64, :].astype(np.float64) * 1e-6
        r_v -= np.mean(r_v, axis=-1, keepdims=True)
        info_r = mne.create_info(BIOSEMI64_NAMES, sfreq=srate, ch_types="eeg")
        info_r.set_montage(STD1005_MONTAGE, on_missing="ignore")
        raw_r = mne.io.RawArray(r_v, info_r)
        raw_r.set_eeg_reference("average", projection=True)
        raw_r.filter(1.0, 45.0, fir_design="firwin")
        raw_r.resample(256.0, npad="auto")
        raw_r.apply_proj()
        fr_r, psd_r = welch(W_roi @ raw_r.get_data(), fs=256.0, nperseg=512, noverlap=256, axis=-1)
        for short in ("M1", "S1"):
            iL, iR = ROI_ORDER.index(f"{short}_L"), ROI_ORDER.index(f"{short}_R")
            eL, mL, _, rL = fit_specparam(fr_r, psd_r[iL])
            eR, mR, _, rR = fit_specparam(fr_r, psd_r[iR])
            row[f"Rest_{short}_exp"] = 0.5 * (eL + eR)
            row[f"Rest_{short}_mu"] = 0.5 * (mL + mR)
            row[f"Rest_{short}_r2"] = 0.5 * (rL + rR)

    row["proc_sec"] = round(time.time() - t0, 2)
    return row


def summarize_csv(csv_path=OUT_CSV):
    df = pd.read_csv(csv_path)

    def xscore(d, roi, mi_tag):
        me_e, mi_e = d[f"ME_{roi}_Lat_exp"].to_numpy(), d[f"{mi_tag}_{roi}_Lat_exp"].to_numpy()
        me_m, mi_m = -d[f"ME_{roi}_Lat_mu"].to_numpy(), -d[f"{mi_tag}_{roi}_Lat_mu"].to_numpy()
        ok = np.isfinite(me_e) & np.isfinite(mi_e) & np.isfinite(me_m) & np.isfinite(mi_m)
        me_e, mi_e, me_m, mi_m = me_e[ok], mi_e[ok], me_m[ok], mi_m[ok]
        return (me_e - mi_e) / np.concatenate([me_e, mi_e]).std(ddof=1) - (me_m - mi_m) / np.concatenate([me_m, mi_m]).std(ddof=1)

    d50 = df[df["strict20_emg15"]].copy()
    print(f"=== Cho2017 External Validation Summary (N={len(df)}, strict 20/hand EMG<=1.5x n={len(d50)}) ===")
    pvals, rows = [], []
    for roi in ("S1", "M1", "C34"):
        v = xscore(d50, roi, "MI_emg15m")
        n, m, sd = len(v), v.mean(), v.std(ddof=1)
        lo, hi = student_t.interval(0.95, df=n - 1, loc=m, scale=sd / np.sqrt(n))
        t, pt = ttest_rel(v, np.zeros_like(v))
        _, pw = wilcoxon(v)
        pvals.append(pt)
        rows.append((roi, n, m, lo, hi, m / sd, t, pt, pw))
    _, pfdr, _, _ = multipletests(pvals, method="fdr_bh")
    for (roi, n, m, lo, hi, dz, t, pt, pw), q in zip(rows, pfdr):
        print(f"  {roi:3s} (n={n}): X={m:+.3f} [{lo:+.3f}, {hi:+.3f}], dz={dz:+.3f}, t={t:+.3f}, p_t={pt:.3e}, p_FDR={q:.3e}, p_w={pw:.3e}")
    r, p = pearsonr(df["Rest_M1_mu"], df["MI_all_M1_Lat_mu"])
    rho, ps = spearmanr(df["Rest_M1_mu"], df["MI_all_M1_Lat_mu"])
    print(f"  Standalone Rest M1 mu vs MI M1 Lat mu (n={len(df)}): r={r:+.3f} (p={p:.2e}), rho={rho:+.3f} (p={ps:.2e})")


def main():
    W_roi, _ = build_shared_eloreta()
    rows = []
    for s in range(1, 53):
        fp = os.path.join(CHO2017_ROOT, f"s{s:02d}.mat")
        if not os.path.exists(fp):
            raise FileNotFoundError(f"Missing {fp}; download GigaDB 10.5524/100295 into CHO2017_ROOT.")
        rows.append(process_subject(s, fp, W_roi))
        if s % 10 == 0 or s == 52:
            pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
            print(f"  [Cho2017 {s:02d}/52] saved -> {OUT_CSV}")
    summarize_csv(OUT_CSV)


if __name__ == "__main__":
    main()
