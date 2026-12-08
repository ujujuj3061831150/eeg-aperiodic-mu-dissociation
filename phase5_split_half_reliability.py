"""
Phase 5 Odd-Even Split-Half Reliability Across All Three Cohorts
(EEGBCI n = 109, Chang2025 n = 28, Cho2017 N = 52 / strict EMG-screened n = 50).

Reuses the exact fsaverage eLORETA, Welch, and specparam (2-30 Hz, fixed) core from
phase2_2_source_space.py and phase5_cho2017_emg_validation.py, and computes odd-even
split-half correlations (Pearson r, Spearman-Brown r_SB with Fisher-z 95% CI, and
Spearman rho_SB) plus disattenuated resting-mu -> MI lateralization correlations.
"""

import glob
import os
import time
import warnings
import numpy as np
import pandas as pd
import mne
from scipy.signal import welch
from scipy.stats import pearsonr, spearmanr

from paths_config import CHANG_ROOT, CHO2017_ROOT, EEGBCI_ROOT, FS_DIR, SUBJECTS_DIR, project_path
from phase2_2_source_space import ROI_ORDER, ROI_PAIRS, build_roi_operator, fit_specparam
from phase5_cho2017_emg_validation import (
    BIOSEMI64_NAMES,
    STD1005_MONTAGE,
    build_shared_eloreta,
    extract_emg_ratios,
)

mne.set_log_level("ERROR")
warnings.filterwarnings("ignore")

OUT_CSV = project_path("phase5_split_half_reliability.csv")
ROI_SUBSET = ("M1", "S1", "SMA")


def sb_correct(r):
    """Spearman-Brown prophecy formula for split-half reliability."""
    if np.isnan(r):
        return np.nan
    return float((2.0 * r) / (1.0 + r)) if (1.0 + r) > 1e-12 else np.nan


def sb_stats(x_odd, x_even):
    """Compute r_half, r_SB, 95% CI of r_SB, and Spearman rho_SB."""
    x_odd = np.asarray(x_odd, dtype=float)
    x_even = np.asarray(x_even, dtype=float)
    valid = np.isfinite(x_odd) & np.isfinite(x_even)
    n = int(valid.sum())
    if n < 5:
        return {"n": n, "r_half": np.nan, "r_sb": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "rho_sb": np.nan}
    xo, xe = x_odd[valid], x_even[valid]
    r, _ = pearsonr(xo, xe)
    rho, _ = spearmanr(xo, xe)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    se = 1.0 / np.sqrt(n - 3)
    r_lo = float(np.tanh(z - 1.959964 * se))
    r_hi = float(np.tanh(z + 1.959964 * se))
    return {
        "n": n,
        "r_half": float(r),
        "r_sb": sb_correct(r),
        "ci_lo": sb_correct(r_lo),
        "ci_hi": sb_correct(r_hi),
        "rho_sb": sb_correct(rho),
    }


def split_half_from_ep_psds(freqs, psds_L, psds_R, prefix, rois=ROI_SUBSET):
    """Compute odd (0::2) and even (1::2) hemisphere-balanced metrics within each hand."""
    out = {}
    if len(psds_L) < 2 or len(psds_R) < 2:
        for half in ("odd", "even"):
            for short in rois:
                for feat in ("exp", "mu"):
                    out[f"{prefix}_{short}_Contra_{feat}_{half}"] = np.nan
                    out[f"{prefix}_{short}_Ipsi_{feat}_{half}"] = np.nan
                    out[f"{prefix}_{short}_Lat_{feat}_{half}"] = np.nan
        return out

    halves_L = {"odd": psds_L[0::2].mean(axis=0), "even": psds_L[1::2].mean(axis=0)}
    halves_R = {"odd": psds_R[0::2].mean(axis=0), "even": psds_R[1::2].mean(axis=0)}

    for half in ("odd", "even"):
        pL = halves_L[half]
        pR = halves_R[half]
        for short in rois:
            iL = ROI_ORDER.index(f"{short}_L")
            iR = ROI_ORDER.index(f"{short}_R")
            eL_L, mL_L, _, _ = fit_specparam(freqs, pL[iL], (2.0, 30.0))
            eL_R, mL_R, _, _ = fit_specparam(freqs, pL[iR], (2.0, 30.0))
            eR_L, mR_L, _, _ = fit_specparam(freqs, pR[iL], (2.0, 30.0))
            eR_R, mR_R, _, _ = fit_specparam(freqs, pR[iR], (2.0, 30.0))
            for feat, (c1, c2, i1, i2) in [("exp", (eL_R, eR_L, eL_L, eR_R)), ("mu", (mL_R, mR_L, mL_L, mR_R))]:
                contra = 0.5 * (c1 + c2)
                ipsi = 0.5 * (i1 + i2)
                out[f"{prefix}_{short}_Contra_{feat}_{half}"] = contra
                out[f"{prefix}_{short}_Ipsi_{feat}_{half}"] = ipsi
                out[f"{prefix}_{short}_Lat_{feat}_{half}"] = contra - ipsi
    return out


def split_half_interleaved_rest(freqs, psds_rest, prefix, rois=("M1", "S1")):
    """Split interleaved T0 epochs (0::2 vs 1::2) and average across L/R hemispheres."""
    out = {}
    if len(psds_rest) < 2:
        for half in ("odd", "even"):
            for short in rois:
                for feat in ("exp", "mu"):
                    out[f"{prefix}_{short}_{feat}_{half}"] = np.nan
        return out
    halves = {"odd": psds_rest[0::2].mean(axis=0), "even": psds_rest[1::2].mean(axis=0)}
    for half in ("odd", "even"):
        pr = halves[half]
        for short in rois:
            iL = ROI_ORDER.index(f"{short}_L")
            iR = ROI_ORDER.index(f"{short}_R")
            eL, mL, _, _ = fit_specparam(freqs, pr[iL], (2.0, 30.0))
            eR, mR, _, _ = fit_specparam(freqs, pr[iR], (2.0, 30.0))
            out[f"{prefix}_{short}_exp_{half}"] = 0.5 * (eL + eR)
            out[f"{prefix}_{short}_mu_{half}"] = 0.5 * (mL + mR)
    return out


def split_half_continuous_rest(tcs, sfreq, prefix, rois=("M1", "S1")):
    """Segment continuous rest into non-overlapping 2.0 s windows and split odd/even."""
    out = {}
    win = int(round(2.0 * sfreq))
    n_segs = tcs.shape[1] // win
    if n_segs < 4:
        for half in ("odd", "even"):
            for short in rois:
                for feat in ("exp", "mu"):
                    out[f"{prefix}_{short}_{feat}_{half}"] = np.nan
        return out
    segs = tcs[:, : n_segs * win].reshape(tcs.shape[0], n_segs, win).transpose(1, 0, 2)
    freqs, seg_psds = welch(segs, fs=sfreq, nperseg=win, noverlap=0, axis=-1)
    return split_half_interleaved_rest(freqs, seg_psds, prefix, rois=rois)


def add_crossover_halves(df, me_prefix="ME", mi_prefix="MI", rois=("S1", "M1")):
    """Compute standardized 2x2 Task x Metric crossover separately for odd and even halves."""
    for roi in rois:
        for half in ("odd", "even"):
            e_me = df[f"{me_prefix}_{roi}_Lat_exp_{half}"]
            e_mi = df[f"{mi_prefix}_{roi}_Lat_exp_{half}"]
            m_me = -df[f"{me_prefix}_{roi}_Lat_mu_{half}"]
            m_mi = -df[f"{mi_prefix}_{roi}_Lat_mu_{half}"]
            sd_exp = np.nanstd(np.concatenate([e_me.dropna().values, e_mi.dropna().values]), ddof=1)
            sd_mu = np.nanstd(np.concatenate([m_me.dropna().values, m_mi.dropna().values]), ddof=1)
            df[f"Cross_{me_prefix}_{mi_prefix}_{roi}_{half}"] = (e_me - e_mi) / sd_exp - (m_me - m_mi) / sd_mu
    return df


def run_eegbci(src, bem, trans, labels_sel, montage):
    subs = sorted(d for d in os.listdir(EEGBCI_ROOT) if d.startswith("S"))
    print(f"=== Split-Half Cohort 1: EEGBCI (N={len(subs)}) ===", flush=True)
    W_cache = {}
    rows = []
    t0 = time.time()

    for i, sub in enumerate(subs, 1):
        sdir = os.path.join(EEGBCI_ROOT, sub)
        row = {"cohort": "EEGBCI", "subject": sub, "strict20_emg15": True}

        for cond, runs in [("ME", [3, 7, 11]), ("MI", [4, 8, 12])]:
            raws = []
            for r in runs:
                fp = os.path.join(sdir, f"{sub}R{r:02d}.edf")
                if not os.path.exists(fp):
                    continue
                raw = mne.io.read_raw_edf(fp, preload=True)
                mne.datasets.eegbci.standardize(raw)
                raw.set_montage(montage, on_missing="ignore")
                raw.set_eeg_reference("average", projection=True)
                raw.filter(1.0, 45.0, fir_design="firwin")
                if raw.info["sfreq"] != 160.0:
                    raw.resample(160.0, npad="auto")
                raws.append(raw)
            raw_all = mne.concatenate_raws(raws)
            events, ev_id = mne.events_from_annotations(raw_all)
            keep = {k: v for k, v in ev_id.items() if k in ("T0", "T1", "T2")}
            ep = mne.Epochs(raw_all, events, keep, tmin=0.5, tmax=3.8, baseline=None, preload=True, proj=True)

            key = tuple(ep.ch_names)
            if key not in W_cache:
                W_cache[key] = build_roi_operator(ep.info, src, bem, trans, labels_sel)
            W = W_cache[key]
            tcs = np.einsum("rc,ect->ert", W, ep.get_data())
            sf = float(ep.info["sfreq"])
            nperseg = min(int(2.0 * sf), tcs.shape[-1])
            freqs, psds = welch(tcs, fs=sf, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)

            y = ep.events[:, 2]
            row.update(split_half_from_ep_psds(freqs, psds[y == keep["T1"]], psds[y == keep["T2"]], cond))
            row.update(split_half_interleaved_rest(freqs, psds[y == keep["T0"]], f"{cond}_T0"))

        # Standalone eyes-open rest R01
        fp_r01 = os.path.join(sdir, f"{sub}R01.edf")
        raw_r = mne.io.read_raw_edf(fp_r01, preload=True)
        mne.datasets.eegbci.standardize(raw_r)
        raw_r.set_montage(montage, on_missing="ignore")
        raw_r.set_eeg_reference("average", projection=True)
        raw_r.apply_proj()
        raw_r.filter(1.0, 45.0, fir_design="firwin")
        if raw_r.info["sfreq"] != 160.0:
            raw_r.resample(160.0, npad="auto")
        key_r = tuple(raw_r.ch_names)
        if key_r not in W_cache:
            W_cache[key_r] = build_roi_operator(raw_r.info, src, bem, trans, labels_sel)
        tcs_r = W_cache[key_r] @ raw_r.get_data()
        row.update(split_half_continuous_rest(tcs_r, float(raw_r.info["sfreq"]), "R01"))

        rows.append(row)
        if i % 25 == 0 or i == len(subs):
            print(f"  [EEGBCI {i:03d}/{len(subs)}] elapsed={time.time()-t0:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    return add_crossover_halves(df, "ME", "MI")


def run_chang(src, bem, trans, labels_sel, montage):
    subs = sorted(d for d in os.listdir(CHANG_ROOT) if d.startswith("S") and os.path.isdir(os.path.join(CHANG_ROOT, d)))
    print(f"\n=== Split-Half Cohort 2: Chang2025 (N={len(subs)}) ===", flush=True)
    W_cache = {}
    rows = []
    t0 = time.time()

    for i, sub in enumerate(subs, 1):
        sdir = os.path.join(CHANG_ROOT, sub)
        all_files = sorted(glob.glob(os.path.join(sdir, "*.set")))

        def pick(prefix, exclude=None):
            out = []
            for f in all_files:
                stem = os.path.basename(f)[len(sub) + 1 : -4]
                if stem.startswith(prefix) and (not exclude or exclude not in stem):
                    out.append(f)
            return out

        def load_psds(files):
            eps = []
            for f in files:
                raw = mne.io.read_raw_eeglab(f, preload=True)
                raw.set_montage(montage, on_missing="ignore")
                raw.set_eeg_reference("average", projection=True)
                raw.filter(1.0, 45.0, fir_design="firwin")
                raw.resample(250.0, npad="auto")
                events, ev_id = mne.events_from_annotations(raw)
                keep = {k: v for k, v in ev_id.items() if k in ("1", "2")}
                if not keep:
                    continue
                ep = mne.Epochs(raw, events, keep, tmin=0.5, tmax=3.8, baseline=None, preload=True, proj=True)
                eps.append(ep)
            ep_all = mne.concatenate_epochs(eps)
            key = tuple(ep_all.ch_names)
            if key not in W_cache:
                W_cache[key] = build_roi_operator(ep_all.info, src, bem, trans, labels_sel)
            tcs = np.einsum("rc,ect->ert", W_cache[key], ep_all.get_data())
            sf = float(ep_all.info["sfreq"])
            nperseg = min(int(2.0 * sf), tcs.shape[-1])
            freqs, psds = welch(tcs, fs=sf, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
            inv_m = {v: int(k) for k, v in ep_all.event_id.items()}
            lbls = np.array([inv_m[c] for c in ep_all.events[:, 2]], dtype=int)
            return freqs, psds[lbls == 1], psds[lbls == 2]

        row = {"cohort": "Chang2025", "subject": sub, "strict20_emg15": True}
        for cond, files in [("ME", pick("ME")), ("MI", pick("MI", "Mirror"))]:
            freqs, pL, pR = load_psds(files)
            row.update(split_half_from_ep_psds(freqs, pL, pR, cond))
        rows.append(row)
        if i % 7 == 0 or i == len(subs):
            print(f"  [Chang2025 {i:02d}/{len(subs)}] elapsed={time.time()-t0:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    return add_crossover_halves(df, "ME", "MI")


def _cho_source_epochs(arr_68, ev_vec, srate, W_roi):
    eeg_v = arr_68[:64, :].astype(np.float64) * 1e-6
    eeg_v -= np.mean(eeg_v, axis=-1, keepdims=True)
    idx_orig = np.where(ev_vec == 1)[0]
    info_raw = mne.create_info(BIOSEMI64_NAMES, sfreq=float(srate), ch_types="eeg")
    info_raw.set_montage(STD1005_MONTAGE, on_missing="ignore")
    raw_src = mne.io.RawArray(eeg_v, info_raw)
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
    nperseg = int(2.0 * sf)
    freqs, psds_src = welch(tcs, fs=sf, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
    return freqs, psds_src, np.array(valid_idx)


def run_cho2017():
    import scipy.io as sio

    print("\n=== Split-Half Cohort 3: Cho2017 (N=52) ===", flush=True)
    W_roi, _ = build_shared_eloreta()
    rows = []
    t0 = time.time()

    for sub_num in range(1, 53):
        fp = os.path.join(CHO2017_ROOT, f"s{sub_num:02d}.mat")
        eeg = sio.loadmat(fp, squeeze_me=True, struct_as_record=False)["eeg"]
        srate = float(eeg.srate)

        meL_rat = extract_emg_ratios(eeg.movement_left, eeg.movement_event, srate)
        meR_rat = extract_emg_ratios(eeg.movement_right, eeg.movement_event, srate)
        miL_rat = extract_emg_ratios(eeg.imagery_left, eeg.imagery_event, srate)
        miR_rat = extract_emg_ratios(eeg.imagery_right, eeg.imagery_event, srate)

        freqs, meL_src, v_meL = _cho_source_epochs(eeg.movement_left, eeg.movement_event, srate, W_roi)
        _, meR_src, v_meR = _cho_source_epochs(eeg.movement_right, eeg.movement_event, srate, W_roi)
        _, miL_src, v_miL = _cho_source_epochs(eeg.imagery_left, eeg.imagery_event, srate, W_roi)
        _, miR_src, v_miR = _cho_source_epochs(eeg.imagery_right, eeg.imagery_event, srate, W_roi)

        miL_rat, miR_rat = miL_rat[v_miL], miR_rat[v_miR]
        keepL = miL_rat.max(axis=1) <= 1.5
        keepR = miR_rat.max(axis=1) <= 1.5
        strict20 = bool((keepL.sum() >= 20) and (keepR.sum() >= 20))

        row = {"cohort": "Cho2017", "subject": f"S{sub_num:02d}", "strict20_emg15": strict20}
        row.update(split_half_from_ep_psds(freqs, meL_src, meR_src, "ME"))
        row.update(split_half_from_ep_psds(freqs, miL_src, miR_src, "MI_all"))
        row.update(split_half_from_ep_psds(freqs, miL_src[keepL], miR_src[keepR], "MI_emg15"))

        # Standalone eyes-open rest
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
            tcs_r = W_roi @ raw_r.get_data()
            row.update(split_half_continuous_rest(tcs_r, 256.0, "Rest"))

        rows.append(row)
        if sub_num % 13 == 0 or sub_num == 52:
            print(f"  [Cho2017 {sub_num:02d}/52] elapsed={time.time()-t0:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    df = add_crossover_halves(df, "ME", "MI_all")
    return df


def print_summary(df_eb, df_ch, df_cho):
    print("\n================ SPLIT-HALF RELIABILITY SUMMARY (ODD vs EVEN) ================")
    specs = [
        ("EEGBCI (n=109)", df_eb, [
            ("R01 M1 periodic mu (rest)", "R01_M1_mu"),
            ("R01 M1 1/f exponent (rest)", "R01_M1_exp"),
            ("MI_T0 M1 periodic mu (interleaved rest)", "MI_T0_M1_mu"),
            ("MI M1 mu lateralization", "MI_M1_Lat_mu"),
            ("MI SMA mu lateralization", "MI_SMA_Lat_mu"),
            ("MI M1 Ipsi periodic mu", "MI_M1_Ipsi_mu"),
            ("MI M1 Contra periodic mu", "MI_M1_Contra_mu"),
            ("ME M1 mu lateralization", "ME_M1_Lat_mu"),
            ("ME S1 1/f lateralization", "ME_S1_Lat_exp"),
            ("ME M1 1/f lateralization", "ME_M1_Lat_exp"),
            ("2x2 Crossover S1 (ME vs MI)", "Cross_ME_MI_S1"),
            ("2x2 Crossover M1 (ME vs MI)", "Cross_ME_MI_M1"),
        ]),
        ("Chang2025 (n=28)", df_ch, [
            ("MI M1 mu lateralization", "MI_M1_Lat_mu"),
            ("MI SMA mu lateralization", "MI_SMA_Lat_mu"),
            ("ME S1 1/f lateralization", "ME_S1_Lat_exp"),
            ("ME M1 1/f lateralization", "ME_M1_Lat_exp"),
            ("2x2 Crossover S1 (ME vs MI)", "Cross_ME_MI_S1"),
            ("2x2 Crossover M1 (ME vs MI)", "Cross_ME_MI_M1"),
        ]),
        ("Cho2017 All (N=52)", df_cho, [
            ("Standalone M1 periodic mu (rest)", "Rest_M1_mu"),
            ("Standalone M1 1/f exponent (rest)", "Rest_M1_exp"),
            ("MI_all M1 mu lateralization", "MI_all_M1_Lat_mu"),
            ("MI_all M1 Ipsi periodic mu", "MI_all_M1_Ipsi_mu"),
            ("ME S1 1/f lateralization", "ME_S1_Lat_exp"),
            ("ME M1 1/f lateralization", "ME_M1_Lat_exp"),
            ("2x2 Crossover S1 (ME vs MI_all)", "Cross_ME_MI_all_S1"),
            ("2x2 Crossover M1 (ME vs MI_all)", "Cross_ME_MI_all_M1"),
        ]),
    ]

    df_cho_strict = df_cho[df_cho["strict20_emg15"]].copy().reset_index(drop=True)
    df_cho_strict = add_crossover_halves(df_cho_strict, "ME", "MI_emg15")
    specs.append(("Cho2017 Strict EMG<=1.5x (n=50)", df_cho_strict, [
        ("Standalone M1 periodic mu (rest)", "Rest_M1_mu"),
        ("MI_emg15 M1 mu lateralization", "MI_emg15_M1_Lat_mu"),
        ("MI_emg15 M1 Ipsi periodic mu", "MI_emg15_M1_Ipsi_mu"),
        ("2x2 Crossover S1 (ME vs MI_emg15)", "Cross_ME_MI_emg15_S1"),
        ("2x2 Crossover M1 (ME vs MI_emg15)", "Cross_ME_MI_emg15_M1"),
    ]))

    for grp, df, items in specs:
        print(f"\n--- {grp} ---")
        for label, col in items:
            st = sb_stats(df[f"{col}_odd"], df[f"{col}_even"])
            print(
                f"  {label:42s} | n={st['n']:3d} | r_half={st['r_half']:+.3f} | "
                f"r_SB={st['r_sb']:+.3f} [{st['ci_lo']:+.3f}, {st['ci_hi']:+.3f}] | rho_SB={st['rho_sb']:+.3f}"
            )

    # Disattenuation check for resting mu -> MI M1 Lat_mu
    print("\n--- Spearman Attenuation Ceiling & Disattenuated r ---")
    eb_r_rest = sb_stats(df_eb["R01_M1_mu_odd"], df_eb["R01_M1_mu_even"])["r_sb"]
    eb_r_mi = sb_stats(df_eb["MI_M1_Lat_mu_odd"], df_eb["MI_M1_Lat_mu_even"])["r_sb"]
    eb_full = pd.merge(pd.read_csv(project_path("phase2_2_source_eegbci.csv")), pd.read_csv(project_path("phase5_eegbci_r01_rest.csv")), on="subject")
    r_obs_eb, _ = pearsonr(eb_full["R01_M1_mu"], eb_full["MI_M1_Lat_mu"])
    ceil_eb = np.sqrt(eb_r_rest * eb_r_mi)
    print(f"  EEGBCI (n=109): r_obs={r_obs_eb:+.3f}, ceiling=sqrt({eb_r_rest:.3f}*{eb_r_mi:.3f})={ceil_eb:.3f}, r_disatt={r_obs_eb/ceil_eb:+.3f}")

    cho_src = pd.read_csv(project_path("phase5_cho2017_emg_validation.csv"))
    cho_r_rest = sb_stats(df_cho["Rest_M1_mu_odd"], df_cho["Rest_M1_mu_even"])["r_sb"]
    cho_r_mi_all = sb_stats(df_cho["MI_all_M1_Lat_mu_odd"], df_cho["MI_all_M1_Lat_mu_even"])["r_sb"]
    r_obs_cho, _ = pearsonr(cho_src["Rest_M1_mu"], cho_src["MI_all_M1_Lat_mu"])
    ceil_cho = np.sqrt(cho_r_rest * cho_r_mi_all)
    print(f"  Cho2017 (N=52): r_obs={r_obs_cho:+.3f}, ceiling=sqrt({cho_r_rest:.3f}*{cho_r_mi_all:.3f})={ceil_cho:.3f}, r_disatt={r_obs_cho/ceil_cho:+.3f}")


def main():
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

    df_eb = run_eegbci(src, bem, trans, labels_sel, montage)
    df_ch = run_chang(src, bem, trans, labels_sel, montage)
    df_cho = run_cho2017()

    df_all = pd.concat([df_eb, df_ch, df_cho], ignore_index=True)
    df_all.to_csv(OUT_CSV, index=False)
    print(f"\nSaved participant-level split-half metrics to: {OUT_CSV}", flush=True)
    print_summary(df_eb, df_ch, df_cho)


if __name__ == "__main__":
    main()
