"""
Phase 3: Mainline Causal Closure & Hardware De-Skew Verification
Addresses three essential scientific & technical components for the mainline:
  1. EEGBCI (N=109) BCI2000 ADC de-skewing: removes sequential inter-channel
     sampling skew (idx / (n_ch * sfreq)) before referencing & connectivity
     (dwPLI / PSI) so EEGBCI connectivity is free of volume-conduction phase bias.
  2. Temporal Dynamics Dissection (Source Space fsaverage eLORETA):
       - EEGBCI (N=109, ME vs MI): Early [0.2, 1.2] s vs Late [1.5, 3.8] s (+ Rest T0)
       - Chang2025 (N=28, 6 modalities): Early [0.2, 1.2] s vs Late [1.5, 3.8] s vs Post [4.0, 5.2] s
     Uses identical Welch window length (nperseg=1.0s, nfft=2.0s) across windows
     to test "intention mu-gating first vs reafferent S1/M1 1/f remodeling later".
  3. Within-Subject Trial-State Dependence (EEGBCI N=109):
     Pairs each task trial (T1/T2) with its immediately preceding T0 rest epoch,
     stratifies L/R trials into High vs Low pre-trial M1 mu power (PreMuHi/Lo)
     and High vs Low pre-trial M1 1/f slope proxy (PreExpHi/Lo), and tests
     whether pre-trial state gates MI mu lateralization vs ME 1/f remodeling.
"""

import os
import glob
import time
import warnings
import numpy as np
import pandas as pd
import mne
import mne_connectivity
from scipy.signal import welch
from scipy.stats import ttest_rel, wilcoxon
from specparam import SpectralModel

mne.set_log_level("ERROR")
warnings.filterwarnings("ignore")

from paths_config import CHANG_ROOT, EEGBCI_ROOT, FS_DIR, SUBJECTS_DIR, project_path

OUT_EB = project_path("phase3_eegbci_closure.csv")
OUT_CH = project_path("phase3_chang2025_closure.csv")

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
IDX_MAP = {name: i for i, name in enumerate(ROI_ORDER)}


def build_roi_operator(info, src, bem, trans, labels_sel):
    fwd = mne.make_forward_solution(info, trans=trans, src=src, bem=bem, eeg=True, mindist=5.0, n_jobs=1)
    cov = mne.make_ad_hoc_cov(info)
    inv = mne.minimum_norm.make_inverse_operator(info, fwd, cov, loose=0.2, depth=0.8)
    evk_id = mne.EvokedArray(np.eye(len(info["ch_names"])), info, tmin=0.0)
    stc_id = mne.minimum_norm.apply_inverse(evk_id, inv, lambda2=1.0 / 9.0, method="eLORETA", pick_ori="normal")
    return mne.extract_label_time_course(stc_id, labels_sel, src, mode="mean_flip")


def deskew_bci2000_raw(raw):
    """Remove sequential multiplexed ADC sampling delay idx / (n_ch * sfreq) in EDF channel order."""
    sf = raw.info["sfreq"]
    n_ch = len(raw.ch_names)
    data = raw.get_data()
    n_times = data.shape[1]
    freqs = np.fft.rfftfreq(n_times, d=1.0 / sf)
    X = np.fft.rfft(data, axis=1)
    delays = np.arange(n_ch, dtype=float)[:, None] / (n_ch * sf)
    X_corr = X * np.exp(-1j * 2.0 * np.pi * freqs[None, :] * delays)
    raw._data = np.fft.irfft(X_corr, n=n_times, axis=1)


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


def welch_matched(seg, sfreq):
    """Matched 1.0s Welch window & 0.5Hz FFT grid across all temporal windows."""
    nperseg = min(int(1.0 * sfreq), seg.shape[-1])
    noverlap = nperseg // 2
    nfft = max(int(2.0 * sfreq), nperseg)
    return welch(seg, fs=sfreq, nperseg=nperseg, noverlap=noverlap, nfft=nfft, axis=-1)


def extract_lr_specparam(tcs_win, sfreq, mL, mR, prefix, rois=None):
    if rois is None:
        rois = [r for r, _ in ROI_PAIRS]
    out = {}
    freqs, psds_L = welch_matched(tcs_win[mL], sfreq)
    _, psds_R = welch_matched(tcs_win[mR], sfreq)
    psd_L = np.mean(psds_L, axis=0)
    psd_R = np.mean(psds_R, axis=0)

    for short in rois:
        iL, iR = IDX_MAP[f"{short}_L"], IDX_MAP[f"{short}_R"]
        e_LR, m_LR, b_LR, r2_LR = fit_specparam(freqs, psd_L[iR])  # L hand -> Right hemi (contra)
        e_LL, m_LL, b_LL, r2_LL = fit_specparam(freqs, psd_L[iL])  # L hand -> Left hemi (ipsi)
        e_RL, m_RL, b_RL, r2_RL = fit_specparam(freqs, psd_R[iL])  # R hand -> Left hemi (contra)
        e_RR, m_RR, b_RR, r2_RR = fit_specparam(freqs, psd_R[iR])  # R hand -> Right hemi (ipsi)

        for feat, v_con, v_ips in [
            ("exp", 0.5 * (e_LR + e_RL), 0.5 * (e_LL + e_RR)),
            ("mu", 0.5 * (m_LR + m_RL), 0.5 * (m_LL + m_RR)),
            ("beta", 0.5 * (b_LR + b_RL), 0.5 * (b_LL + b_RR)),
        ]:
            out[f"{prefix}_{short}_Contra_{feat}"] = v_con
            out[f"{prefix}_{short}_Ipsi_{feat}"] = v_ips
            out[f"{prefix}_{short}_Lat_{feat}"] = v_con - v_ips
        out[f"{prefix}_{short}_Contra_r2"] = 0.5 * (r2_LR + r2_RL)
    return out


def psi_flow(M, a, b):
    return float(M[a, b]) if a > b else float(-M[b, a])


def dwpli_sym(M, a, b):
    return float(M[a, b]) if a > b else float(M[b, a])


def extract_connectivity(tcs, sfreq, mL, mR, prefix):
    out = {}
    for band, (lf, hf) in [("mu", (8.0, 13.0)), ("beta", (13.0, 30.0))]:
        cL = mne_connectivity.spectral_connectivity_epochs(
            tcs[mL], method="wpli2_debiased", sfreq=sfreq, fmin=lf, fmax=hf, faverage=True, verbose=False
        ).get_data(output="dense")[:, :, 0]
        cR = mne_connectivity.spectral_connectivity_epochs(
            tcs[mR], method="wpli2_debiased", sfreq=sfreq, fmin=lf, fmax=hf, faverage=True, verbose=False
        ).get_data(output="dense")[:, :, 0]
        pL = mne_connectivity.phase_slope_index(
            tcs[mL], sfreq=sfreq, fmin=lf, fmax=hf, verbose=False
        ).get_data(output="dense")[:, :, 0]
        pR = mne_connectivity.phase_slope_index(
            tcs[mR], sfreq=sfreq, fmin=lf, fmax=hf, verbose=False
        ).get_data(output="dense")[:, :, 0]

        for src_roi in ("SMA", "PMd", "S1", "PPC", "Occ"):
            w_con = 0.5 * (dwpli_sym(cL, IDX_MAP[f"{src_roi}_R"], IDX_MAP["M1_R"]) + dwpli_sym(cR, IDX_MAP[f"{src_roi}_L"], IDX_MAP["M1_L"]))
            w_ips = 0.5 * (dwpli_sym(cL, IDX_MAP[f"{src_roi}_L"], IDX_MAP["M1_L"]) + dwpli_sym(cR, IDX_MAP[f"{src_roi}_R"], IDX_MAP["M1_R"]))
            f_con = 0.5 * (psi_flow(pL, IDX_MAP[f"{src_roi}_R"], IDX_MAP["M1_R"]) + psi_flow(pR, IDX_MAP[f"{src_roi}_L"], IDX_MAP["M1_L"]))
            out[f"{prefix}_{src_roi}_M1_dwpli_{band}"] = w_con
            out[f"{prefix}_{src_roi}_M1_dwpli_ipsi_{band}"] = w_ips
            out[f"{prefix}_{src_roi}_to_M1_psi_{band}"] = f_con

        out[f"{prefix}_M1_inter_dwpli_{band}"] = 0.5 * (
            dwpli_sym(cL, IDX_MAP["M1_L"], IDX_MAP["M1_R"]) + dwpli_sym(cR, IDX_MAP["M1_R"], IDX_MAP["M1_L"])
        )
        out[f"{prefix}_M1_ipsi_to_contra_psi_{band}"] = 0.5 * (
            psi_flow(pL, IDX_MAP["M1_L"], IDX_MAP["M1_R"]) + psi_flow(pR, IDX_MAP["M1_R"], IDX_MAP["M1_L"])
        )
    return out


def run_eegbci(src, bem, trans, labels_sel, montage):
    subs = sorted(d for d in os.listdir(EEGBCI_ROOT) if d.startswith("S"))
    print(f"=== Phase 3 Cohort 1: EEGBCI De-skewed + Temporal + Trial-State (N={len(subs)}) ===")
    W_cache = {}
    rows = []
    t0 = time.time()

    for i, sub in enumerate(subs, 1):
        sdir = os.path.join(EEGBCI_ROOT, sub)
        row = {"subject": sub}

        for cond, runs in [("ME", [3, 7, 11]), ("MI", [4, 8, 12])]:
            # Process run-by-run so T0 -> T1/T2 pairing never crosses run boundaries
            all_tcs = []
            all_lbl = []
            pair_tcs = []
            pair_lbl = []
            pre_mu_vals = []
            pre_exp_vals = []

            for r in runs:
                fp = os.path.join(sdir, f"{sub}R{r:02d}.edf")
                if not os.path.exists(fp):
                    continue
                raw = mne.io.read_raw_edf(fp, preload=True)
                mne.datasets.eegbci.standardize(raw)
                deskew_bci2000_raw(raw)
                raw.set_montage(montage, on_missing="ignore")
                raw.set_eeg_reference("average", projection=True)
                raw.filter(1.0, 45.0, fir_design="firwin")
                if raw.info["sfreq"] != 160.0:
                    raw.resample(160.0, npad="auto")

                events, ev_id = mne.events_from_annotations(raw)
                keep = {k: v for k, v in ev_id.items() if k in ("T0", "T1", "T2")}
                ep = mne.Epochs(raw, events, keep, tmin=0.2, tmax=3.8, baseline=None, preload=True, proj=True)

                key = tuple(ep.ch_names)
                if key not in W_cache:
                    W_cache[key] = build_roi_operator(ep.info, src, bem, trans, labels_sel)
                tcs = np.einsum("rc,ect->ert", W_cache[key], ep.get_data())
                sf = ep.info["sfreq"]
                times = ep.times

                inv_ev = {v: k for k, v in ep.event_id.items()}
                ev_str = [inv_ev[c] for c in ep.events[:, 2]]
                all_tcs.append(tcs)
                all_lbl.extend(ev_str)

                # Extract preceding T0 -> Task pairs
                m_late = (times >= 0.5) & (times <= 3.8)
                for idx_e in range(1, len(ev_str)):
                    if ev_str[idx_e] in ("T1", "T2") and ev_str[idx_e - 1] == "T0":
                        # Pre-trial T0 M1 bilateral PSD over [0.5, 3.8]s
                        seg_pre = tcs[idx_e - 1, [IDX_MAP["M1_L"], IDX_MAP["M1_R"]]][:, m_late]
                        fr_p, ps_p = welch_matched(seg_pre, sf)
                        psd_bi = np.mean(ps_p, axis=0)
                        mu_m = (fr_p >= 8.0) & (fr_p <= 13.0)
                        ap_m = ((fr_p >= 2.0) & (fr_p <= 7.0)) | ((fr_p >= 14.0) & (fr_p <= 30.0))
                        slope, intercept = np.polyfit(np.log10(fr_p[ap_m]), np.log10(np.maximum(psd_bi[ap_m], 1e-30)), 1)
                        exp_proxy = float(-slope)
                        # Baseline-adjusted periodic mu excess in T0
                        mu_excess = float(np.mean(np.log10(np.maximum(psd_bi[mu_m], 1e-30)) - (intercept + slope * np.log10(fr_p[mu_m]))))
                        pre_mu_vals.append(mu_excess)
                        pre_exp_vals.append(exp_proxy)
                        pair_tcs.append(tcs[idx_e][:, m_late])
                        pair_lbl.append(1 if ev_str[idx_e] == "T1" else 2)

            tcs_cat = np.concatenate(all_tcs, axis=0)
            ev_arr = np.array(all_lbl)
            mL = ev_arr == "T1"
            mR = ev_arr == "T2"
            m0 = ev_arr == "T0"

            # 1. De-skewed connectivity on [0.5, 3.8]s
            m_task_full = (times >= 0.5) & (times <= 3.8)
            row.update(extract_connectivity(tcs_cat[:, :, m_task_full], sf, mL, mR, cond))

            # 2. Rest T0 baseline (matched Welch resolution)
            fr_r, ps_r = welch_matched(tcs_cat[m0][:, :, m_task_full], sf)
            psd_r = np.mean(ps_r, axis=0)
            for short, _ in ROI_PAIRS:
                eL, muL, bL, _ = fit_specparam(fr_r, psd_r[IDX_MAP[f"{short}_L"]])
                eR, muR, bR, _ = fit_specparam(fr_r, psd_r[IDX_MAP[f"{short}_R"]])
                row[f"{cond}_Rest_{short}_exp"] = 0.5 * (eL + eR)
                row[f"{cond}_Rest_{short}_mu"] = 0.5 * (muL + muR)
                row[f"{cond}_Rest_{short}_beta"] = 0.5 * (bL + bR)

            # 3. Temporal Dynamics: Early [0.2, 1.2]s vs Late [1.5, 3.8]s
            m_early = (times >= 0.2) & (times <= 1.2)
            m_late = (times >= 1.5) & (times <= 3.8)
            row.update(extract_lr_specparam(tcs_cat[:, :, m_early], sf, mL, mR, f"{cond}_Early"))
            row.update(extract_lr_specparam(tcs_cat[:, :, m_late], sf, mL, mR, f"{cond}_Late"))

            # 4. Within-Subject Trial-State Split (L/R-stratified median split on preceding T0)
            pair_tcs_arr = np.array(pair_tcs)
            pair_lbl_arr = np.array(pair_lbl)
            pre_mu_arr = np.array(pre_mu_vals)
            pre_exp_arr = np.array(pre_exp_vals)

            for split_name, metric_arr, tag in [
                ("PreMu", pre_mu_arr, "Mu"),
                ("PreExp", pre_exp_arr, "Exp"),
            ]:
                hi_L = np.zeros(len(pair_lbl_arr), dtype=bool)
                lo_L = np.zeros(len(pair_lbl_arr), dtype=bool)
                hi_R = np.zeros(len(pair_lbl_arr), dtype=bool)
                lo_R = np.zeros(len(pair_lbl_arr), dtype=bool)
                for cls, h_mask, l_mask in [(1, hi_L, lo_L), (2, hi_R, lo_R)]:
                    idx_c = np.where(pair_lbl_arr == cls)[0]
                    med = np.median(metric_arr[idx_c])
                    h_mask[idx_c] = metric_arr[idx_c] >= med
                    l_mask[idx_c] = metric_arr[idx_c] < med
                row.update(extract_lr_specparam(pair_tcs_arr, sf, hi_L, hi_R, f"{cond}_{split_name}Hi", rois=["M1", "S1", "SMA"]))
                row.update(extract_lr_specparam(pair_tcs_arr, sf, lo_L, lo_R, f"{cond}_{split_name}Lo", rois=["M1", "S1", "SMA"]))

        rows.append(row)
        if i % 20 == 0 or i == len(subs):
            pd.DataFrame(rows).to_csv(OUT_EB, index=False)
            print(f"  [EEGBCI P3 {i:03d}/{len(subs)}] elapsed={time.time()-t0:.1f}s")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_EB, index=False)
    return df


def run_chang(src, bem, trans, labels_sel, montage):
    subs = sorted(
        d for d in os.listdir(CHANG_ROOT)
        if d.startswith("S") and os.path.isdir(os.path.join(CHANG_ROOT, d))
    )
    print(f"\n=== Phase 3 Cohort 2: Chang2025 Temporal Dynamics Early/Late/Post (N={len(subs)}) ===")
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

        def load_tcs(files, codes):
            eps = []
            for f in files:
                raw = mne.io.read_raw_eeglab(f, preload=True)
                raw.set_montage(montage, on_missing="ignore")
                raw.set_eeg_reference("average", projection=True)
                raw.filter(1.0, 45.0, fir_design="firwin")
                raw.resample(250.0, npad="auto")
                events, ev_id = mne.events_from_annotations(raw)
                keep = {k: v for k, v in ev_id.items() if k in codes}
                if not keep:
                    continue
                ep = mne.Epochs(raw, events, keep, tmin=0.2, tmax=5.2, baseline=None, preload=True, proj=True)
                eps.append(ep)
            ep_all = mne.concatenate_epochs(eps)
            key = tuple(ep_all.ch_names)
            if key not in W_cache:
                W_cache[key] = build_roi_operator(ep_all.info, src, bem, trans, labels_sel)
            tcs = np.einsum("rc,ect->ert", W_cache[key], ep_all.get_data())
            inv_m = {v: int(k) for k, v in ep_all.event_id.items()}
            lbls = np.array([inv_m[c] for c in ep_all.events[:, 2]], dtype=int)
            return tcs, lbls, ep_all.info["sfreq"], ep_all.times

        row = {"subject": sub}

        def add_modal_windows(modal_name, tcs, lbls, sf, times):
            mL = lbls == 1
            mR = lbls == 2
            for wname, (t_a, t_b) in [("Early", (0.2, 1.2)), ("Late", (1.5, 3.8)), ("Post", (4.0, 5.2))]:
                mw = (times >= t_a) & (times <= t_b)
                row.update(extract_lr_specparam(tcs[:, :, mw], sf, mL, mR, f"{modal_name}_{wname}"))

        for cond, files in [("ME", pick("ME")), ("MI", pick("MI", "Mirror")), ("VR", pick("VR"))]:
            tcs, lbls, sf, times = load_tcs(files, ("1", "2"))
            add_modal_windows(cond, tcs, lbls, sf, times)

        for cond, pL, pR in [
            ("Mirror", "Mirror_left", "Mirror_right"),
            ("Image", "Image_left", "Image_right"),
            ("Aux", "Aux_left", "Aux_right"),
        ]:
            tL, lblL, sf, times = load_tcs(pick(pL), ("1",))
            tR, lblR, _, _ = load_tcs(pick(pR), ("2",))
            tcs = np.concatenate([tL, tR], axis=0)
            lbls = np.concatenate([lblL, lblR], axis=0)
            add_modal_windows(cond, tcs, lbls, sf, times)
            if cond == "Mirror":
                # Also record Mirror aligned to the physically moving hand (Mirror_left moves Right hand=2, Mirror_right moves Left hand=1)
                lbls_active = np.where(lbls == 1, 2, 1)
                add_modal_windows("MirrorActive", tcs, lbls_active, sf, times)

        rows.append(row)
        if i % 7 == 0 or i == len(subs):
            pd.DataFrame(rows).to_csv(OUT_CH, index=False)
            print(f"  [Chang P3 {i:02d}/{len(subs)}] elapsed={time.time()-t0:.1f}s")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CH, index=False)
    return df


def pstat(df, a, b, label):
    x, y = df[a].values, df[b].values
    t, pt = ttest_rel(y, x)
    _, pw = wilcoxon(y - x)
    print(f"  {label:52s}: {x.mean():+.4f} -> {y.mean():+.4f} (diff={(y-x).mean():+.4f}, t={t:+.3f}, p_t={pt:.2e}, p_w={pw:.2e})")


def main():
    t0 = time.time()
    src = mne.read_source_spaces(os.path.join(FS_DIR, "bem", "fsaverage-ico-5-src.fif"))
    bem = os.path.join(FS_DIR, "bem", "fsaverage-5120-5120-5120-bem-sol.fif")
    trans = os.path.join(FS_DIR, "bem", "fsaverage-trans.fif")
    all_labels = mne.read_labels_from_annot("fsaverage", parc="aparc", subjects_dir=SUBJECTS_DIR)
    lbl_dict = {l.name: l for l in all_labels}
    labels_sel = []
    for short, aparc_base in ROI_PAIRS:
        labels_sel.append(lbl_dict[f"{aparc_base}-lh"])
        labels_sel.append(lbl_dict[f"{aparc_base}-rh"])
    montage = mne.channels.make_standard_montage("standard_1005")

    df_eb = run_eegbci(src, bem, trans, labels_sel, montage)
    df_ch = run_chang(src, bem, trans, labels_sel, montage)

    print("\n================ 1. EEGBCI DE-SKEWED CONNECTIVITY (N={}) ================".format(len(df_eb)))
    for band in ("mu", "beta"):
        for sroi in ("SMA", "PMd", "S1", "PPC", "Occ"):
            pstat(df_eb, f"ME_{sroi}_M1_dwpli_{band}", f"MI_{sroi}_M1_dwpli_{band}", f"dwPLI {sroi}->M1 ({band}) ME vs MI")
            pstat(df_eb, f"ME_{sroi}_to_M1_psi_{band}", f"MI_{sroi}_to_M1_psi_{band}", f"PSI   {sroi}->M1 ({band}) ME vs MI")
        pstat(df_eb, f"ME_M1_inter_dwpli_{band}", f"MI_M1_inter_dwpli_{band}", f"dwPLI M1_inter ({band}) ME vs MI")

    print("\n================ 2. EEGBCI TEMPORAL DYNAMICS: EARLY [0.2-1.2s] vs LATE [1.5-3.8s] ================")
    for roi in ("M1", "S1", "SMA"):
        for feat in ("exp", "mu"):
            pstat(df_eb, f"ME_Early_{roi}_Ipsi_{feat}", f"ME_Early_{roi}_Contra_{feat}", f"ME Early {roi} Lat_{feat} (Ipsi->Contra)")
            pstat(df_eb, f"ME_Late_{roi}_Ipsi_{feat}", f"ME_Late_{roi}_Contra_{feat}", f"ME Late  {roi} Lat_{feat} (Ipsi->Contra)")
            pstat(df_eb, f"MI_Early_{roi}_Ipsi_{feat}", f"MI_Early_{roi}_Contra_{feat}", f"MI Early {roi} Lat_{feat} (Ipsi->Contra)")
            pstat(df_eb, f"MI_Late_{roi}_Ipsi_{feat}", f"MI_Late_{roi}_Contra_{feat}", f"MI Late  {roi} Lat_{feat} (Ipsi->Contra)")
            pstat(df_eb, f"ME_Early_{roi}_Lat_{feat}", f"ME_Late_{roi}_Lat_{feat}", f"ME {roi} Lat_{feat}: Early -> Late")
            pstat(df_eb, f"MI_Early_{roi}_Lat_{feat}", f"MI_Late_{roi}_Lat_{feat}", f"MI {roi} Lat_{feat}: Early -> Late")

    print("\n================ 3. EEGBCI WITHIN-SUBJECT TRIAL-STATE DEPENDENCE (T0 -> TRIAL) ================")
    for cond in ("ME", "MI"):
        for split in ("PreMu", "PreExp"):
            pstat(df_eb, f"{cond}_{split}Lo_M1_Lat_mu", f"{cond}_{split}Hi_M1_Lat_mu", f"{cond} {split} Lo->Hi: M1 Lat_mu")
            pstat(df_eb, f"{cond}_{split}Lo_M1_Lat_exp", f"{cond}_{split}Hi_M1_Lat_exp", f"{cond} {split} Lo->Hi: M1 Lat_exp")
            pstat(df_eb, f"{cond}_{split}Lo_S1_Lat_exp", f"{cond}_{split}Hi_S1_Lat_exp", f"{cond} {split} Lo->Hi: S1 Lat_exp")

    print("\n================ 4. CHANG2025 TEMPORAL DYNAMICS (EARLY / LATE / POST) ================")
    for m in ("MI", "VR", "Aux", "ME", "Mirror", "MirrorActive", "Image"):
        print(f"  [{m}]")
        for w in ("Early", "Late", "Post"):
            _, ps1e = ttest_rel(df_ch[f"{m}_{w}_S1_Contra_exp"], df_ch[f"{m}_{w}_S1_Ipsi_exp"])
            _, pm1e = ttest_rel(df_ch[f"{m}_{w}_M1_Contra_exp"], df_ch[f"{m}_{w}_M1_Ipsi_exp"])
            _, pm1m = ttest_rel(df_ch[f"{m}_{w}_M1_Contra_mu"], df_ch[f"{m}_{w}_M1_Ipsi_mu"])
            print(
                f"    {w:5s}: S1_Lat_exp={df_ch[f'{m}_{w}_S1_Lat_exp'].mean():+.4f} (p={ps1e:.2e}) | "
                f"M1_Lat_exp={df_ch[f'{m}_{w}_M1_Lat_exp'].mean():+.4f} (p={pm1e:.2e}) | "
                f"M1_Lat_mu={df_ch[f'{m}_{w}_M1_Lat_mu'].mean():+.4f} (p={pm1m:.2e})"
            )

    print(f"\nPhase 3 completed in {(time.time()-t0)/60:.1f} min.")


if __name__ == "__main__":
    main()
