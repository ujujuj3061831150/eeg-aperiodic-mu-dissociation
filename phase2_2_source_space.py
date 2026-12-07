"""
Phase 2.2: Template Source Reconstruction (fsaverage eLORETA) & Directed Connectivity
across TWO independent cohorts (N = 109 EEGBCI + N = 28 Chang2025 = 137 subjects).

Extracts exact linear eLORETA ROI time courses (W_roi) for 12 Desikan-Killiany (aparc) ROIs:
  M1  (precentral-lh/rh)
  S1  (postcentral-lh/rh)
  SMA (superiorfrontal-lh/rh)
  PMd (caudalmiddlefrontal-lh/rh)
  PPC (superiorparietal-lh/rh)
  Occ (lateraloccipital-lh/rh)

Computes for each ROI & condition:
  1. Specparam [2,30] Hz aperiodic 1/f exponent, periodic mu (8-13 Hz), periodic beta (13-30 Hz)
     for Contralateral vs Ipsilateral hemispheres.
  2. Source-space debiased wPLI (dwPLI) and Phase Slope Index (PSI, directed flow)
     along SMA->M1, PMd->M1, PPC->M1, Occ->M1, and M1_ipsi->M1_contra in mu & beta.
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

OUT_SRC_EB = project_path("phase2_2_source_eegbci.csv")
OUT_SRC_CH = project_path("phase2_2_source_chang2025.csv")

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


def build_roi_operator(info, src, bem, trans, labels_sel):
    """Build exact linear eLORETA spatial filter (n_roi, n_ch) for a given montage Info."""
    fwd = mne.make_forward_solution(info, trans=trans, src=src, bem=bem, eeg=True, mindist=5.0, n_jobs=1)
    cov = mne.make_ad_hoc_cov(info)
    inv = mne.minimum_norm.make_inverse_operator(info, fwd, cov, loose=0.2, depth=0.8)
    evk_id = mne.EvokedArray(np.eye(len(info["ch_names"])), info, tmin=0.0)
    stc_id = mne.minimum_norm.apply_inverse(evk_id, inv, lambda2=1.0 / 9.0, method="eLORETA", pick_ori="normal")
    W_roi = mne.extract_label_time_course(stc_id, labels_sel, src, mode="mean_flip")
    return W_roi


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


def psi_flow(M, a, b):
    """Directed PSI flow a -> b from mne_connectivity dense lower-triangular matrix."""
    return float(M[a, b]) if a > b else float(-M[b, a])


def dwpli_sym(M, a, b):
    return float(M[a, b]) if a > b else float(M[b, a])


def analyze_source_epochs(tcs, sfreq, prefix, is_lr_mixed=True, labels_lr=None):
    """
    tcs: (n_trials, 12, n_times) in order ROI_ORDER.
    Computes specparam + dwPLI + PSI averaged over Contra/Ipsi for L(1) and R(2) trials.
    """
    out = {}
    nperseg = min(int(2.0 * sfreq), tcs.shape[-1])

    def run_subset(mask, tag):
        sub = tcs[mask]
        freqs, psds = welch(sub, fs=sfreq, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
        psd_mean = np.mean(psds, axis=0)  # (12, n_freqs)
        res = {}
        for r_idx, rname in enumerate(ROI_ORDER):
            exp, pmu, pbe, r2 = fit_specparam(freqs, psd_mean[r_idx], (2.0, 30.0))
            res[f"{rname}_exp"] = exp
            res[f"{rname}_mu"] = pmu
            res[f"{rname}_beta"] = pbe
            res[f"{rname}_r2"] = r2

        # Connectivity (dwPLI and PSI) in mu & beta
        for band, (lf, hf) in [("mu", (8.0, 13.0)), ("beta", (13.0, 30.0))]:
            con = mne_connectivity.spectral_connectivity_epochs(
                sub, method="wpli2_debiased", sfreq=sfreq, fmin=lf, fmax=hf, faverage=True, verbose=False
            ).get_data(output="dense")[:, :, 0]
            psi = mne_connectivity.phase_slope_index(
                sub, sfreq=sfreq, fmin=lf, fmax=hf, verbose=False
            ).get_data(output="dense")[:, :, 0]
            res[f"con_{band}"] = con
            res[f"psi_{band}"] = psi
        return res

    mL = labels_lr == 1
    mR = labels_lr == 2
    resL = run_subset(mL, "L")
    resR = run_subset(mR, "R")

    # Contralateral vs Ipsilateral specparam across all 6 anatomical pairs
    for short, _ in ROI_PAIRS:
        for feat in ("exp", "mu", "beta", "r2"):
            contra = 0.5 * (resL[f"{short}_R_{feat}"] + resR[f"{short}_L_{feat}"])
            ipsi = 0.5 * (resL[f"{short}_L_{feat}"] + resR[f"{short}_R_{feat}"])
            out[f"{prefix}_{short}_Contra_{feat}"] = contra
            out[f"{prefix}_{short}_Ipsi_{feat}"] = ipsi
            if feat != "r2":
                out[f"{prefix}_{short}_Lat_{feat}"] = contra - ipsi

    # Contralateral pathway connectivity: {SMA, PMd, S1, PPC, Occ} -> M1_contra, plus M1_ipsi -> M1_contra
    idx_map = {name: i for i, name in enumerate(ROI_ORDER)}
    for band in ("mu", "beta"):
        cL, cR = resL[f"con_{band}"], resR[f"con_{band}"]
        pL, pR = resL[f"psi_{band}"], resR[f"psi_{band}"]
        for src_roi in ("SMA", "PMd", "S1", "PPC", "Occ"):
            # Left hand: contra = R; Right hand: contra = L
            w_contra = 0.5 * (
                dwpli_sym(cL, idx_map[f"{src_roi}_R"], idx_map["M1_R"])
                + dwpli_sym(cR, idx_map[f"{src_roi}_L"], idx_map["M1_L"])
            )
            w_ipsi = 0.5 * (
                dwpli_sym(cL, idx_map[f"{src_roi}_L"], idx_map["M1_L"])
                + dwpli_sym(cR, idx_map[f"{src_roi}_R"], idx_map["M1_R"])
            )
            f_contra = 0.5 * (
                psi_flow(pL, idx_map[f"{src_roi}_R"], idx_map["M1_R"])
                + psi_flow(pR, idx_map[f"{src_roi}_L"], idx_map["M1_L"])
            )
            out[f"{prefix}_{src_roi}_M1_dwpli_{band}"] = w_contra
            out[f"{prefix}_{src_roi}_M1_dwpli_ipsi_{band}"] = w_ipsi
            out[f"{prefix}_{src_roi}_to_M1_psi_{band}"] = f_contra

        # Interhemispheric M1_ipsi -> M1_contra
        w_inter = 0.5 * (
            dwpli_sym(cL, idx_map["M1_L"], idx_map["M1_R"])
            + dwpli_sym(cR, idx_map["M1_R"], idx_map["M1_L"])
        )
        f_inter = 0.5 * (
            psi_flow(pL, idx_map["M1_L"], idx_map["M1_R"])
            + psi_flow(pR, idx_map["M1_R"], idx_map["M1_L"])
        )
        out[f"{prefix}_M1_inter_dwpli_{band}"] = w_inter
        out[f"{prefix}_M1_ipsi_to_contra_psi_{band}"] = f_inter

    return out


def run_eegbci(src, bem, trans, labels_sel, montage):
    subs = sorted(d for d in os.listdir(EEGBCI_ROOT) if d.startswith("S"))
    print(f"=== Source Space Cohort 1: EEGBCI (N={len(subs)}) ===")
    W_cache = {}
    rows = []
    t0 = time.time()

    for i, sub in enumerate(subs, 1):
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

            y = ep.events[:, 2]
            lbls = np.zeros(len(y), dtype=int)
            lbls[y == keep["T1"]] = 1
            lbls[y == keep["T2"]] = 2
            row.update(analyze_source_epochs(tcs, ep.info["sfreq"], cond, labels_lr=lbls))

            # Also extract Rest T0 mean ROI exp & periodic mu
            m_rest = y == keep["T0"]
            nperseg = min(int(2.0 * ep.info["sfreq"]), tcs.shape[-1])
            freqs, psds_r = welch(tcs[m_rest], fs=ep.info["sfreq"], nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
            psd_r = np.mean(psds_r, axis=0)
            for short, _ in ROI_PAIRS:
                iL, iR = ROI_ORDER.index(f"{short}_L"), ROI_ORDER.index(f"{short}_R")
                eL, mL, bL, _ = fit_specparam(freqs, psd_r[iL], (2.0, 30.0))
                eR, mR, bR, _ = fit_specparam(freqs, psd_r[iR], (2.0, 30.0))
                row[f"{cond}_Rest_{short}_exp"] = 0.5 * (eL + eR)
                row[f"{cond}_Rest_{short}_mu"] = 0.5 * (mL + mR)
                row[f"{cond}_Rest_{short}_beta"] = 0.5 * (bL + bR)

        rows.append(row)
        if i % 20 == 0 or i == len(subs):
            pd.DataFrame(rows).to_csv(OUT_SRC_EB, index=False)
            print(f"  [EEGBCI Src {i:03d}/{len(subs)}] elapsed={time.time()-t0:.1f}s")
    df = pd.DataFrame(rows)
    df.to_csv(OUT_SRC_EB, index=False)
    return df


def run_chang(src, bem, trans, labels_sel, montage):
    subs = sorted(
        d for d in os.listdir(CHANG_ROOT)
        if d.startswith("S") and os.path.isdir(os.path.join(CHANG_ROOT, d))
    )
    print(f"\n=== Source Space Cohort 2: Chang2025 (N={len(subs)}) ===")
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
                ep = mne.Epochs(raw, events, keep, tmin=0.5, tmax=3.8, baseline=None, preload=True, proj=True)
                eps.append(ep)
            ep_all = mne.concatenate_epochs(eps)
            key = tuple(ep_all.ch_names)
            if key not in W_cache:
                W_cache[key] = build_roi_operator(ep_all.info, src, bem, trans, labels_sel)
            tcs = np.einsum("rc,ect->ert", W_cache[key], ep_all.get_data())
            inv_m = {v: int(k) for k, v in ep_all.event_id.items()}
            lbls = np.array([inv_m[c] for c in ep_all.events[:, 2]], dtype=int)
            return tcs, lbls, ep_all.info["sfreq"]

        row = {"subject": sub}
        for cond, files in [("ME", pick("ME")), ("MI", pick("MI", "Mirror")), ("VR", pick("VR"))]:
            tcs, lbls, sf = load_tcs(files, ("1", "2"))
            row.update(analyze_source_epochs(tcs, sf, cond, labels_lr=lbls))

        for cond, pL, pR in [
            ("Mirror", "Mirror_left", "Mirror_right"),
            ("Image", "Image_left", "Image_right"),
            ("Aux", "Aux_left", "Aux_right"),
        ]:
            tL, lblL, sf = load_tcs(pick(pL), ("1",))
            tR, lblR, _ = load_tcs(pick(pR), ("2",))
            tcs = np.concatenate([tL, tR], axis=0)
            lbls = np.concatenate([lblL, lblR], axis=0)
            row.update(analyze_source_epochs(tcs, sf, cond, labels_lr=lbls))

        rows.append(row)
        if i % 7 == 0 or i == len(subs):
            pd.DataFrame(rows).to_csv(OUT_SRC_CH, index=False)
            print(f"  [Chang Src {i:02d}/{len(subs)}] elapsed={time.time()-t0:.1f}s")
    df = pd.DataFrame(rows)
    df.to_csv(OUT_SRC_CH, index=False)
    return df


def pstat(df, a, b, label):
    x, y = df[a].values, df[b].values
    t, pt = ttest_rel(y, x)
    _, pw = wilcoxon(y - x)
    print(f"  {label:46s}: {x.mean():+.4f} -> {y.mean():+.4f} (diff={(y-x).mean():+.4f}, t={t:+.3f}, p_t={pt:.2e}, p_w={pw:.2e})")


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

    print("\n================ SOURCE SPACE RESULTS: EEGBCI (N={}) ================".format(len(df_eb)))
    print("--- 1. Anatomical Localization of Contralateral-Ipsilateral Asymmetry (Ipsi -> Contra) ---")
    for cond in ("ME", "MI"):
        print(f"  [{cond}]")
        for short, _ in ROI_PAIRS:
            pstat(df_eb, f"{cond}_{short}_Ipsi_exp", f"{cond}_{short}_Contra_exp", f"{cond} {short:4s} 1/f Exp (Ipsi vs Contra)")
            pstat(df_eb, f"{cond}_{short}_Ipsi_mu", f"{cond}_{short}_Contra_mu", f"{cond} {short:4s} Per Mu  (Ipsi vs Contra)")

    print("\n--- 2. Direct ME vs MI Source Comparison (Contralateral ROIs) ---")
    for short, _ in ROI_PAIRS:
        pstat(df_eb, f"ME_{short}_Contra_exp", f"MI_{short}_Contra_exp", f"Contra {short:4s} 1/f Exp (ME vs MI)")
        pstat(df_eb, f"ME_{short}_Contra_mu", f"MI_{short}_Contra_mu", f"Contra {short:4s} Per Mu  (ME vs MI)")

    print("\n--- 3. Source-Space Connectivity & Directed PSI Flow (ME vs MI) ---")
    for band in ("mu", "beta"):
        for src_roi in ("SMA", "PMd", "S1", "PPC", "Occ"):
            pstat(df_eb, f"ME_{src_roi}_M1_dwpli_{band}", f"MI_{src_roi}_M1_dwpli_{band}", f"dwPLI {src_roi}->M1 ({band}) ME vs MI")
            pstat(df_eb, f"ME_{src_roi}_to_M1_psi_{band}", f"MI_{src_roi}_to_M1_psi_{band}", f"PSI   {src_roi}->M1 ({band}) ME vs MI")
        pstat(df_eb, f"ME_M1_inter_dwpli_{band}", f"MI_M1_inter_dwpli_{band}", f"dwPLI M1_inter ({band}) ME vs MI")
        pstat(df_eb, f"ME_M1_ipsi_to_contra_psi_{band}", f"MI_M1_ipsi_to_contra_psi_{band}", f"PSI M1_ipsi->contra ({band}) ME vs MI")

    print("\n================ SOURCE SPACE RESULTS: CHANG2025 (N={}) ================".format(len(df_ch)))
    for modal in ("MI", "Image", "VR", "Mirror", "Aux", "ME"):
        _, pm1_e = ttest_rel(df_ch[f"{modal}_M1_Contra_exp"], df_ch[f"{modal}_M1_Ipsi_exp"])
        _, ps1_e = ttest_rel(df_ch[f"{modal}_S1_Contra_exp"], df_ch[f"{modal}_S1_Ipsi_exp"])
        _, pm1_m = ttest_rel(df_ch[f"{modal}_M1_Contra_mu"], df_ch[f"{modal}_M1_Ipsi_mu"])
        print(
            f"  {modal:6s} | M1 Lat Exp={df_ch[f'{modal}_M1_Lat_exp'].mean():+.4f} (p={pm1_e:.2e}) | "
            f"S1 Lat Exp={df_ch[f'{modal}_S1_Lat_exp'].mean():+.4f} (p={ps1_e:.2e}) | "
            f"M1 Lat Mu={df_ch[f'{modal}_M1_Lat_mu'].mean():+.4f} (p={pm1_m:.2e})"
        )

    print(f"\nAll source-space analyses completed in {(time.time()-t0)/60:.1f} min.")


if __name__ == "__main__":
    main()
