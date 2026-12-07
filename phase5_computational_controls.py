"""
Phase 5: Computational Specificity Controls (Zero New Data Collection)
Addresses three core methodological reviewer critiques:
  1. Control A (Spatial Leakage / Resolution): Exact eLORETA ROI-to-ROI Cross-Talk
     Function (CTF) matrix on fsaverage for both EEGBCI (64-ch) and Chang2025 (59-ch),
     plus a dynamic spectral forward simulation testing whether pure M1 1/f steepening
     can leak into S1 with higher amplitude/slope than M1 itself.
  2. Control B (Periodic-Aperiodic Trade-off Simulation): Monte Carlo colored-noise
     time-series simulation matched to our exact FIR filter, Welch PSD, and specparam
     [2,30] Hz settings to quantify any artificial 1/f slope bias induced solely by
     mu/beta ERD suppression vs preserved resting idling.
  3. Control C (Empirical Induced-Activity & S1-M1 Orthogonalization Controls across
     all N=137 participants):
       - Trial-averaged evoked response (ERP/MRCP) subtraction prior to Welch/specparam
         across EEGBCI (N=109, ME/MI) and Chang2025 (N=28, ME/MI/Aux).
       - Zero-lag leakage regression (S1 orthogonalized to concurrent M1, and vice versa)
         to verify S1 1/f steepening survives removal of all instantaneous M1 leakage.
"""

import os
import glob
import time
import warnings
import numpy as np
import pandas as pd
import mne
from scipy.signal import welch
from scipy.stats import ttest_rel, wilcoxon
from specparam import SpectralModel

mne.set_log_level("ERROR")
warnings.filterwarnings("ignore")

from paths_config import CHANG_ROOT, EEGBCI_ROOT, FS_DIR, SUBJECTS_DIR, project_path

OUT_CTF = project_path("phase5_ctf_summary.csv")
OUT_SIM = project_path("phase5_specparam_sim.csv")
OUT_EB = project_path("phase5_erpsub_eegbci.csv")
OUT_CH = project_path("phase5_erpsub_chang2025.csv")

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


def build_forward_and_roi_operator(info, src, bem, trans, labels_sel):
    """Build forward solution, inverse operator, and exact linear ROI filter W_roi."""
    fwd = mne.make_forward_solution(info, trans=trans, src=src, bem=bem, eeg=True, mindist=5.0, n_jobs=1)
    cov = mne.make_ad_hoc_cov(info)
    inv = mne.minimum_norm.make_inverse_operator(info, fwd, cov, loose=0.2, depth=0.8)
    evk_id = mne.EvokedArray(np.eye(len(info["ch_names"])), info, tmin=0.0)
    stc_id = mne.minimum_norm.apply_inverse(evk_id, inv, lambda2=1.0 / 9.0, method="eLORETA", pick_ori="normal")
    W_roi = mne.extract_label_time_course(stc_id, labels_sel, src, mode="mean_flip")
    return fwd, inv, W_roi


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


def synthesize_1f_plus_peaks(n_trials, n_times, sfreq, exp_true, mu_amp, beta_amp, rng):
    """Synthesize colored-noise 1/f^exp time series plus independent-phase mu/beta bursts."""
    freqs = np.fft.rfftfreq(n_times, d=1.0 / sfreq)
    amp_1f = np.zeros_like(freqs)
    pos = freqs >= 1.0
    amp_1f[pos] = freqs[pos] ** (-0.5 * exp_true)
    amp_1f[~pos] = 1.0  # bounded DC/sub-1Hz prior to FIR highpass

    # Narrowband Gaussian peaks added in amplitude spectrum -> controlled log-power excess
    if mu_amp > 0:
        amp_1f = amp_1f * np.sqrt(1.0 + mu_amp * np.exp(-0.5 * ((freqs - 10.5) / 1.5) ** 2))
    if beta_amp > 0:
        amp_1f = amp_1f * np.sqrt(1.0 + beta_amp * np.exp(-0.5 * ((freqs - 20.0) / 2.8) ** 2))

    # Random phases per trial -> stationary Gaussian colored stochastic process
    phases = rng.uniform(0, 2.0 * np.pi, size=(n_trials, len(freqs)))
    spec = amp_1f[None, :] * np.exp(1j * phases)
    spec[:, 0] = 0.0
    if n_times % 2 == 0:
        spec[:, -1] = np.real(spec[:, -1])
    x = np.fft.irfft(spec, n=n_times, axis=1)
    x = (x - np.mean(x, axis=1, keepdims=True)) / (np.std(x, axis=1, keepdims=True) + 1e-12)
    return x


def run_control_a_ctf(src, bem, trans, labels_sel, montage):
    """Control A: Exact eLORETA ROI-to-ROI Cross-Talk Matrix + Forward 1/f Leakage Simulation."""
    print("\n=== Control A: eLORETA Spatial Resolution & Cross-Talk Function (CTF) ===")
    rows = []
    rng = np.random.default_rng(2026)

    # Load one canonical EEGBCI info (64-ch) and one canonical Chang2025 info (59-ch)
    eb_fp = os.path.join(EEGBCI_ROOT, "S001", "S001R03.edf")
    raw_eb = mne.io.read_raw_edf(eb_fp, preload=True)
    mne.datasets.eegbci.standardize(raw_eb)
    raw_eb.set_montage(montage, on_missing="ignore")
    raw_eb.set_eeg_reference("average", projection=True)
    raw_eb.apply_proj()

    ch_fp = sorted(glob.glob(os.path.join(CHANG_ROOT, "S201", "*ME*.set")))[0]
    raw_ch = mne.io.read_raw_eeglab(ch_fp, preload=True)
    raw_ch.set_montage(montage, on_missing="ignore")
    raw_ch.set_eeg_reference("average", projection=True)
    raw_ch.apply_proj()

    # Source space vertex offsets (lh + rh)
    v_lh = src[0]["vertno"]
    v_rh = src[1]["vertno"]
    n_lh = len(v_lh)

    for cohort_name, raw_ref in [("EEGBCI_64ch", raw_eb), ("Chang2025_59ch", raw_ch)]:
        fwd, _, W_roi = build_forward_and_roi_operator(raw_ref.info, src, bem, trans, labels_sel)
        fwd_fixed = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True)
        G_norm = fwd_fixed["sol"]["data"]  # (n_ch, n_src_total)
        # Apply common average reference operator matching raw.set_eeg_reference("average")
        n_ch = G_norm.shape[0]
        H_avg = np.eye(n_ch) - np.ones((n_ch, n_ch)) / n_ch
        G_avg = H_avg @ G_norm

        # Build normalized cortical pattern vector a_j for each of the 12 ROIs matching mean_flip
        A_roi = np.zeros((G_avg.shape[1], len(labels_sel)))
        for j, lbl in enumerate(labels_sel):
            flips = mne.label.label_sign_flip(lbl, src)
            if lbl.hemi == "lh":
                verts_in = lbl.get_vertices_used(v_lh)
                idx_in_lh = np.searchsorted(v_lh, verts_in)
                A_roi[idx_in_lh, j] = flips / len(idx_in_lh)
            else:
                verts_in = lbl.get_vertices_used(v_rh)
                idx_in_rh = np.searchsorted(v_rh, verts_in)
                A_roi[n_lh + idx_in_rh, j] = flips / len(idx_in_rh)

        # Forward-to-ROI response matrix R[i, j] = reconstructed amplitude in ROI i from unit activation in ROI j
        R = W_roi @ (G_avg @ A_roi)  # (12, 12)
        diag_R = np.abs(np.diag(R))
        CTF_amp = np.abs(R) / diag_R[None, :]  # amplitude leakage relative to source ROI j

        # Report key left/right cross-talk fractions (averaged symmetrically across L/R hemispheres)
        def sym_leak(target, source):
            a = CTF_amp[IDX_MAP[f"{target}_L"], IDX_MAP[f"{source}_L"]]
            b = CTF_amp[IDX_MAP[f"{target}_R"], IDX_MAP[f"{source}_R"]]
            return float(0.5 * (a + b))

        m1_to_s1 = sym_leak("S1", "M1")
        s1_to_m1 = sym_leak("M1", "S1")
        m1_to_sma = sym_leak("SMA", "M1")
        sma_to_m1 = sym_leak("M1", "SMA")
        m1_to_occ = sym_leak("Occ", "M1")
        s1_to_occ = sym_leak("Occ", "S1")
        m1_to_m1c = float(0.5 * (
            CTF_amp[IDX_MAP["M1_R"], IDX_MAP["M1_L"]] + CTF_amp[IDX_MAP["M1_L"], IDX_MAP["M1_R"]]
        ))
        s1_to_s1c = float(0.5 * (
            CTF_amp[IDX_MAP["S1_R"], IDX_MAP["S1_L"]] + CTF_amp[IDX_MAP["S1_L"], IDX_MAP["S1_R"]]
        ))

        print(f"  [{cohort_name}] Amplitude Cross-Talk Ratios (|reconstructed target| / |reconstructed source|):")
        print(f"    M1 -> S1: {m1_to_s1:.3f} (power {(m1_to_s1**2)*100:.1f}%) | S1 -> M1: {s1_to_m1:.3f} (power {(s1_to_m1**2)*100:.1f}%)")
        print(f"    M1 -> SMA: {m1_to_sma:.3f} | SMA -> M1: {sma_to_m1:.3f} | M1 -> Occ: {m1_to_occ:.3f} | S1 -> Occ: {s1_to_occ:.3f}")
        print(f"    Cross-hemisphere: M1_L<->M1_R: {m1_to_m1c:.3f} | S1_L<->S1_R: {s1_to_s1c:.3f}")

        # Dynamic spectral forward test:
        # Inject pure unilateral 1/f steepening ONLY in M1_L (chi=1.10) vs background baseline in all other 11 ROIs (chi=0.80)
        # Check whether M1-only steepening can ever yield reconstructed S1 Lat_exp > M1 Lat_exp!
        sfreq = 250.0
        n_trials, n_times = 80, int(3.3 * sfreq)
        lat_m1_from_m1, lat_s1_from_m1 = [], []
        lat_m1_from_s1, lat_s1_from_s1 = [], []

        for seed_case, active_roi, store_m1, store_s1 in [
            ("Pure_M1_Steepening", "M1_L", lat_m1_from_m1, lat_s1_from_m1),
            ("Pure_S1_Steepening", "S1_L", lat_m1_from_s1, lat_s1_from_s1),
        ]:
            src_signals = np.zeros((n_trials, 12, n_times))
            for r_i, r_name in enumerate(ROI_ORDER):
                exp_r = 1.15 if r_name == active_roi else 0.80
                src_signals[:, r_i, :] = synthesize_1f_plus_peaks(n_trials, n_times, sfreq, exp_r, 0.4, 0.2, rng)
            # Forward project through G_avg @ A_roi then invert through W_roi
            mix_M = W_roi @ (G_avg @ A_roi)  # exact 12x12 mixing operator (normalized to unit cortical strength)
            rec_tcs = np.einsum("ij,ejt->eit", mix_M, src_signals)
            # Welch + specparam [2,30] Hz
            freqs, psds = welch(rec_tcs, fs=sfreq, nperseg=int(2.0 * sfreq), noverlap=int(sfreq), axis=-1)
            psd_m = np.mean(psds, axis=0)
            e_m1_L = fit_specparam(freqs, psd_m[IDX_MAP["M1_L"]])[0]
            e_m1_R = fit_specparam(freqs, psd_m[IDX_MAP["M1_R"]])[0]
            e_s1_L = fit_specparam(freqs, psd_m[IDX_MAP["S1_L"]])[0]
            e_s1_R = fit_specparam(freqs, psd_m[IDX_MAP["S1_R"]])[0]
            store_m1.append(e_m1_L - e_m1_R)
            store_s1.append(e_s1_L - e_s1_R)

            print(
                f"    Forward Sim [{seed_case:18s}]: Reconstructed M1 Lat_exp={e_m1_L - e_m1_R:+.4f}, "
                f"S1 Lat_exp={e_s1_L - e_s1_R:+.4f} (S1/M1 ratio={(e_s1_L-e_s1_R)/(e_m1_L-e_m1_R):.3f})"
            )

            rows.append({
                "cohort": cohort_name,
                "m1_to_s1_amp": m1_to_s1,
                "s1_to_m1_amp": s1_to_m1,
                "m1_to_sma_amp": m1_to_sma,
                "sma_to_m1_amp": sma_to_m1,
                "m1_to_occ_amp": m1_to_occ,
                "s1_to_occ_amp": s1_to_occ,
                "m1_inter_amp": m1_to_m1c,
                "s1_inter_amp": s1_to_s1c,
                "sim_case": seed_case,
                "rec_M1_Lat_exp": e_m1_L - e_m1_R,
                "rec_S1_Lat_exp": e_s1_L - e_s1_R,
            })

    df_ctf = pd.DataFrame(rows)
    df_ctf.to_csv(OUT_CTF, index=False)
    return df_ctf


def run_control_b_specparam_sim():
    """Control B: Monte Carlo simulation testing whether periodic mu/beta ERD shifts 1/f exponent."""
    print("\n=== Control B: Specparam Periodic-Aperiodic Trade-Off Simulation ===")
    rng = np.random.default_rng(137)
    sfreq = 250.0
    n_mc = 100  # 100 synthetic subjects per condition grid cell
    n_trials = 60

    regimes = [
        ("Null_Pure1f", 0.0, 0.0),
        ("Strong_ERD_ME", 0.15, 0.10),
        ("Moderate_Mu_MI", 1.80, 0.50),
        ("High_Idling_Rest", 4.50, 0.90),
    ]

    rows = []
    for win_name, n_sec, nperseg_s, nfft_s in [
        ("FullEpoch_3.3s", 3.3, 2.0, 2.0),
        ("LateWindow_2.3s", 2.3, 1.0, 2.0),
    ]:
        n_times = int(n_sec * sfreq)
        nperseg = int(nperseg_s * sfreq)
        nfft = int(nfft_s * sfreq)
        for exp_true in (0.75, 1.00):
            for reg_name, mu_amp, beta_amp in regimes:
                est_exps, est_mus, est_r2s = [], [], []
                for _ in range(n_mc):
                    sig = synthesize_1f_plus_peaks(n_trials, n_times, sfreq, exp_true, mu_amp, beta_amp, rng)
                    sig = mne.filter.filter_data(sig, sfreq, 1.0, 45.0, fir_design="firwin", verbose=False)
                    freqs, psds = welch(sig, fs=sfreq, nperseg=nperseg, noverlap=nperseg // 2, nfft=nfft, axis=-1)
                    psd_m = np.mean(psds, axis=0)
                    e, mu_r, _, r2 = fit_specparam(freqs, psd_m, (2.0, 30.0))
                    est_exps.append(e)
                    est_mus.append(mu_r)
                    est_r2s.append(r2)
                bias = float(np.mean(est_exps) - exp_true)
                sd = float(np.std(est_exps))
                mu_mean = float(np.mean(est_mus))
                print(
                    f"  [{win_name:15s} | true={exp_true:.2f} | {reg_name:16s}] "
                    f"resid_mu={mu_mean:+.3f} -> est_exp={np.mean(est_exps):.4f} +- {sd:.4f} (bias={bias:+.4f}, R2={np.mean(est_r2s):.3f})"
                )
                rows.append({
                    "window": win_name,
                    "exp_true": exp_true,
                    "regime": reg_name,
                    "mu_amp": mu_amp,
                    "beta_amp": beta_amp,
                    "resid_mu_mean": mu_mean,
                    "exp_est_mean": float(np.mean(est_exps)),
                    "exp_est_sd": sd,
                    "bias": bias,
                    "r2_mean": float(np.mean(est_r2s)),
                })

    df_sim = pd.DataFrame(rows)
    df_sim.to_csv(OUT_SIM, index=False)
    return df_sim


def analyze_erp_and_orth(tcs, lbls, sfreq, prefix):
    """
    Compute specparam [2,30] Hz on:
      1) ERP-subtracted (pure induced) S1, M1, SMA, Occ time courses (`ERPsub`).
      2) Symmetric within-hemisphere zero-lag orthogonalized S1|M1 and M1|S1 (`Orth`) on ERPsub data.
    """
    out = {}
    nperseg = min(int(2.0 * sfreq), tcs.shape[-1])
    mL = lbls == 1
    mR = lbls == 2

    # 1. Subtract condition-specific trial-averaged ERP/MRCP separately for Left and Right trials
    tcs_ind = np.empty_like(tcs)
    tcs_ind[mL] = tcs[mL] - np.mean(tcs[mL], axis=0, keepdims=True)
    tcs_ind[mR] = tcs[mR] - np.mean(tcs[mR], axis=0, keepdims=True)

    def fit_lr(sig_arr, rois_list, tag):
        res_out = {}
        freqs_L, psds_L = welch(sig_arr[mL], fs=sfreq, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
        freqs_R, psds_R = welch(sig_arr[mR], fs=sfreq, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
        pL = np.mean(psds_L, axis=0)
        pR = np.mean(psds_R, axis=0)
        for short in rois_list:
            iL, iR = IDX_MAP[f"{short}_L"], IDX_MAP[f"{short}_R"]
            e_LR, m_LR, _, r_LR = fit_specparam(freqs_L, pL[iR])
            e_LL, m_LL, _, r_LL = fit_specparam(freqs_L, pL[iL])
            e_RL, m_RL, _, r_RL = fit_specparam(freqs_R, pR[iL])
            e_RR, m_RR, _, r_RR = fit_specparam(freqs_R, pR[iR])
            con_e, ips_e = 0.5 * (e_LR + e_RL), 0.5 * (e_LL + e_RR)
            con_m, ips_m = 0.5 * (m_LR + m_RL), 0.5 * (m_LL + m_RR)
            res_out[f"{prefix}_{tag}_{short}_Contra_exp"] = con_e
            res_out[f"{prefix}_{tag}_{short}_Ipsi_exp"] = ips_e
            res_out[f"{prefix}_{tag}_{short}_Lat_exp"] = con_e - ips_e
            res_out[f"{prefix}_{tag}_{short}_Contra_mu"] = con_m
            res_out[f"{prefix}_{tag}_{short}_Ipsi_mu"] = ips_m
            res_out[f"{prefix}_{tag}_{short}_Lat_mu"] = con_m - ips_m
            res_out[f"{prefix}_{tag}_{short}_r2"] = 0.5 * (r_LR + r_RL)
        return res_out

    out.update(fit_lr(tcs_ind, ["M1", "S1", "SMA", "Occ"], "ERPsub"))

    # 2. Within-hemisphere zero-lag orthogonalization between S1 and M1 (separately per L/R hand pool)
    # Remove any linear instantaneous component in S1 explained by concurrent ipsilateral M1 (and vice versa).
    tcs_orth = np.copy(tcs_ind)
    for mask in (mL, mR):
        for hemi in ("L", "R"):
            im1 = IDX_MAP[f"M1_{hemi}"]
            is1 = IDX_MAP[f"S1_{hemi}"]
            m1_vec = tcs_ind[mask, im1, :].reshape(-1)
            s1_vec = tcs_ind[mask, is1, :].reshape(-1)
            m1_c = m1_vec - np.mean(m1_vec)
            s1_c = s1_vec - np.mean(s1_vec)
            beta_m1_to_s1 = np.dot(s1_c, m1_c) / (np.dot(m1_c, m1_c) + 1e-30)
            beta_s1_to_m1 = np.dot(m1_c, s1_c) / (np.dot(s1_c, s1_c) + 1e-30)
            s1_resid = s1_vec - beta_m1_to_s1 * m1_vec
            m1_resid = m1_vec - beta_s1_to_m1 * s1_vec
            tcs_orth[mask, is1, :] = s1_resid.reshape(tcs_ind[mask, is1, :].shape)
            tcs_orth[mask, im1, :] = m1_resid.reshape(tcs_ind[mask, im1, :].shape)

    out.update(fit_lr(tcs_orth, ["M1", "S1"], "Orth"))
    return out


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


def run_control_c_eegbci(src, bem, trans, labels_sel, montage):
    subs = sorted(d for d in os.listdir(EEGBCI_ROOT) if d.startswith("S"))
    print(f"\n=== Control C Cohort 1: EEGBCI ERP-Subtracted & Orthogonalized (N={len(subs)}) ===")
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
                deskew_bci2000_raw(raw)
                raw.set_montage(montage, on_missing="ignore")
                raw.set_eeg_reference("average", projection=True)
                raw.filter(1.0, 45.0, fir_design="firwin")
                if raw.info["sfreq"] != 160.0:
                    raw.resample(160.0, npad="auto")
                raws.append(raw)
            raw_all = mne.concatenate_raws(raws)
            events, ev_id = mne.events_from_annotations(raw_all)
            keep = {k: v for k, v in ev_id.items() if k in ("T1", "T2")}
            ep = mne.Epochs(raw_all, events, keep, tmin=0.5, tmax=3.8, baseline=None, preload=True, proj=True)

            key = tuple(ep.ch_names)
            if key not in W_cache:
                _, _, W_cache[key] = build_forward_and_roi_operator(ep.info, src, bem, trans, labels_sel)
            tcs = np.einsum("rc,ect->ert", W_cache[key], ep.get_data())
            y = ep.events[:, 2]
            lbls = np.where(y == keep["T1"], 1, 2)
            row.update(analyze_erp_and_orth(tcs, lbls, ep.info["sfreq"], cond))

        rows.append(row)
        if i % 25 == 0 or i == len(subs):
            pd.DataFrame(rows).to_csv(OUT_EB, index=False)
            print(f"  [EEGBCI Ctrl {i:03d}/{len(subs)}] elapsed={time.time()-t0:.1f}s")
    df = pd.DataFrame(rows)
    df.to_csv(OUT_EB, index=False)
    return df


def run_control_c_chang(src, bem, trans, labels_sel, montage):
    subs = sorted(d for d in os.listdir(CHANG_ROOT) if d.startswith("S") and os.path.isdir(os.path.join(CHANG_ROOT, d)))
    print(f"\n=== Control C Cohort 2: Chang2025 ERP-Subtracted & Orthogonalized (N={len(subs)}) ===")
    W_cache = {}
    rows = []
    t0 = time.time()

    for i, sub in enumerate(subs, 1):
        sdir = os.path.join(CHANG_ROOT, sub)
        all_files = sorted(glob.glob(os.path.join(sdir, "*.set")))

        def pick(prefix, exclude=None):
            return [
                f for f in all_files
                if os.path.basename(f)[len(sub) + 1 : -4].startswith(prefix)
                and (not exclude or exclude not in os.path.basename(f)[len(sub) + 1 : -4])
            ]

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
                _, _, W_cache[key] = build_forward_and_roi_operator(ep_all.info, src, bem, trans, labels_sel)
            tcs = np.einsum("rc,ect->ert", W_cache[key], ep_all.get_data())
            inv_m = {v: int(k) for k, v in ep_all.event_id.items()}
            lbls = np.array([inv_m[c] for c in ep_all.events[:, 2]], dtype=int)
            return tcs, lbls, ep_all.info["sfreq"]

        row = {"subject": sub}
        for cond, files in [("ME", pick("ME")), ("MI", pick("MI", "Mirror"))]:
            tcs, lbls, sf = load_tcs(files, ("1", "2"))
            row.update(analyze_erp_and_orth(tcs, lbls, sf, cond))

        tL, lblL, sf = load_tcs(pick("Aux_left"), ("1",))
        tR, lblR, _ = load_tcs(pick("Aux_right"), ("2",))
        row.update(analyze_erp_and_orth(np.concatenate([tL, tR], axis=0), np.concatenate([lblL, lblR], axis=0), sf, "Aux"))

        rows.append(row)
        if i % 7 == 0 or i == len(subs):
            pd.DataFrame(rows).to_csv(OUT_CH, index=False)
            print(f"  [Chang Ctrl {i:02d}/{len(subs)}] elapsed={time.time()-t0:.1f}s")
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CH, index=False)
    return df


def pstat(df, a, b, label):
    x, y = df[a].values, df[b].values
    t, pt = ttest_rel(y, x)
    _, pw = wilcoxon(y - x)
    print(f"  {label:48s}: {x.mean():+.4f} -> {y.mean():+.4f} (diff={(y-x).mean():+.4f}, t={t:+.3f}, p_t={pt:.2e}, p_w={pw:.2e})")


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

    run_control_a_ctf(src, bem, trans, labels_sel, montage)
    run_control_b_specparam_sim()
    df_eb = run_control_c_eegbci(src, bem, trans, labels_sel, montage)
    df_ch = run_control_c_chang(src, bem, trans, labels_sel, montage)

    df_all = pd.concat([df_eb, df_ch], ignore_index=True)
    print(f"\n================ COMBINED N={len(df_all)} ERP-SUBTRACTED & ORTHOGONALIZED CHECKS ================")
    for roi in ("S1", "M1", "SMA", "Occ"):
        pstat(df_all, f"ME_ERPsub_{roi}_Ipsi_exp", f"ME_ERPsub_{roi}_Contra_exp", f"ME ERPsub {roi:3s} 1/f (Ipsi vs Contra)")
        pstat(df_all, f"MI_ERPsub_{roi}_Ipsi_exp", f"MI_ERPsub_{roi}_Contra_exp", f"MI ERPsub {roi:3s} 1/f (Ipsi vs Contra)")
        pstat(df_all, f"MI_ERPsub_{roi}_Lat_exp", f"ME_ERPsub_{roi}_Lat_exp", f"ERPsub {roi:3s} Lat_exp (MI -> ME)")
        pstat(df_all, f"ME_ERPsub_{roi}_Lat_mu", f"MI_ERPsub_{roi}_Lat_mu", f"ERPsub {roi:3s} Lat_mu  (ME -> MI)")

    print("\n--- Zero-Lag S1|M1 Orthogonalized Control (Combined N=137) ---")
    pstat(df_all, "ME_Orth_S1_Ipsi_exp", "ME_Orth_S1_Contra_exp", "ME Orth(S1|M1) S1 1/f (Ipsi->Contra)")
    pstat(df_all, "MI_Orth_S1_Lat_exp", "ME_Orth_S1_Lat_exp", "Orth(S1|M1) S1 Lat_exp (MI -> ME)")
    pstat(df_all, "ME_Orth_M1_Ipsi_exp", "ME_Orth_M1_Contra_exp", "ME Orth(M1|S1) M1 1/f (Ipsi->Contra)")

    print(f"\n--- Chang2025 (N={len(df_ch)}) Aux ERP-Subtracted & Orthogonalized S1 Check ---")
    pstat(df_ch, "Aux_ERPsub_S1_Ipsi_exp", "Aux_ERPsub_S1_Contra_exp", "Aux ERPsub S1 1/f (Ipsi -> Contra)")
    pstat(df_ch, "Aux_ERPsub_M1_Ipsi_mu", "Aux_ERPsub_M1_Contra_mu", "Aux ERPsub M1 mu  (Ipsi -> Contra)")
    pstat(df_ch, "Aux_Orth_S1_Ipsi_exp", "Aux_Orth_S1_Contra_exp", "Aux Orth(S1|M1) S1 1/f (Ipsi->Contra)")

    print(f"\nPhase 5 computational controls completed in {(time.time()-t0)/60:.1f} min.")


if __name__ == "__main__":
    main()
