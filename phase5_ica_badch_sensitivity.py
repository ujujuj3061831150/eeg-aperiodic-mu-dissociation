"""
Phase 5 Sensitivity Control: Automated Bad-Channel Interpolation + Extended-Infomax ICA / ICLabel
across both primary human EEG cohorts (N = 137: EEGBCI n = 109 + Chang2025 n = 28).

Protocol:
  1. Per-run automated bad-channel detection on 1-45 Hz FIR-filtered, spatial-median-referenced EEG:
       - Flat/dead channel: robust MAD-SD < 0.1 uV or modified z(log10 MAD-SD) < -4.0
       - Extreme amplitude outlier: modified z(log10 MAD-SD) > 4.0
       - Spatial decorrelation (PREP-style): max |r| with 4 nearest 3D montage neighbors < 0.40
     Detected bad channels are repaired per run via MNE spherical-spline interpolation before CAR.
  2. Joint participant-level Extended-Infomax ICA (n_components = min(30, rank), random_state = 42)
     fitted on concatenated, bad-channel-interpolated, average-referenced task runs filtered at
     1-75 Hz (EEGBCI, fs = 160 Hz) or 1-100 Hz (Chang2025, fs = 250 Hz), classified via mne-icalabel
     (ICLabel neural network). Using one shared ICA per participant across ME and MI prevents
     asymmetric task-specific filtering bias.
  3. Two automated artifact rejection regimes applied linearly to the 1-45 Hz CAR-referenced runs:
       - Primary (ALL): exclude ICLabel 'eye blink', 'muscle artifact', 'heart beat', 'line noise',
         and 'channel noise' components with probability >= 0.80.
       - Ocular-only (EYE): exclude ICLabel 'eye blink' components with probability >= 0.80.
  4. Identical fsaverage eLORETA spatial projection (W_roi), [0.5, 3.8] s epochs, Welch PSD
     (nperseg = 2.0 s, 50% overlap), and 2-30 Hz specparam (fixed mode) as phase2_2_source_space.py.

Exports:
  - phase5_ica_eegbci.csv (n = 109; ME, MI, T0 rest, and R01 standalone eyes-open rest)
  - phase5_ica_chang2025.csv (n = 28; ME, MI, and Aux glove-driven assistance)
"""

import os

# Prevent BLAS thread oversubscription across worker processes
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import glob
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import mne
import numpy as np
import pandas as pd
from mne.preprocessing import ICA
from mne_icalabel import label_components
from scipy.signal import welch
from scipy.stats import pearsonr, spearmanr, t as student_t, ttest_rel, wilcoxon
from specparam import SpectralModel
from statsmodels.stats.multitest import multipletests

from paths_config import CHANG_ROOT, EEGBCI_ROOT, FS_DIR, SUBJECTS_DIR, project_path

mne.set_log_level("ERROR")
warnings.filterwarnings("ignore")

OUT_EB = project_path("phase5_ica_eegbci.csv")
OUT_CH = project_path("phase5_ica_chang2025.csv")

ROI_PAIRS = [
    ("M1", "precentral"),
    ("S1", "postcentral"),
    ("SMA", "superiorfrontal"),
    ("PMd", "caudalmiddlefrontal"),
    ("PPC", "superiorparietal"),
    ("Occ", "lateraloccipital"),
]
ROI_ORDER = []
for _short, _ in ROI_PAIRS:
    ROI_ORDER.extend([f"{_short}_L", f"{_short}_R"])

ARTIFACT_CLASSES = {
    "eye blink",
    "muscle artifact",
    "heart beat",
    "line noise",
    "channel noise",
}
ICLABEL_PROB_THRESH = 0.80


def build_roi_operator(info, src, bem, trans, labels_sel):
    """Build exact linear eLORETA spatial filter (12, n_ch) for a given montage Info."""
    fwd = mne.make_forward_solution(
        info, trans=trans, src=src, bem=bem, eeg=True, mindist=5.0, n_jobs=1
    )
    cov = mne.make_ad_hoc_cov(info)
    inv = mne.minimum_norm.make_inverse_operator(info, fwd, cov, loose=0.2, depth=0.8)
    evk_id = mne.EvokedArray(np.eye(len(info["ch_names"])), info, tmin=0.0)
    stc_id = mne.minimum_norm.apply_inverse(
        evk_id, inv, lambda2=1.0 / 9.0, method="eLORETA", pick_ori="normal"
    )
    return mne.extract_label_time_course(stc_id, labels_sel, src, mode="mean_flip")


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


def detect_bad_channels(raw_filt):
    """PREP-style automated bad-channel detection on 1-45 Hz filtered data."""
    data = raw_filt.get_data()  # (n_ch, n_times)
    data_ref = data - np.median(data, axis=0, keepdims=True)
    med = np.median(data_ref, axis=1, keepdims=True)
    mad_sd = 1.4826 * np.median(np.abs(data_ref - med), axis=1)
    log_sd = np.log10(np.maximum(mad_sd, 1e-15))
    mad_log = np.median(np.abs(log_sd - np.median(log_sd))) + 1e-12
    z_sd = 0.6745 * (log_sd - np.median(log_sd)) / mad_log

    pos = np.array([ch["loc"][:3] for ch in raw_filt.info["chs"]])
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    np.fill_diagonal(dist, np.inf)

    step = max(1, data_ref.shape[1] // 40000)
    sub = data_ref[:, ::step]
    std = np.std(sub, axis=1)
    valid = std > 1e-12
    C = np.zeros((len(raw_filt.ch_names), len(raw_filt.ch_names)), dtype=float)
    if np.sum(valid) >= 2:
        C_sub = np.abs(np.corrcoef(sub[valid]))
        C_sub = np.nan_to_num(C_sub, nan=0.0)
        idx_v = np.where(valid)[0]
        C[np.ix_(idx_v, idx_v)] = C_sub
    np.fill_diagonal(C, 0.0)

    max_nn_r = np.zeros(len(raw_filt.ch_names), dtype=float)
    for i in range(len(raw_filt.ch_names)):
        nn = np.argsort(dist[i])[:4]
        max_nn_r[i] = float(np.max(C[i, nn]))

    bad_mask = (mad_sd < 1e-7) | (z_sd < -4.0) | (z_sd > 4.0) | (max_nn_r < 0.40)
    bad_idx = np.where(bad_mask)[0]
    # Safety cap only if extreme corrupted recording flags >25% of montage
    max_cap = max(1, len(raw_filt.ch_names) // 4)
    if len(bad_idx) > max_cap:
        # Rank by severity: lowest max_nn_r / highest |z_sd|
        score = np.maximum(0.40 - max_nn_r[bad_idx], 0.0) * 10.0 + np.abs(z_sd[bad_idx])
        order = np.argsort(score)[::-1][:max_cap]
        bad_idx = bad_idx[order]
    return [raw_filt.ch_names[i] for i in bad_idx]


def interpolate_run_bads(raw_unfilt, bads):
    """Spherical-spline interpolate detected bad channels in place."""
    if not bads:
        return raw_unfilt
    raw_unfilt.info["bads"] = list(bads)
    raw_unfilt.interpolate_bads(reset_bads=True, mode="accurate", verbose=False)
    return raw_unfilt


def extract_lr_source_metrics(tcs, sfreq, labels_lr, prefix):
    """Compute hemisphere-balanced specparam metrics across 6 bilateral ROIs."""
    out = {}
    nperseg = min(int(2.0 * sfreq), tcs.shape[-1])

    def run_sub(mask):
        sub = tcs[mask]
        freqs, psds = welch(sub, fs=sfreq, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
        psd_mean = np.mean(psds, axis=0)
        res = {}
        for r_idx, rname in enumerate(ROI_ORDER):
            exp, pmu, pbe, r2 = fit_specparam(freqs, psd_mean[r_idx], (2.0, 30.0))
            res[f"{rname}_exp"] = exp
            res[f"{rname}_mu"] = pmu
            res[f"{rname}_beta"] = pbe
            res[f"{rname}_r2"] = r2
        return res

    resL = run_sub(labels_lr == 1)
    resR = run_sub(labels_lr == 2)
    for short, _ in ROI_PAIRS:
        for feat in ("exp", "mu", "beta", "r2"):
            contra = 0.5 * (resL[f"{short}_R_{feat}"] + resR[f"{short}_L_{feat}"])
            ipsi = 0.5 * (resL[f"{short}_L_{feat}"] + resR[f"{short}_R_{feat}"])
            out[f"{prefix}_{short}_Contra_{feat}"] = contra
            out[f"{prefix}_{short}_Ipsi_{feat}"] = ipsi
            if feat != "r2":
                out[f"{prefix}_{short}_Lat_{feat}"] = contra - ipsi
    return out


def fit_joint_iclabel(raws_interp, l_freq, h_freq):
    """Fit shared extended-Infomax ICA + ICLabel across concatenated interpolated runs."""
    raw_cat = mne.concatenate_raws([r.copy() for r in raws_interp])
    raw_cat.filter(l_freq, h_freq, fir_design="firwin")
    raw_cat.set_eeg_reference("average", projection=False)

    rank_dict = mne.compute_rank(raw_cat, tol=1e-6, tol_kind="relative")
    eeg_rank = int(rank_dict.get("eeg", len(raw_cat.ch_names) - 1))
    n_comp = int(min(30, max(10, eeg_rank - 1)))

    ica = ICA(
        n_components=n_comp,
        method="infomax",
        fit_params=dict(extended=True),
        random_state=42,
        max_iter=300,
    )
    ica.fit(raw_cat)
    ic_labels = label_components(raw_cat, ica, method="iclabel")
    labels = ic_labels["labels"]
    probs = ic_labels["y_pred_proba"]

    excl_all = [
        i for i, (lbl, p) in enumerate(zip(labels, probs))
        if lbl in ARTIFACT_CLASSES and float(p) >= ICLABEL_PROB_THRESH
    ]
    excl_eye = [
        i for i, (lbl, p) in enumerate(zip(labels, probs))
        if lbl == "eye blink" and float(p) >= ICLABEL_PROB_THRESH
    ]
    counts = {
        "n_ica_comp": n_comp,
        "n_excl_all": len(excl_all),
        "n_excl_eye": len(excl_eye),
        "n_excl_muscle": sum(
            1 for lbl, p in zip(labels, probs)
            if lbl == "muscle artifact" and float(p) >= ICLABEL_PROB_THRESH
        ),
        "n_excl_other_art": sum(
            1 for lbl, p in zip(labels, probs)
            if lbl in ("heart beat", "line noise", "channel noise")
            and float(p) >= ICLABEL_PROB_THRESH
        ),
    }
    return ica, excl_all, excl_eye, counts


def process_eegbci_subject(args):
    sub, W_roi, expected_chs = args
    mne.set_log_level("ERROR")
    warnings.filterwarnings("ignore")
    montage = mne.channels.make_standard_montage("standard_1005")
    sdir = os.path.join(EEGBCI_ROOT, sub)

    run_specs = [("ME", [3, 7, 11]), ("MI", [4, 8, 12]), ("R01", [1])]
    raws_by_cond = {"ME": [], "MI": [], "R01": []}
    bad_counts_task = []
    unique_bads_task = set()

    for cond, runs in run_specs:
        for r in runs:
            fp = os.path.join(sdir, f"{sub}R{r:02d}.edf")
            if not os.path.exists(fp):
                continue
            raw = mne.io.read_raw_edf(fp, preload=True)
            mne.datasets.eegbci.standardize(raw)
            raw.set_montage(montage, on_missing="ignore")
            if raw.info["sfreq"] != 160.0:
                raw.resample(160.0, npad="auto")
            assert tuple(raw.ch_names) == expected_chs, f"Channel mismatch in {sub}R{r:02d}"

            raw_det = raw.copy().filter(1.0, 45.0, fir_design="firwin")
            bads = detect_bad_channels(raw_det)
            if cond in ("ME", "MI"):
                bad_counts_task.append(len(bads))
                unique_bads_task.update(bads)
            raw = interpolate_run_bads(raw, bads)
            raws_by_cond[cond].append(raw)

    # Fit ONE shared extended-Infomax ICA across ME + MI task runs
    ica, excl_all, excl_eye, counts = fit_joint_iclabel(
        raws_by_cond["ME"] + raws_by_cond["MI"], l_freq=1.0, h_freq=75.0
    )

    row = {
        "subject": sub,
        "mean_bad_ch_per_run": float(np.mean(bad_counts_task)),
        "max_bad_ch_per_run": int(np.max(bad_counts_task)),
        "n_unique_bad_ch": len(unique_bads_task),
        **counts,
    }

    # Prepare 1-45 Hz CAR-referenced runs once, then apply ALL and EYE exclusions
    for tag, excl in [("all", excl_all), ("eye", excl_eye)]:
        for cond in ("ME", "MI"):
            cleaned_runs = []
            for r_raw in raws_by_cond[cond]:
                rc = r_raw.copy().filter(1.0, 45.0, fir_design="firwin")
                rc.set_eeg_reference("average", projection=False)
                if excl:
                    ica.apply(rc, exclude=excl)
                cleaned_runs.append(rc)
            raw_cond = mne.concatenate_raws(cleaned_runs)
            events, ev_id = mne.events_from_annotations(raw_cond)
            keep = {k: v for k, v in ev_id.items() if k in ("T0", "T1", "T2")}
            ep = mne.Epochs(
                raw_cond, events, keep, tmin=0.5, tmax=3.8, baseline=None, preload=True
            )
            tcs = np.einsum("rc,ect->ert", W_roi, ep.get_data())
            y = ep.events[:, 2]
            lbls = np.zeros(len(y), dtype=int)
            lbls[y == keep["T1"]] = 1
            lbls[y == keep["T2"]] = 2
            row.update(
                extract_lr_source_metrics(tcs, ep.info["sfreq"], lbls, f"{tag}_{cond}")
            )

            # T0 interleaved rest
            m_rest = y == keep["T0"]
            nperseg = min(int(2.0 * ep.info["sfreq"]), tcs.shape[-1])
            freqs, psds_r = welch(
                tcs[m_rest], fs=ep.info["sfreq"], nperseg=nperseg, noverlap=nperseg // 2, axis=-1
            )
            psd_r = np.mean(psds_r, axis=0)
            for short, _ in ROI_PAIRS:
                iL, iR = ROI_ORDER.index(f"{short}_L"), ROI_ORDER.index(f"{short}_R")
                eL, mL, _, _ = fit_specparam(freqs, psd_r[iL], (2.0, 30.0))
                eR, mR, _, _ = fit_specparam(freqs, psd_r[iR], (2.0, 30.0))
                row[f"{tag}_{cond}_Rest_{short}_exp"] = 0.5 * (eL + eR)
                row[f"{tag}_{cond}_Rest_{short}_mu"] = 0.5 * (mL + mR)

        # Standalone R01 eyes-open rest cleaned with same participant ICA
        r01 = raws_by_cond["R01"][0].copy().filter(1.0, 45.0, fir_design="firwin")
        r01.set_eeg_reference("average", projection=False)
        if excl:
            ica.apply(r01, exclude=excl)
        tcs_r01 = W_roi @ r01.get_data()
        sf = float(r01.info["sfreq"])
        nperseg = int(2.0 * sf)
        freqs, psd_r01 = welch(tcs_r01, fs=sf, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
        for short in ("M1", "S1"):
            iL, iR = ROI_ORDER.index(f"{short}_L"), ROI_ORDER.index(f"{short}_R")
            eL, mL, _, r2L = fit_specparam(freqs, psd_r01[iL], (2.0, 30.0))
            eR, mR, _, r2R = fit_specparam(freqs, psd_r01[iR], (2.0, 30.0))
            row[f"{tag}_R01_{short}_exp"] = 0.5 * (eL + eR)
            row[f"{tag}_R01_{short}_mu"] = 0.5 * (mL + mR)
            row[f"{tag}_R01_{short}_r2"] = 0.5 * (r2L + r2R)

    return row


def process_chang_subject(args):
    sub, W_roi, expected_chs = args
    mne.set_log_level("ERROR")
    warnings.filterwarnings("ignore")
    montage = mne.channels.make_standard_montage("standard_1005")
    sdir = os.path.join(CHANG_ROOT, sub)
    all_files = sorted(glob.glob(os.path.join(sdir, "*.set")))

    def pick(prefix, exclude=None):
        out = []
        for f in all_files:
            stem = os.path.basename(f)[len(sub) + 1 : -4]
            if stem.startswith(prefix) and (not exclude or exclude not in stem):
                out.append(f)
        return out

    cond_files = {
        "ME": (pick("ME"), ("1", "2")),
        "MI": (pick("MI", "Mirror"), ("1", "2")),
        "Aux_L": (pick("Aux_left"), ("1",)),
        "Aux_R": (pick("Aux_right"), ("2",)),
    }

    raws_by_key = {}
    bad_counts = []
    unique_bads = set()

    for key, (files, _) in cond_files.items():
        lst = []
        for f in files:
            raw = mne.io.read_raw_eeglab(f, preload=True)
            raw.set_montage(montage, on_missing="ignore")
            raw.resample(250.0, npad="auto")
            assert tuple(raw.ch_names) == expected_chs, f"Channel mismatch in {f}"
            raw_det = raw.copy().filter(1.0, 45.0, fir_design="firwin")
            bads = detect_bad_channels(raw_det)
            bad_counts.append(len(bads))
            unique_bads.update(bads)
            raw = interpolate_run_bads(raw, bads)
            lst.append(raw)
        raws_by_key[key] = lst

    # Shared extended-Infomax ICA across ME + MI + Aux runs
    ica, excl_all, excl_eye, counts = fit_joint_iclabel(
        raws_by_key["ME"] + raws_by_key["MI"] + raws_by_key["Aux_L"] + raws_by_key["Aux_R"],
        l_freq=1.0,
        h_freq=100.0,
    )

    row = {
        "subject": sub,
        "mean_bad_ch_per_run": float(np.mean(bad_counts)),
        "max_bad_ch_per_run": int(np.max(bad_counts)),
        "n_unique_bad_ch": len(unique_bads),
        **counts,
    }

    def cleaned_tcs(raw_list, codes, excl):
        eps = []
        for r_raw in raw_list:
            rc = r_raw.copy().filter(1.0, 45.0, fir_design="firwin")
            rc.set_eeg_reference("average", projection=False)
            if excl:
                ica.apply(rc, exclude=excl)
            events, ev_id = mne.events_from_annotations(rc)
            keep = {k: v for k, v in ev_id.items() if k in codes}
            if not keep:
                continue
            ep = mne.Epochs(rc, events, keep, tmin=0.5, tmax=3.8, baseline=None, preload=True)
            eps.append(ep)
        ep_all = mne.concatenate_epochs(eps)
        tcs = np.einsum("rc,ect->ert", W_roi, ep_all.get_data())
        inv_m = {v: int(k) for k, v in ep_all.event_id.items()}
        lbls = np.array([inv_m[c] for c in ep_all.events[:, 2]], dtype=int)
        return tcs, lbls, float(ep_all.info["sfreq"])

    for tag, excl in [("all", excl_all), ("eye", excl_eye)]:
        for cond in ("ME", "MI"):
            tcs, lbls, sf = cleaned_tcs(raws_by_key[cond], ("1", "2"), excl)
            row.update(extract_lr_source_metrics(tcs, sf, lbls, f"{tag}_{cond}"))

        tL, lL, sf = cleaned_tcs(raws_by_key["Aux_L"], ("1",), excl)
        tR, lR, _ = cleaned_tcs(raws_by_key["Aux_R"], ("2",), excl)
        row.update(
            extract_lr_source_metrics(
                np.concatenate([tL, tR], axis=0),
                sf,
                np.concatenate([lL, lR], axis=0),
                f"{tag}_Aux",
            )
        )

    return row


def _paired_summary(vals):
    v = np.asarray(vals, dtype=float)
    n = len(v)
    m = float(v.mean())
    sd = float(v.std(ddof=1))
    lo, hi = student_t.interval(0.95, df=n - 1, loc=m, scale=sd / np.sqrt(n))
    dz = m / sd
    tstat, pt = ttest_rel(v, np.zeros_like(v))
    _, pw = wilcoxon(v)
    return n, m, float(lo), float(hi), float(dz), float(tstat), float(pt), float(pw)


def _crossover(df, tag, roi):
    me_e = df[f"{tag}_ME_{roi}_Lat_exp"].to_numpy()
    mi_e = df[f"{tag}_MI_{roi}_Lat_exp"].to_numpy()
    me_m = -df[f"{tag}_ME_{roi}_Lat_mu"].to_numpy()
    mi_m = -df[f"{tag}_MI_{roi}_Lat_mu"].to_numpy()
    e_sd = np.concatenate([me_e, mi_e]).std(ddof=1)
    m_sd = np.concatenate([me_m, mi_m]).std(ddof=1)
    return (me_e - mi_e) / e_sd - (me_m - mi_m) / m_sd


def summarize_results(df_eb, df_ch):
    df_comb = pd.concat([df_eb, df_ch], ignore_index=True)

    print("\n================ AUTOMATED BAD-CHANNEL + ICA/ICLABEL QC SUMMARY ================")
    for name, df in [("EEGBCI", df_eb), ("Chang2025", df_ch), ("Combined", df_comb)]:
        print(
            f"  {name:9s} (n={len(df):3d}): "
            f"bad ch/run mean={df['mean_bad_ch_per_run'].mean():.2f} "
            f"(median={df['mean_bad_ch_per_run'].median():.2f}, max={df['max_bad_ch_per_run'].max()}); "
            f"ICs excl (ALL) mean={df['n_excl_all'].mean():.2f} "
            f"(eye={df['n_excl_eye'].mean():.2f}, muscle={df['n_excl_muscle'].mean():.2f}, "
            f"other={df['n_excl_other_art'].mean():.2f})"
        )

    for tag, desc in [
        ("all", "FULL ICLabel (eye+muscle+heart+line+ch >= 0.80) + Bad-Ch Interp"),
        ("eye", "OCULAR-ONLY ICLabel (eye >= 0.80) + Bad-Ch Interp"),
    ]:
        print(f"\n================ {desc} ================")
        print("--- 2x2 Task x Metric Crossover (9-test BH-FDR) ---")
        rows = []
        for roi in ("S1", "M1", "SMA"):
            for cname, df in [("Combined", df_comb), ("EEGBCI", df_eb), ("Chang2025", df_ch)]:
                rows.append((roi, cname, *_paired_summary(_crossover(df, tag, roi))))
        qvals = multipletests([r[8] for r in rows], method="fdr_bh")[1]
        for (roi, cname, n, m, lo, hi, dz, tstat, pt, pw), q in zip(rows, qvals):
            print(
                f"  {roi:3s} | {cname:9s} (n={n:3d}) | diff={m:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
                f"dz={dz:+.3f} | t={tstat:+.3f} | pt={pt:.3e} (q={q:.3e}) | pw={pw:.3e}"
            )

        print("--- Single-Metric ME-MI (6-ROI BH-FDR, Combined N=137) ---")
        for feat, flbl in [("exp", "1/f Lat (ME-MI)"), ("mu", "Mu Lat  (ME-MI)")]:
            srows = []
            for roi in ("S1", "M1", "SMA", "PMd", "PPC", "Occ"):
                v = df_comb[f"{tag}_ME_{roi}_Lat_{feat}"] - df_comb[f"{tag}_MI_{roi}_Lat_{feat}"]
                srows.append((roi, *_paired_summary(v)))
            sq = multipletests([r[7] for r in srows], method="fdr_bh")[1]
            for (roi, n, m, lo, hi, dz, tstat, pt, pw), q in zip(srows, sq):
                if roi in ("S1", "M1", "SMA"):
                    print(
                        f"  {roi:3s} {flbl} | diff={m:+.4f} [{lo:+.4f}, {hi:+.4f}] | "
                        f"dz={dz:+.3f} | t={tstat:+.3f} | pt={pt:.3e} (q={q:.3e}) | pw={pw:.3e}"
                    )

        print("--- EEGBCI Rest-to-Task M1 Mu & R01 Standalone Rest Correlation (n=109) ---")
        for cond in ("ME", "MI"):
            for hemi in ("Contra", "Ipsi"):
                diff = df_eb[f"{tag}_{cond}_M1_{hemi}_mu"] - df_eb[f"{tag}_{cond}_Rest_M1_mu"]
                _, m, lo, hi, dz, tstat, pt, _ = _paired_summary(diff)
                print(
                    f"  {cond} M1 {hemi:6s} - T0: {m:+.4f} [{lo:+.4f}, {hi:+.4f}] (dz={dz:+.3f}, pt={pt:.2e})"
                )
        r_r01, p_r01 = pearsonr(df_eb[f"{tag}_R01_M1_mu"], df_eb[f"{tag}_MI_M1_Lat_mu"])
        rho_r01, prho_r01 = spearmanr(df_eb[f"{tag}_R01_M1_mu"], df_eb[f"{tag}_MI_M1_Lat_mu"])
        r_e01, p_e01 = pearsonr(df_eb[f"{tag}_R01_M1_exp"], df_eb[f"{tag}_ME_M1_Lat_exp"])
        print(
            f"  R01 M1 mu vs MI M1 Lat_mu: r={r_r01:+.4f} (p={p_r01:.3e}), rho={rho_r01:+.4f} (p={prho_r01:.3e})"
        )
        print(f"  R01 M1 exp vs ME M1 Lat_exp: r={r_e01:+.4f} (p={p_e01:.4f})")

        print("--- Chang2025 Aux S1 1/f & M1 Mu Lateralization (n=28) ---")
        for roi, feat, lbl in [
            ("S1", "exp", "Aux S1 1/f Lat"),
            ("M1", "exp", "Aux M1 1/f Lat"),
            ("M1", "mu", "Aux M1 Mu  Lat"),
        ]:
            _, m, lo, hi, dz, tstat, pt, pw = _paired_summary(df_ch[f"{tag}_Aux_{roi}_Lat_{feat}"])
            print(
                f"  {lbl}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}] | dz={dz:+.3f} | t={tstat:+.3f} | pt={pt:.4f} | pw={pw:.4f}"
            )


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

    # Precompute shared eLORETA operators W_roi once per montage
    eb_ref = mne.io.read_raw_edf(os.path.join(EEGBCI_ROOT, "S001", "S001R03.edf"), preload=True)
    mne.datasets.eegbci.standardize(eb_ref)
    eb_ref.set_montage(montage, on_missing="ignore")
    eb_ref.set_eeg_reference("average", projection=True)
    W_eb = build_roi_operator(eb_ref.info, src, bem, trans, labels_sel)
    chs_eb = tuple(eb_ref.ch_names)

    ch_subs = sorted(
        d for d in os.listdir(CHANG_ROOT)
        if d.startswith("S") and os.path.isdir(os.path.join(CHANG_ROOT, d))
    )
    ch_ref_fp = sorted(glob.glob(os.path.join(CHANG_ROOT, ch_subs[0], "*ME*.set")))[0]
    ch_ref = mne.io.read_raw_eeglab(ch_ref_fp, preload=True)
    ch_ref.set_montage(montage, on_missing="ignore")
    ch_ref.set_eeg_reference("average", projection=True)
    W_ch = build_roi_operator(ch_ref.info, src, bem, trans, labels_sel)
    chs_ch = tuple(ch_ref.ch_names)
    print(f"Precomputed eLORETA W_roi (EEGBCI {W_eb.shape}, Chang2025 {W_ch.shape}) in {time.time()-t0:.1f}s", flush=True)

    n_workers = min(10, max(1, (os.cpu_count() or 4) // 2))
    print(f"Running automated bad-ch + ICA/ICLabel with {n_workers} parallel workers...", flush=True)

    # 1. EEGBCI (n = 109)
    eb_subs = sorted(d for d in os.listdir(EEGBCI_ROOT) if d.startswith("S"))
    t1 = time.time()
    eb_rows = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(process_eegbci_subject, (s, W_eb, chs_eb)): s for s in eb_subs}
        for idx, fut in enumerate(as_completed(futs), 1):
            eb_rows.append(fut.result())
            if idx % 20 == 0 or idx == len(eb_subs):
                print(f"  [EEGBCI ICA {idx:03d}/{len(eb_subs)}] elapsed={time.time()-t1:.1f}s", flush=True)
    df_eb = pd.DataFrame(eb_rows).sort_values("subject").reset_index(drop=True)
    df_eb.to_csv(OUT_EB, index=False)

    # 2. Chang2025 (n = 28)
    t2 = time.time()
    ch_rows = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(process_chang_subject, (s, W_ch, chs_ch)): s for s in ch_subs}
        for idx, fut in enumerate(as_completed(futs), 1):
            ch_rows.append(fut.result())
            if idx % 7 == 0 or idx == len(ch_subs):
                print(f"  [Chang2025 ICA {idx:02d}/{len(ch_subs)}] elapsed={time.time()-t2:.1f}s", flush=True)
    df_ch = pd.DataFrame(ch_rows).sort_values("subject").reset_index(drop=True)
    df_ch.to_csv(OUT_CH, index=False)

    summarize_results(df_eb, df_ch)
    print(f"\nCompleted all N={len(df_eb)+len(df_ch)} participants in {(time.time()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
