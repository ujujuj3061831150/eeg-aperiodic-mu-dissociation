"""
Phase 2.1: Full 6-Modality Spectral Parameterization on Chang2025 (N=28).
Compares: ME, MI, VR, Mirror (MT), Image (MG), Aux (SRG)
in Surface Laplacian (CSD) space using specparam (fixed [2,30] Hz + sensitivity [3,35] Hz).

Focuses on hemisphere-balanced Contralateral vs Ipsilateral asymmetry:
  Contra_exp = 0.5 * (L_Rhem_exp + R_Lhem_exp)
  Ipsi_exp   = 0.5 * (L_Lhem_exp + R_Rhem_exp)
so run-level drift between separate Left/Right runs in Mirror/Image/Aux cancels symmetrically
across C3/C4 and MotL/MotR.
Also computes parieto-occipital (PO) and temporal EMG-control (Temp) periodic & aperiodic shifts.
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

from paths_config import CHANG_ROOT, project_path

OUT_CSV = project_path("phase2_1_chang2025_6modal.csv")

CH_MOT_L = ["FC3", "C3", "CP3"]
CH_MOT_R = ["FC4", "C4", "CP4"]
CH_PO = ["PO3", "PO4", "POz", "O1", "O2"]
CH_TEMP = ["T7", "T8", "FT7", "FT8"]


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
    hf_m = (freqs >= 40.0) & (freqs <= 55.0)
    return {
        "exp": exp,
        "off": off,
        "r2": r2,
        "per_mu": float(np.mean(resid[mu_m])),
        "per_beta": float(np.mean(resid[be_m])),
        "hf_emg": float(np.mean(np.log10(np.maximum(psd[hf_m], 1e-30)))),
    }


def load_csd_epochs_for_files(files, keep_codes, montage):
    eps = []
    for f in sorted(files):
        raw = mne.io.read_raw_eeglab(f, preload=True)
        raw.set_montage(montage, on_missing="ignore")
        raw.set_eeg_reference("average", projection=False)
        raw.filter(1.0, 55.0, fir_design="firwin")
        raw.resample(250.0, npad="auto")
        events, ev_id = mne.events_from_annotations(raw)
        keep = {k: v for k, v in ev_id.items() if k in keep_codes}
        if not keep:
            continue
        ep = mne.Epochs(raw, events, keep, tmin=0.5, tmax=3.8, baseline=None, preload=True)
        eps.append(ep)
    ep_all = mne.concatenate_epochs(eps)
    ep_csd = mne.preprocessing.compute_current_source_density(ep_all)
    return ep_all, ep_csd


def extract_metrics_from_psd(freqs, psd_ch, ch_names, prefix):
    out = {}
    for rname, chs in [
        ("C3", ["C3"]),
        ("C4", ["C4"]),
        ("MotL", CH_MOT_L),
        ("MotR", CH_MOT_R),
        ("PO", CH_PO),
        ("Temp", CH_TEMP),
    ]:
        idxs = [ch_names.index(c) for c in chs if c in ch_names]
        p = np.mean(psd_ch[idxs], axis=0)
        res30 = fit_specparam(freqs, p, (2.0, 30.0))
        res35 = fit_specparam(freqs, p, (3.0, 35.0))
        for k, v in res30.items():
            out[f"{prefix}_{rname}_{k}"] = v
        out[f"{prefix}_{rname}_exp35"] = res35["exp"]
    return out


def compute_welch_mean(ep_csd, mask=None):
    data = ep_csd.get_data() if mask is None else ep_csd.get_data()[mask]
    sfreq = ep_csd.info["sfreq"]
    nperseg = min(int(2.0 * sfreq), data.shape[-1])
    freqs, psds = welch(data, fs=sfreq, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
    return freqs, np.mean(psds, axis=0)


def summarize_lr(row, prefix):
    for m in ("exp", "exp35", "per_mu", "per_beta", "hf_emg"):
        contra = 0.5 * (row[f"{prefix}_L_C4_{m}"] + row[f"{prefix}_R_C3_{m}"])
        ipsi = 0.5 * (row[f"{prefix}_L_C3_{m}"] + row[f"{prefix}_R_C4_{m}"])
        row[f"{prefix}_Contra_C34_{m}"] = contra
        row[f"{prefix}_Ipsi_C34_{m}"] = ipsi
        row[f"{prefix}_Lat_C34_{m}"] = contra - ipsi

        cm = 0.5 * (row[f"{prefix}_L_MotR_{m}"] + row[f"{prefix}_R_MotL_{m}"])
        im = 0.5 * (row[f"{prefix}_L_MotL_{m}"] + row[f"{prefix}_R_MotR_{m}"])
        row[f"{prefix}_Contra_Mot_{m}"] = cm
        row[f"{prefix}_Ipsi_Mot_{m}"] = im
        row[f"{prefix}_Lat_Mot_{m}"] = cm - im

        row[f"{prefix}_Task_PO_{m}"] = 0.5 * (row[f"{prefix}_L_PO_{m}"] + row[f"{prefix}_R_PO_{m}"])
        row[f"{prefix}_Task_Temp_{m}"] = 0.5 * (row[f"{prefix}_L_Temp_{m}"] + row[f"{prefix}_R_Temp_{m}"])


def run_subject(sub, montage):
    sdir = os.path.join(CHANG_ROOT, sub)
    all_files = sorted(glob.glob(os.path.join(sdir, "*.set")))

    def pick(prefix, exclude=None):
        out = []
        for f in all_files:
            stem = os.path.basename(f)[len(sub) + 1 : -4]
            if stem.startswith(prefix) and (not exclude or exclude not in stem):
                out.append(f)
        return out

    row = {"subject": sub}

    # 1. Mixed-run paradigms: ME, MI, VR
    for cond, files in [("ME", pick("ME")), ("MI", pick("MI", "Mirror")), ("VR", pick("VR"))]:
        ep_all, ep_csd = load_csd_epochs_for_files(files, ("1", "2"), montage)
        inv = {v: k for k, v in ep_all.event_id.items()}
        lbls = np.array([inv[c] for c in ep_csd.events[:, 2]])
        ch_names = ep_csd.ch_names
        for state, mask in [("L", lbls == "1"), ("R", lbls == "2")]:
            freqs, psd_ch = compute_welch_mean(ep_csd, mask)
            row.update(extract_metrics_from_psd(freqs, psd_ch, ch_names, f"{cond}_{state}"))
        summarize_lr(row, cond)

    # 2. Split-run paradigms: Mirror, Image, Aux
    for cond, pL, pR in [
        ("Mirror", "Mirror_left", "Mirror_right"),
        ("Image", "Image_left", "Image_right"),
        ("Aux", "Aux_left", "Aux_right"),
    ]:
        _, ep_csd_L = load_csd_epochs_for_files(pick(pL), ("1",), montage)
        _, ep_csd_R = load_csd_epochs_for_files(pick(pR), ("2",), montage)
        freqs, psd_L = compute_welch_mean(ep_csd_L)
        _, psd_R = compute_welch_mean(ep_csd_R)
        row.update(extract_metrics_from_psd(freqs, psd_L, ep_csd_L.ch_names, f"{cond}_L"))
        row.update(extract_metrics_from_psd(freqs, psd_R, ep_csd_R.ch_names, f"{cond}_R"))
        summarize_lr(row, cond)

    return row


def main():
    t0 = time.time()
    montage = mne.channels.make_standard_montage("standard_1005")
    subs = sorted(
        d for d in os.listdir(CHANG_ROOT)
        if d.startswith("S") and os.path.isdir(os.path.join(CHANG_ROOT, d))
    )
    print(f"Running Phase 2.1 (Chang2025 6 modalities, N={len(subs)})...")
    rows = []
    for i, s in enumerate(subs, 1):
        ts = time.time()
        r = run_subject(s, montage)
        rows.append(r)
        pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
        print(
            f"  [{i:02d}/{len(subs)}] {s} ({time.time()-ts:.1f}s) | "
            f"LatExp ME={r['ME_Lat_C34_exp']:+.3f} MI={r['MI_Lat_C34_exp']:+.3f} "
            f"VR={r['VR_Lat_C34_exp']:+.3f} Mir={r['Mirror_Lat_C34_exp']:+.3f} "
            f"Img={r['Image_Lat_C34_exp']:+.3f} Aux={r['Aux_Lat_C34_exp']:+.3f}"
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nCompleted in {(time.time()-t0)/60:.1f} min. Saved {OUT_CSV}\n")

    modals = ["MI", "Image", "VR", "Mirror", "Aux", "ME"]
    print("=== 6-Modality Hierarchy: Contralateral vs Ipsilateral Asymmetry (C3/C4 CSD) ===")
    for m in modals:
        le = df[f"{m}_Lat_C34_exp"].values
        lm = df[f"{m}_Lat_C34_per_mu"].values
        lb = df[f"{m}_Lat_C34_per_beta"].values
        _, pe = ttest_rel(df[f"{m}_Contra_C34_exp"], df[f"{m}_Ipsi_C34_exp"])
        _, pm = ttest_rel(df[f"{m}_Contra_C34_per_mu"], df[f"{m}_Ipsi_C34_per_mu"])
        _, pb = ttest_rel(df[f"{m}_Contra_C34_per_beta"], df[f"{m}_Ipsi_C34_per_beta"])
        print(
            f"  {m:6s} | 1/f Exp Lat={le.mean():+.4f} (p={pe:.2e}) | "
            f"Per Mu Lat={lm.mean():+.4f} (p={pm:.2e}) | "
            f"Per Beta Lat={lb.mean():+.4f} (p={pb:.2e})"
        )

    print("\n=== 6-Modality Global Motor vs Parieto-Occipital Levels (vs Pure MI) ===")
    for m in ["Image", "VR", "Mirror", "Aux", "ME"]:
        for feat, label in [
            ("Contra_Mot_exp", "Contra Mot 1/f Exp"),
            ("Contra_Mot_per_mu", "Contra Mot Per Mu"),
            ("Task_PO_exp", "PO 1/f Exp"),
            ("Task_PO_per_mu", "PO Per Mu"),
        ]:
            a = df[f"MI_{feat}"].values
            b = df[f"{m}_{feat}"].values
            t, pt = ttest_rel(b, a)
            _, pw = wilcoxon(b - a)
            print(f"  MI vs {m:6s} [{label:18s}]: {a.mean():+.4f} -> {b.mean():+.4f} (diff={(b-a).mean():+.4f}, p_t={pt:.2e}, p_w={pw:.2e})")


if __name__ == "__main__":
    main()
