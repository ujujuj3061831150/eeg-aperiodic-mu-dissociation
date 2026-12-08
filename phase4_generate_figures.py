"""
Phase 4: NeuroImage Publication-Grade Figures & Complete Statistical Summary
Double-column 7.4 in width, Arial/Helvetica typography hierarchy:
  - Panel labels: 11 pt bold
  - Titles: 9 pt bold
  - Axis labels: 8.5 pt
  - Tick labels: 7.5 pt
  - Spines: 0.8 pt (top/right removed, no grid)
  - Proper +/- (-> ±), minus (-> −), italic $1/f$, p >= 0.001 to 3 decimals
All curves, topographies, and fsaverage cortical maps are computed from REAL data:
  - Fig 1: Real N=109 grand-average contralateral CSD PSD + 2 mini 64-ch CSD topomaps,
           Raincloud 1/f & Mu plots, SEM ribbon Rest->Task, zebra-band forest plot
  - Fig 2: White-background fsaverage inflated cortical maps (6 DK ROIs: ME 1/f & MI Mu)
           above 6-ROI forest plots, Raincloud connectivity (grouped labels), OLS 95% CI
  - Fig 3: 6-modality Rainclouds with proprioceptive zone shading, SEM trajectory ribbons
           with Early/Late/Post bands and Post significance bracket
  - Fig 4: 2x2 grid with 95% OLS ribbons + thin top/right marginal KDEs (A, B) and
           independently scaled MI Mu (C) & ME 1/f (D) pre-cue state Rainclouds
"""

import os
import numpy as np
import pandas as pd
import nibabel as nib
import mne
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.colors import Normalize, LinearSegmentedColormap, to_rgb
from matplotlib.ticker import MaxNLocator
from matplotlib.cm import ScalarMappable
from scipy.stats import ttest_rel, wilcoxon, pearsonr, linregress, gaussian_kde, t as student_t
from statsmodels.stats.multitest import multipletests
from specparam import SpectralModel

from figure_exports import export_figure

from paths_config import FS_DIR, PROJECT_ROOT as DATA_DIR, project_path

FIG_DIR = project_path("figures")
PSD_CACHE = project_path("fig1_psd_topo_cache.npz")
os.makedirs(FIG_DIR, exist_ok=True)

# Unified NPG (Nature) Publication Palette
C_ME = "#E64B35"      # Coral Red
C_MI = "#3C5488"      # Slate Blue
C_AUX = "#00A087"     # Teal Green
C_OTHER = "#6F7880"  # Other intervention conditions
C_REST = "#5C6670"    # Neutral Slate Grey
C_BAND = "#F4F6FA"    # Subtle zebra/zone tint
C_ZERO = "#7A828E"    # Reference zero line

# Clean NPG custom colormaps for topomaps & pial cortex
CMAP_EFFECT = LinearSegmentedColormap.from_list("signed_effect", ["#624585", "#F7F7F7", "#A95827"])
CMAP_NPG_ME = LinearSegmentedColormap.from_list("npg_me_cortex", ["#F4F5F7", "#F2A598", C_ME])
CMAP_NPG_MI = LinearSegmentedColormap.from_list("npg_mi_cortex", [C_MI, "#93A6C4", "#F4F5F7"])


def apply_publication_polish():
    """Nature / eLife minimalist typography & low-ink charcoal spines."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#333333",
        "text.color": "#333333",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.titlesize": 8.5,
        "axes.titleweight": "normal",
        "axes.titlepad": 4.5,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 6.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def p_stars(p):
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def p_fdr_marker(p_raw, p_fdr):
    """Distinguish BH-FDR significance (*..****) from nominal uncorrected p < 0.05 (†)."""
    if p_fdr < 0.05:
        return p_stars(p_fdr)
    if p_raw < 0.05:
        return "†"
    return ""


def fmt_p(p, *, scientific_threshold=1e-3):
    if p < scientific_threshold:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10 ** exp)
        return rf"$p = {mant:.2f} \times 10^{{{exp}}}$"
    return rf"$p = {p:.3f}$"


def add_sig_bracket(ax, x1, x2, y, h, text, fontsize=6.8):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=0.6, c="#333333", clip_on=False)
    ax.text(0.5 * (x1 + x2), y + h * 1.15, text, ha="center", va="bottom",
            fontsize=fontsize, color="#333333", fontweight="normal")


def place_panel_labels(fig, axes_list, labels, dx=-0.010, dy=0.012, fontsize=11.0):
    """Place bold 11pt uppercase panel labels cleanly relative to each axis."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w, fig_h = fig.get_size_inches() * fig.dpi
    label_artists = []
    for ax, lbl in zip(axes_list, labels):
        tb = ax.get_tightbbox(renderer)
        pos = ax.get_position()
        x0 = max(0.004, tb.x0 / fig_w + dx)
        y1 = min(0.992, pos.y1 + dy)
        label_artists.append(fig.text(x0, y1, lbl, fontsize=fontsize, fontweight="bold",
                                      ha="left", va="bottom", color="#111111"))
    return label_artists


def align_panel_labels_grid(fig, axes_2d, labels=None, fontsize=11.0):
    """Align bold 11pt uppercase panel labels by column left edge and row top edge."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    arr = np.atleast_2d(axes_2d)
    nrows, ncols = arr.shape
    if labels is None:
        labels = [chr(ord("A") + i) for i in range(nrows * ncols)]

    fig_w, _ = fig.get_size_inches() * fig.dpi
    col_x = []
    for c in range(ncols):
        x0s = [arr[r, c].get_tightbbox(renderer).x0 / fig_w for r in range(nrows)]
        col_x.append(max(0.004, min(x0s) - 0.010))

    row_y = []
    for r in range(nrows):
        y1s = [arr[r, c].get_position().y1 for c in range(ncols)]
        row_y.append(min(0.990, max(y1s) + 0.014))

    idx = 0
    for r in range(nrows):
        for c in range(ncols):
            fig.text(col_x[c], row_y[r], labels[idx],
                     fontsize=fontsize, fontweight="bold", ha="left", va="bottom", color="#111111")
            idx += 1


def mean_t_ci(values):
    """Return the sample mean and half-width of a two-sided 95% t interval."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    radius = student_t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n)
    return values.mean(), radius


def pooled_contrast_note(ax, task_pairs):
    paired = np.concatenate([me - mi for me, mi in task_pairs])
    estimate, ci = mean_t_ci(paired)
    bounds = f"[{estimate - ci:+.3f}, {estimate + ci:+.3f}]"
    label = f"Pooled ME − MI: {estimate:+.3f} {bounds}"
    ax.text(0, -0.43, label, transform=ax.transAxes, ha="left",
            va="top", fontsize=6.8, color="#30363B")


def cortical_pair_distributions(ax, cohort, rois, feature, color, rng):
    """Keep participant-level paired effects visible under the cortical maps."""
    ax.axhline(0, color=C_ZERO, linestyle="--", lw=0.65, zorder=0)
    high = float("-inf")
    tests = []
    for x, roi in enumerate(rois):
        me = cohort[f"ME_{roi}_Lat_{feature}"].to_numpy()
        mi = cohort[f"MI_{roi}_Lat_{feature}"].to_numpy()
        differences = me - mi
        jitter = rng.uniform(-0.21, 0.21, len(differences))
        ax.scatter(x + jitter, differences, s=6.5, color=color, alpha=0.28,
                   linewidths=0, zorder=2)
        ax.scatter(x, np.median(differences), s=16, marker="D",
                   facecolors="white", edgecolors=color, linewidths=0.9, zorder=3)
        high = max(high, np.max(differences))
        tests.append(ttest_rel(me, mi).pvalue)

    bottom, top = ax.get_ylim()
    span = top - bottom
    p_fdr = multipletests(tests, method="fdr_bh")[1]
    for x, (p_raw, pf) in enumerate(zip(tests, p_fdr)):
        marker = p_fdr_marker(p_raw, pf)
        if marker:
            ax.text(x, high + 0.04 * span, marker, ha="center",
                    va="bottom", fontsize=6.5, color="#28323A")
    ax.set_ylim(bottom, max(top, high + 0.14 * span))
    ax.set_xlim(-0.48, len(rois) - 0.52)
    ax.set_xticks(np.arange(len(rois)), rois)


def split_violin_plot(ax, pairs_data, positions, labels, color_left=C_ME, color_right=C_MI,
                      label_left="ME", label_right="MI", violin_w=0.34, show_zero=True, show_iqr=True):
    """Plot paired half-densities with mean markers and optional quartiles."""
    for idx, (pos, (v_l, v_r)) in enumerate(zip(positions, pairs_data)):
        for side, vals, c, lbl in [(-1, v_l, color_left, label_left), (1, v_r, color_right, label_right)]:
            vals = np.asarray(vals, dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) >= 4 and np.std(vals) > 1e-9:
                kde = gaussian_kde(vals, bw_method="scott")
                y_grid = np.linspace(vals.min(), vals.max(), 140)
                dens = kde(y_grid)
                if dens.max() > 0:
                    dens = dens / dens.max() * violin_w
                    x_edge = pos + side * dens
                    ax.fill_betweenx(y_grid, pos, x_edge, facecolor=c, alpha=0.38,
                                     edgecolor="none", label=lbl if idx == 0 else None, zorder=2)
                    ax.plot(x_edge, y_grid, color=c, lw=0.85, alpha=0.90, zorder=2.5)

            m = np.mean(vals)
            xc = pos + side * 0.045
            if show_iqr:
                q25, q75 = np.percentile(vals, [25, 75])
                ax.plot([xc, xc], [q25, q75], color=c, lw=2.2, solid_capstyle="round", zorder=4)
            ax.scatter([xc], [m], s=18, marker="o" if side == -1 else "s",
                       color="white", edgecolors=c, linewidths=0.95, zorder=5)

    if show_zero:
        ax.axhline(0.0, color=C_ZERO, linestyle="--", lw=0.6, alpha=0.8, zorder=0)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_xlim(min(positions) - 0.56, max(positions) + 0.56)


def plot_paired_difference_density(ax, diff_vals, color, rng, xlabel, title):
    """Show participant-level high-minus-low differences with mean +/- 95% CI and p-value."""
    vals = np.asarray(diff_vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    ax.axvline(0.0, color="#333333", linestyle="--", lw=0.7, alpha=0.85, zorder=1)

    # Upper half-violin density
    xg = np.linspace(vals.min(), vals.max(), 160)
    dens = gaussian_kde(vals, bw_method="scott")(xg)
    dens = dens / max(dens.max(), 1e-12) * 0.50
    ax.fill_between(xg, 0.14, 0.14 + dens, facecolor=color, alpha=0.30, edgecolor="none", zorder=2)
    ax.plot(xg, 0.14 + dens, color=color, lw=0.9, zorder=2.5)

    # Mean +/- 95% t-CI strip cleanly seated between density and individual dots
    m_val, ci_rad = mean_t_ci(vals)
    ax.errorbar(m_val, 0.03, xerr=ci_rad, fmt="o", color=color, markersize=3.2,
                elinewidth=1.2, capsize=2.0, capthick=0.9, zorder=4)

    # Lower faint individual difference dots
    ys = rng.uniform(-0.27, -0.07, size=len(vals))
    ax.scatter(vals, ys, s=9.0, color=color, alpha=0.36, edgecolors="none", zorder=3)

    _, p_val = ttest_rel(vals, np.zeros_like(vals))
    tag = f"{fmt_p(p_val)} (n.s.)" if p_val >= 0.05 else fmt_p(p_val)
    ax.text(0.97, 0.94, tag, transform=ax.transAxes, ha="right", va="top",
            fontsize=6.6, color="#333333",
            bbox=dict(facecolor="white", alpha=0.78, edgecolor="none", pad=1.0), zorder=5)

    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.33, 0.72)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=8.4, fontweight="normal", color="#333333", pad=3.5)


def raincloud_plot(
    ax, data_list, positions, colors, labels, rng,
    show_zero=True, paired_lines=False, pair_indices=None,
    cloud_w=0.28, box_w=0.12, rain_offset=0.14, rain_jitter=0.07, dot_size=9.5
):
    """Raincloud Plot: left half-violin KDE + slim boxplot + white mean ± SEM diamond + right rain."""
    rain_xs = []
    for pos, vals, c, label in zip(positions, data_list, colors, labels):
        vals = np.asarray(vals, dtype=float)
        vals = vals[np.isfinite(vals)]

        if len(vals) >= 4 and np.std(vals) > 1e-9:
            kde = gaussian_kde(vals, bw_method="scott")
            y_grid = np.linspace(vals.min(), vals.max(), 120)
            dens = kde(y_grid)
            if dens.max() > 0:
                dens = dens / dens.max() * cloud_w
                x_base = pos - 0.06
                ax.fill_betweenx(y_grid, x_base - dens, x_base,
                                 facecolor=c, alpha=0.26, edgecolor="none", zorder=2)
                ax.plot(x_base - dens, y_grid, color=c, lw=0.85, alpha=0.85, zorder=2.5)

        bp = ax.boxplot(
            [vals], positions=[pos], widths=box_w, patch_artist=True, showfliers=False,
            medianprops=dict(color="#333333", linewidth=1.0),
            whiskerprops=dict(color="#555555", linewidth=0.6),
            capprops=dict(linewidth=0.0),
            boxprops=dict(linewidth=0.6, edgecolor=c),
            zorder=3.5,
        )
        bp["boxes"][0].set_facecolor(c)
        bp["boxes"][0].set_alpha(0.42)

        xs = pos + rain_offset + rng.uniform(-rain_jitter, rain_jitter, size=len(vals))
        rain_xs.append(xs)
        marker = {"ME": "o", "MI": "s", "Aux": "^", "Image": "D", "VR": "P", "Mirror": "X"}[label.split("\n")[0]]
        ax.scatter(xs, vals, s=dot_size, color=c, marker=marker, alpha=0.57,
                   edgecolors="white", linewidths=0.25, zorder=3)

    if paired_lines and pair_indices is not None:
        for i, j in pair_indices:
            n_p = min(len(data_list[i]), len(data_list[j]))
            for k in range(n_p):
                ax.plot([rain_xs[i][k], rain_xs[j][k]], [data_list[i][k], data_list[j][k]],
                        color="#8A94A6", alpha=0.12, lw=0.45, zorder=1)

    if show_zero:
        ax.axhline(0.0, color=C_ZERO, linestyle="--", linewidth=0.75, alpha=0.8, zorder=0)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_xlim(min(positions) - 0.52, max(positions) + 0.45)


def plot_ols_with_ci(ax, x, y, color, ls="-", lw=1.45, ci_alpha=0.16):
    """Plot OLS regression line with analytical 95% confidence ribbon."""
    sl, ic, _, _, _ = linregress(x, y)
    xs = np.linspace(x.min(), x.max(), 120)
    ys = ic + sl * xs
    n = len(x)
    resid = y - (ic + sl * x)
    s_err = np.sqrt(np.sum(resid ** 2) / max(1, n - 2))
    t_crit = student_t.ppf(0.975, max(1, n - 2))
    x_mean = np.mean(x)
    sxx = np.sum((x - x_mean) ** 2)
    ci = t_crit * s_err * np.sqrt(1.0 / n + (xs - x_mean) ** 2 / max(sxx, 1e-12))
    ax.fill_between(xs, ys - ci, ys + ci, color=color, alpha=ci_alpha, edgecolor="none", zorder=2)
    ax.plot(xs, ys, color=color, lw=lw, linestyle=ls, zorder=4)


def add_stat_badge(ax, x_frac, y_frac, text, ha="left", va="bottom", bold=False):
    """Borderless, unboxed minimalist statistical annotation directly on white canvas."""
    ax.text(
        x_frac, y_frac, text, transform=ax.transAxes, ha=ha, va=va,
        fontsize=6.9, fontweight="normal", color="#333333",
        zorder=6,
    )


def render_fsaverage_brain(ax, roi_values, cmap_obj, vmin, vmax, cbar_label, title=None):
    """
    Render a crisp, publication-grade white-background fsaverage left-hemisphere PIAL
    cortical map with realistic 3D sulcal/gyral shading, semi-transparent ROI coloring
    (alpha ~ 0.80), thin dark-grey ROI borders, outer leader-line labels, and a sleek colorbar.
    """
    coords, faces = nib.freesurfer.read_geometry(os.path.join(FS_DIR, "surf", "lh.pial"))
    sulc = nib.freesurfer.read_morph_data(os.path.join(FS_DIR, "surf", "lh.sulc"))
    labels_v, _, names_raw = nib.freesurfer.read_annot(os.path.join(FS_DIR, "label", "lh.aparc.annot"))
    names = [n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in names_raw]

    dk_map = {
        "postcentral": "S1",
        "precentral": "M1",
        "superiorfrontal": "SMA",
        "caudalmiddlefrontal": "PMd",
        "superiorparietal": "PPC",
        "lateraloccipital": "Occ",
    }

    # Standard right-handed LATERAL view of left hemisphere:
    # Anterior (+y) to the LEFT (-u), Posterior (-y) to the RIGHT (+u), Superior (+z) UP (+v), Lateral (-x) TOWARD CAMERA (+d).
    elev = np.deg2rad(12.0)
    azim = np.deg2rad(5.0)
    u0 = -coords[:, 1]
    v0 = coords[:, 2]
    d0 = -coords[:, 0]
    u1 = u0 * np.cos(azim) + d0 * np.sin(azim)
    d1 = -u0 * np.sin(azim) + d0 * np.cos(azim)
    v2 = v0 * np.cos(elev) - d1 * np.sin(elev)
    d2 = v0 * np.sin(elev) + d1 * np.cos(elev)

    pts = np.column_stack([u1, v2, d2])
    v_a = pts[faces[:, 0]]
    v_b = pts[faces[:, 1]]
    v_c = pts[faces[:, 2]]
    normals = np.cross(v_b - v_a, v_c - v_a)
    n_norm = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(n_norm, 1e-12)

    front = normals[:, 2] > 0.0
    faces_f = faces[front]
    normals_f = normals[front]
    depths_f = (v_a[front, 2] + v_b[front, 2] + v_c[front, 2]) / 3.0

    order = np.argsort(depths_f)
    faces_s = faces_f[order]
    normals_s = normals_f[order]

    # Realistic 3D pial shading: soft Lambertian lighting + gentle sulcal ambient occlusion
    light1 = np.array([-0.30, 0.42, 0.86])
    light1 /= np.linalg.norm(light1)
    light2 = np.array([0.35, -0.15, 0.92])
    light2 /= np.linalg.norm(light2)
    diff = 0.72 * np.clip(normals_s @ light1, 0.0, 1.0) + 0.28 * np.clip(normals_s @ light2, 0.0, 1.0)
    face_sulc = sulc[faces_s].mean(axis=1)
    # In FreeSurfer sulc, positive = deeper sulcus, negative = gyral crown
    ao = np.clip(0.88 - 0.16 * np.tanh(face_sulc * 1.1), 0.64, 1.0)
    shade = (0.36 + 0.64 * diff) * ao

    # Clean light-grey pial base cortex
    base_rgb = np.repeat((0.88 * shade)[:, None], 3, axis=1)
    face_rgba = np.ones((len(faces_s), 4), dtype=float)
    face_rgba[:, :3] = np.clip(base_rgb, 0.0, 1.0)

    # Map real ROI values onto Desikan-Killiany parcels with alpha ~ 0.80 overlay + thin ROI borders
    cmap = plt.get_cmap(cmap_obj) if isinstance(cmap_obj, str) else cmap_obj
    norm = Normalize(vmin=vmin, vmax=vmax)
    face_lbl = labels_v[faces_s[:, 0]]
    roi_alpha = 0.80

    roi_centers = {}
    border_segments = []

    for dk_name, short_name in dk_map.items():
        if dk_name not in names or short_name not in roi_values:
            continue
        lid = names.index(dk_name)
        mask = face_lbl == lid
        if not np.any(mask):
            continue
        rgb = np.array(cmap(norm(roi_values[short_name]))[:3])
        # Semi-transparent blend preserving realistic pial 3D shading underneath
        roi_shaded = np.clip(rgb[None, :] * (0.28 + 0.76 * shade[mask, None]), 0.0, 1.0)
        face_rgba[mask, :3] = roi_alpha * roi_shaded + (1.0 - roi_alpha) * base_rgb[mask]

        # Compute crisp ROI centroid from the most lateral/visible front-facing vertices
        v_ids = np.unique(faces_s[mask])
        d_vis = d2[v_ids]
        top_v = v_ids[d_vis >= np.percentile(d_vis, 55)]
        roi_centers[short_name] = (float(np.median(u1[top_v])), float(np.median(v2[top_v])))

        # Extract thin boundary edges of this parcel on front-facing mesh
        roi_faces = faces_s[mask]
        e01 = np.sort(roi_faces[:, [0, 1]], axis=1)
        e12 = np.sort(roi_faces[:, [1, 2]], axis=1)
        e20 = np.sort(roi_faces[:, [2, 0]], axis=1)
        all_edges = np.vstack([e01, e12, e20])
        # Count occurrences via structured view: boundary edges appear exactly once inside the parcel
        edge_keys = all_edges[:, 0].astype(np.int64) * 1000000 + all_edges[:, 1].astype(np.int64)
        uniq_k, idx_u, counts = np.unique(edge_keys, return_index=True, return_counts=True)
        b_edges = all_edges[idx_u[counts == 1]]
        if len(b_edges) > 0:
            segs = np.stack([pts[b_edges[:, 0], :2], pts[b_edges[:, 1], :2]], axis=1)
            border_segments.append(segs)

    verts_2d = np.stack([pts[faces_s[:, 0], :2], pts[faces_s[:, 1], :2], pts[faces_s[:, 2], :2]], axis=1)
    pc = PolyCollection(verts_2d, facecolors=face_rgba, edgecolors="none", antialiased=False, rasterized=True)
    ax.add_collection(pc)

    if border_segments:
        all_segs = np.concatenate(border_segments, axis=0)
        lc = LineCollection(all_segs, colors="#3A4048", linewidths=0.45, alpha=0.65, zorder=5, rasterized=True)
        ax.add_collection(lc)

    umin, umax = float(u1.min()), float(u1.max())
    vmin_y, vmax_y = float(v2.min()), float(v2.max())
    ax.set_xlim(umin - 26.0, umax + 26.0)
    ax.set_ylim(vmin_y - 12.0, vmax_y + 32.0)
    ax.set_aspect("equal")
    ax.set_facecolor("white")
    ax.axis("off")

    # Outer whitespace bold labels + thin dark-grey leader lines (ZERO white sticker boxes)
    # Lateral LH: Anterior = left (umin), Posterior = right (umax), Superior = top (vmax_y)
    outer_targets = {
        "SMA": (umin + 0.16 * (umax - umin), vmax_y + 13.0, "right", "bottom"),
        "M1":  (umin + 0.44 * (umax - umin), vmax_y + 15.0, "center", "bottom"),
        "S1":  (umin + 0.64 * (umax - umin), vmax_y + 15.0, "center", "bottom"),
        "PPC": (umax + 8.0,                  vmax_y + 6.0,  "left", "bottom"),
        "PMd": (umin - 9.0,                  vmin_y + 0.64 * (vmax_y - vmin_y), "right", "center"),
        "Occ": (umax + 9.0,                  vmin_y + 0.28 * (vmax_y - vmin_y), "left", "center"),
    }
    for sname, (cx, cy) in roi_centers.items():
        if sname not in outer_targets:
            continue
        tx, ty, ha, va = outer_targets[sname]
        ax.scatter([cx], [cy], s=4.5, color="#4A525A", edgecolors="white", linewidths=0.3, zorder=9)
        ax.annotate(
            sname,
            xy=(cx, cy), xytext=(tx, ty),
            ha=ha, va=va,
            fontsize=6.8, fontweight="normal", color="#333333",
            arrowprops=dict(arrowstyle="-", color="#5C646E", lw=0.55, shrinkA=1.5, shrinkB=1.5),
            zorder=10,
        )

    if title:
        ax.set_title(title, fontsize=8.4, fontweight="normal", color="#333333", pad=4.0)

    # Borderless sleek horizontal colorbar tucked beneath brain with explicit terminal ticks
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cax = ax.inset_axes([0.22, -0.05, 0.56, 0.048])
    cb = plt.colorbar(sm, cax=cax, orientation="horizontal")
    mid_v = 0.5 * (vmin + vmax)
    cb.set_ticks([vmin, mid_v, vmax])
    cb.set_ticklabels([f"{vmin:.2f}".replace("-", "−"), f"{mid_v:.2f}".replace("-", "−"), f"{vmax:.2f}".replace("-", "−")])
    cb.ax.tick_params(labelsize=6.4, length=2.0, width=0.5, pad=1.5, color="#333333", labelcolor="#333333")
    cb.outline.set_visible(False)
    cb.set_label(cbar_label, fontsize=6.8, labelpad=1.5, color="#333333")


def load_all():
    eb1 = pd.read_csv(os.path.join(DATA_DIR, "pilot_option1_eegbci.csv"))
    ch1 = pd.read_csv(os.path.join(DATA_DIR, "pilot_option1_chang2025.csv"))
    ch21 = pd.read_csv(os.path.join(DATA_DIR, "phase2_1_chang2025_6modal.csv"))
    eb2 = pd.read_csv(os.path.join(DATA_DIR, "phase2_2_source_eegbci.csv"))
    ch2 = pd.read_csv(os.path.join(DATA_DIR, "phase2_2_source_chang2025.csv"))
    eb3 = pd.read_csv(os.path.join(DATA_DIR, "phase3_eegbci_closure.csv"))
    ch3 = pd.read_csv(os.path.join(DATA_DIR, "phase3_chang2025_closure.csv"))
    return eb1, ch1, ch21, eb2, ch2, eb3, ch3


def plot_dorsal_m1_suppression(ax, cohort):
    """Compare group mean M1 changes on a shared dorsal-template shading scale."""
    ax.set_axis_off()
    ax.text(0.5, 1.035, "Relative Ipsilateral Mu Sparing in MI", ha="center", va="bottom",
            transform=ax.transAxes, fontsize=8.5)

    # Orthographic superior view with anterior up. Use the same anatomical
    # template on both conditions and keep all non-M1 parcels neutral.
    surface = []
    for hemi in ("lh", "rh"):
        coords, faces = nib.freesurfer.read_geometry(os.path.join(FS_DIR, "surf", f"{hemi}.pial"))
        sulc = nib.freesurfer.read_morph_data(os.path.join(FS_DIR, "surf", f"{hemi}.sulc"))
        labels, _, names = nib.freesurfer.read_annot(os.path.join(FS_DIR, "label", f"{hemi}.aparc.annot"))
        triangles = coords[faces]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        visible = np.flatnonzero(normals[:, 2] > 0)
        order = visible[np.argsort(triangles[visible, :, 2].mean(axis=1))]
        facing = normals[order, 2] / np.linalg.norm(normals[order], axis=1)
        sulcal_depth = np.tanh(sulc[faces[order]].mean(axis=1))
        gray = 0.77 + 0.16 * facing - 0.055 * sulcal_depth
        gray_rgb = np.repeat(gray[:, None], 3, axis=1)
        is_m1 = (labels[faces[order]] == names.index(b"precentral")).sum(axis=1) >= 2
        surface.append((triangles[order, :, :2], gray_rgb, is_m1))

    ink = np.array(to_rgb("#384B65"))
    shading = Normalize(vmin=0.0, vmax=0.10, clip=True)
    for condition, color, left in (("ME", C_ME, 0.01), ("MI", C_MI, 0.51)):
        baseline = cohort[f"{condition}_Rest_M1_mu"]
        means = [mean_t_ci(cohort[f"{condition}_M1_{side}_mu"] - baseline)[0]
                 for side in ("Contra", "Ipsi")]
        brain = ax.inset_axes([left, 0.205, 0.48, 0.65])
        brain.set_axis_off()
        brain.set_aspect("equal", adjustable="box")
        brain.set_xlim(-73, 73)
        brain.set_ylim(-111, 78)

        for (xy, gray, is_m1), mean in zip(surface, means):
            rgb = gray.copy()
            alpha = shading(-mean)
            rgb[is_m1] = (1 - alpha) * gray[is_m1] + alpha * ink
            brain.add_collection(PolyCollection(
                xy, facecolors=rgb, edgecolors="none", antialiased=False, rasterized=True,
            ))

        ax.text(left + 0.24, 0.91, condition, color=color, fontsize=8.0,
                ha="center", va="center", transform=ax.transAxes)
        for offset, side, mean in zip((0.12, 0.36), ("Contra", "Ipsi"), means):
            ax.text(left + offset, 0.145, side, fontsize=6.5, color=C_REST,
                    ha="center", va="center", transform=ax.transAxes)
            ax.text(left + offset, 0.057, f"{mean:.3f}".replace("-", "−"),
                    fontsize=7.7, ha="center", va="center", transform=ax.transAxes)


def make_fig1(eb1, ch1, eb2, ch2):
    rng = np.random.default_rng(5)
    fig = plt.figure(figsize=(7.4, 7.90))

    # =========================================================================
    # Panel A (Top Full-Width): Real N=109 Grand-Average Contralateral CSD PSD
    #                           + 2 Mini 64-ch CSD Topomaps (ME Δ1/f & MI ΔMu)
    # =========================================================================
    ax_a = fig.add_axes([0.105, 0.785, 0.870, 0.188])
    cache = np.load(PSD_CACHE, allow_pickle=True)
    freqs = cache["freqs"]
    ch_names = list(cache["ch_names"])
    f_mask = (freqs >= 2.0) & (freqs <= 30.0)
    f_sub = freqs[f_mask]

    log_me = np.log10(np.maximum(cache["me_psd_contra"][:, f_mask], 1e-30))
    log_mi = np.log10(np.maximum(cache["mi_psd_contra"][:, f_mask], 1e-30))
    me_m, me_se = log_me.mean(axis=0), log_me.std(axis=0, ddof=1) / np.sqrt(len(log_me))
    mi_m, mi_se = log_mi.mean(axis=0), log_mi.std(axis=0, ddof=1) / np.sqrt(len(log_mi))

    # Fit specparam to geometric-mean PSD (10 ** mean_log) for true group aperiodic lines
    fm_me = SpectralModel(peak_width_limits=[1.0, 8.0], max_n_peaks=5, min_peak_height=0.05, aperiodic_mode="fixed", verbose=False)
    fm_me.fit(f_sub, 10.0 ** me_m, [2.0, 30.0])
    ap_me = fm_me.get_params("aperiodic", "offset") - fm_me.get_params("aperiodic", "exponent") * np.log10(f_sub)

    fm_mi = SpectralModel(peak_width_limits=[1.0, 8.0], max_n_peaks=5, min_peak_height=0.05, aperiodic_mode="fixed", verbose=False)
    fm_mi.fit(f_sub, 10.0 ** mi_m, [2.0, 30.0])
    ap_mi = fm_mi.get_params("aperiodic", "offset") - fm_mi.get_params("aperiodic", "exponent") * np.log10(f_sub)

    ax_a.axvspan(8.0, 13.0, color="#EAEFF6", zorder=0)
    ax_a.text(10.5, 0.94, "Mu (8–13 Hz)", transform=ax_a.get_xaxis_transform(),
              ha="center", va="top", fontsize=6.6, color="#5C6670", style="italic")

    ax_a.fill_between(f_sub, me_m - me_se, me_m + me_se, color=C_ME, alpha=0.18, edgecolor="none", zorder=2)
    ax_a.fill_between(f_sub, mi_m - mi_se, mi_m + mi_se, color=C_MI, alpha=0.18, edgecolor="none", zorder=2)
    ax_a.plot(f_sub, me_m, color=C_ME, lw=1.55, label=rf"ME PSD (group $\chi = {fm_me.get_params('aperiodic', 'exponent'):.2f}$)", zorder=4)
    ax_a.plot(f_sub, mi_m, color=C_MI, lw=1.55, ls="--", label=rf"MI PSD (group $\chi = {fm_mi.get_params('aperiodic', 'exponent'):.2f}$)", zorder=4)
    ax_a.plot(f_sub, ap_me, color=C_ME, lw=1.0, ls=":", alpha=0.85, label=r"ME aperiodic $1/f$ fit", zorder=3)
    ax_a.plot(f_sub, ap_mi, color=C_MI, lw=1.0, ls=":", alpha=0.85, label=r"MI aperiodic $1/f$ fit", zorder=3)

    ax_a.set_xlim(2.0, 30.0)
    ymin_psd = min((me_m - me_se).min(), (mi_m - mi_se).min())
    ymax_psd = max((me_m + me_se).max(), (mi_m + mi_se).max())
    ax_a.set_ylim(ymin_psd - 0.24, ymax_psd + 0.36)
    ax_a.set_xlabel("Frequency (Hz)", labelpad=0)
    ax_a.set_ylabel(r"Contralateral CSD PSD" + "\n" + r"($\log_{10}\ \mathrm{V}^2/\mathrm{m}^4/\mathrm{Hz}$)")
    ax_a.legend(loc="lower left", frameon=False, fontsize=6.3, ncol=2)

    # Two inset 64-ch CSD topographies in upper-right open area (Left hemisphere = Contralateral)
    info = mne.create_info(ch_names=ch_names, sfreq=160.0, ch_types="eeg")
    info.set_montage("standard_1005", on_missing="ignore")

    topo_exp = cache["me_topo_exp_shift"]
    topo_mu = cache["mi_topo_mu_shift"]
    v_exp = max(0.10, float(np.nanpercentile(np.abs(topo_exp), 96)))
    v_mu = max(0.06, float(np.nanpercentile(np.abs(topo_mu), 96)))

    ax_t1 = ax_a.inset_axes([0.545, 0.50, 0.17, 0.44])
    _, cn1 = mne.viz.plot_topomap(topo_exp, info, axes=ax_t1, show=False, cmap=CMAP_EFFECT,
                                  vlim=(-v_exp, v_exp), contours=4, sensors=False, outlines="head", sphere=None)
    if cn1 is not None:
        for col in (cn1.collections if hasattr(cn1, "collections") else [cn1]):
            col.set_linewidth(0.45)
            col.set_alpha(0.50)
    ax_t1.set_title(r"ME $\Delta 1/f$", fontsize=7.0, fontweight="normal", color="#333333", pad=1.8)
    sm1 = ScalarMappable(cmap=CMAP_EFFECT, norm=Normalize(vmin=-v_exp, vmax=v_exp))
    sm1.set_array([])
    cax_t1 = ax_a.inset_axes([0.55, 0.432, 0.16, 0.035])
    cb_t1 = plt.colorbar(sm1, cax=cax_t1, orientation="horizontal")
    cb_t1.outline.set_visible(False)
    cb_t1.set_ticks([-v_exp, 0.0, v_exp])
    cb_t1.set_ticklabels([f"−{v_exp:.2f}", "0", f"+{v_exp:.2f}"])
    cb_t1.ax.tick_params(labelsize=7.1, length=1.6, width=0.5, pad=1.0, color="#333333", labelcolor="#333333")

    ax_t2 = ax_a.inset_axes([0.805, 0.50, 0.17, 0.44])
    _, cn2 = mne.viz.plot_topomap(topo_mu, info, axes=ax_t2, show=False, cmap=CMAP_EFFECT,
                                  vlim=(-v_mu, v_mu), contours=4, sensors=False, outlines="head", sphere=None)
    if cn2 is not None:
        for col in (cn2.collections if hasattr(cn2, "collections") else [cn2]):
            col.set_linewidth(0.45)
            col.set_alpha(0.50)
    ax_t2.set_title(r"MI $\Delta$Mu", fontsize=7.0, fontweight="normal", color="#333333", pad=1.8)
    sm2 = ScalarMappable(cmap=CMAP_EFFECT, norm=Normalize(vmin=-v_mu, vmax=v_mu))
    sm2.set_array([])
    cax_t2 = ax_a.inset_axes([0.81, 0.432, 0.16, 0.035])
    cb_t2 = plt.colorbar(sm2, cax=cax_t2, orientation="horizontal")
    cb_t2.outline.set_visible(False)
    cb_t2.set_ticks([-v_mu, 0.0, v_mu])
    cb_t2.set_ticklabels([f"−{v_mu:.2f}", "0", f"+{v_mu:.2f}"])
    cb_t2.ax.tick_params(labelsize=7.1, length=1.6, width=0.5, pad=1.0, color="#333333", labelcolor="#333333")

    # =========================================================================
    # Panel B: Sensor CSD 1/f Lateralization (Nature Split Violin)
    # =========================================================================
    ax_b = fig.add_axes([0.105, 0.558, 0.382, 0.160])
    pairs_b = [
        (eb1["ME_Lat_Mot_exp"].values, eb1["MI_Lat_Mot_exp"].values),
        (ch1["ME_Lat_Mot_exp"].values, ch1["MI_Lat_Mot_exp"].values),
    ]
    split_violin_plot(ax_b, pairs_b, [0.0, 1.25], [r"EEGBCI" + "\n" + r"($n$ = 109)", r"Chang2025" + "\n" + r"($n$ = 28)"])
    _, p_eb = ttest_rel(eb1["ME_Lat_Mot_exp"], eb1["MI_Lat_Mot_exp"])
    _, p_ch = ttest_rel(ch1["ME_Lat_Mot_exp"], ch1["MI_Lat_Mot_exp"])
    ymax = max(max(p[0].max(), p[1].max()) for p in pairs_b)
    ymin = min(min(p[0].min(), p[1].min()) for p in pairs_b)
    add_sig_bracket(ax_b, -0.22, 0.22, ymax + 0.03, 0.022, fmt_p(p_eb), fontsize=7.0)
    add_sig_bracket(ax_b, 1.03, 1.47, ymax + 0.03, 0.022, fmt_p(p_ch), fontsize=7.0)
    ax_b.set_ylim(ymin - 0.14, ymax + 0.16)
    ax_b.set_ylabel(r"$1/f$ Exponent Lat." + "\n" + r"(Contra $-$ Ipsi; $\uparrow$ steeper)")
    ax_b.legend(loc="lower right", frameon=False, fontsize=6.4, ncol=2)
    pooled_contrast_note(ax_b, pairs_b)

    # =========================================================================
    # Panel C: Sensor CSD Periodic Mu Lateralization (Nature Split Violin)
    # =========================================================================
    ax_c = fig.add_axes([0.592, 0.558, 0.383, 0.160])
    pairs_c_fig1 = [
        (eb1["ME_Lat_Mot_per_mu"].values, eb1["MI_Lat_Mot_per_mu"].values),
        (ch1["ME_Lat_Mot_per_mu"].values, ch1["MI_Lat_Mot_per_mu"].values),
    ]
    split_violin_plot(ax_c, pairs_c_fig1, [0.0, 1.25], [r"EEGBCI" + "\n" + r"($n$ = 109)", r"Chang2025" + "\n" + r"($n$ = 28)"])
    _, pm_eb = ttest_rel(eb1["ME_Lat_Mot_per_mu"], eb1["MI_Lat_Mot_per_mu"])
    _, pm_ch = ttest_rel(ch1["ME_Lat_Mot_per_mu"], ch1["MI_Lat_Mot_per_mu"])
    ymax_b = max(max(p[0].max(), p[1].max()) for p in pairs_c_fig1)
    ymin_b = min(min(p[0].min(), p[1].min()) for p in pairs_c_fig1)
    add_sig_bracket(ax_c, -0.22, 0.22, ymax_b + 0.018, 0.014, fmt_p(pm_eb), fontsize=7.0)
    add_sig_bracket(ax_c, 1.03, 1.47, ymax_b + 0.018, 0.014, fmt_p(pm_ch), fontsize=7.0)
    ax_c.set_ylim(ymin_b - 0.03, ymax_b + 0.105)
    ax_c.set_ylabel("Periodic Mu Lat.\n" + r"(Contra $-$ Ipsi; $\downarrow$ stronger)")
    pooled_contrast_note(ax_c, pairs_c_fig1)

    # =========================================================================
    # Panel D: Dual-Cohort 2 x 2 Task x Metric Interaction (S1 | M1, Table 1 scale)
    # =========================================================================
    ax_d_s1 = fig.add_axes([0.105, 0.308, 0.382, 0.132])
    ax_d_m1 = fig.add_axes([0.592, 0.308, 0.383, 0.132], sharey=ax_d_s1)
    for ax_sub, roi, ttl in [(ax_d_s1, "S1", "S1 Crossover (2 × 2)"), (ax_d_m1, "M1", "M1 Crossover (2 × 2)")]:
        ax_sub.axhline(0.0, color=C_ZERO, linestyle="--", lw=0.70, zorder=0)
        for xi, (cname, cdf, mk) in enumerate([("EEGBCI", eb2, "o"), ("Chang2025", ch2, "D")]):
            me_e, mi_e = cdf[f"ME_{roi}_Lat_exp"].to_numpy(), cdf[f"MI_{roi}_Lat_exp"].to_numpy()
            me_m, mi_m = -cdf[f"ME_{roi}_Lat_mu"].to_numpy(), -cdf[f"MI_{roi}_Lat_mu"].to_numpy()
            e_sd = np.concatenate([me_e, mi_e]).std(ddof=1)
            m_sd = np.concatenate([me_m, mi_m]).std(ddof=1)
            z_int = (me_e - mi_e) / e_sd - (me_m - mi_m) / m_sd
            jx = xi - 0.15 + rng.uniform(-0.10, 0.10, size=len(z_int))
            ax_sub.scatter(jx, z_int, s=7.0, marker=mk, color="#5C6B7C", alpha=0.25,
                           linewidths=0, zorder=2)
            m_val, ci_rad = mean_t_ci(z_int)
            ax_sub.errorbar(xi + 0.14, m_val, yerr=ci_rad, fmt=mk, color="#1E242B",
                            markersize=4.0, elinewidth=1.45, capsize=2.8, capthick=1.0, zorder=5)
            _, p_val = ttest_rel((me_e - mi_e) / e_sd, (me_m - mi_m) / m_sd)
            ax_sub.text(xi, 8.35, fmt_p(p_val, scientific_threshold=0.01), ha="center", va="top",
                        fontsize=6.6, color="#333333",
                        bbox=dict(facecolor="white", alpha=0.78, edgecolor="none", pad=0.6), zorder=6)
        ax_sub.set_xticks([0, 1])
        ax_sub.set_xticklabels([r"EEGBCI" + "\n" + r"($n$ = 109)", r"Chang2025" + "\n" + r"($n$ = 28)"])
        ax_sub.set_xlim(-0.48, 1.48)
        ax_sub.set_ylim(-4.6, 8.9)
        ax_sub.set_yticks([-4, 0, 4, 8])
        ax_sub.set_title(ttl, fontsize=8.2, pad=3.0)
    ax_d_s1.set_ylabel("Interaction ($z$)\n" + r"($\Delta 1/f - \Delta(-\mu)$)")
    plt.setp(ax_d_m1.get_yticklabels(), visible=False)

    # =========================================================================
    # Panel E: M1 task-minus-rest changes on bilateral cortical templates.
    # =========================================================================
    ax_e = fig.add_axes([0.105, 0.048, 0.382, 0.194])
    plot_dorsal_m1_suppression(ax_e, eb2)

    # =========================================================================
    # Panel F: paired ME and MI changes for each participant (row-wise scales).
    # =========================================================================
    ax_f = fig.add_axes([0.592, 0.048, 0.383, 0.194])
    ax_f.set_axis_off()
    ax_f.text(0.5, 1.035, r"Contralateral $1/f$ and EMG Control", ha="center",
              va="bottom", transform=ax_f.transAxes, fontsize=8.5)
    pairs = [(roi,
              eb2[f"ME_{roi}_Contra_exp"] - eb2[f"ME_Rest_{roi}_exp"],
              eb2[f"MI_{roi}_Contra_exp"] - eb2[f"MI_Rest_{roi}_exp"])
             for roi in ("S1", "M1", "SMA")]
    pairs.append(("Temporal EMG",
                  eb1["ME_Task_Temp_exp"] - eb1["ME_Rest_Temp_exp"],
                  eb1["MI_Task_Temp_exp"] - eb1["MI_Rest_Temp_exp"]))
    row_cfg = [
        (0.61, (-0.75, 0.75), [-0.5, 0, 0.5]),
        (0.05, (-1.40, 1.40), [-1, 0, 1]),
    ]
    for index, (roi, me, mi) in enumerate(pairs):
        row, column = divmod(index, 2)
        y_in, bounds, ticks = row_cfg[row]
        sub = ax_f.inset_axes([0.15 + 0.45 * column, y_in, 0.37, 0.33])
        sub.set(xlim=bounds, ylim=bounds, xticks=ticks, yticks=ticks)
        sub.set_title(roi, fontsize=6.9, pad=2.0)
        sub.tick_params(labelsize=5.9, pad=1.2, length=1.6,
                        labelbottom=True, labelleft=column == 0)
        sub.axhline(0, lw=0.45, color="#C4CAD1", zorder=0)
        sub.axvline(0, lw=0.45, color="#C4CAD1", zorder=0)
        sub.plot(bounds, bounds, ls="--", color="#969FAA", lw=0.65, zorder=1)
        sub.scatter(me, mi, s=7.0, color="#4C607B", alpha=0.32, linewidths=0, zorder=2)
        sub.scatter([float(np.mean(me))], [float(np.mean(mi))], s=22, color=C_ME,
                    edgecolors="white", linewidths=0.65, zorder=5)

    ax_f.text(0.56, -0.092, r"ME $Δ$ exponent", ha="center", va="top",
              color=C_ME, fontsize=7.0, transform=ax_f.transAxes)
    ax_f.text(-0.072, 0.50, r"MI $Δ$ exponent", ha="center", va="center",
              color=C_MI, fontsize=7.0, rotation=90, transform=ax_f.transAxes)

    _, label_b, label_c, label_d, label_e, label_f = place_panel_labels(
        fig, [ax_a, ax_b, ax_c, ax_d_s1, ax_e, ax_f], ["A", "B", "C", "D", "E", "F"],
        dx=-0.010, dy=0.010, fontsize=11.0,
    )
    label_b.set_y(label_b.get_position()[1] - 0.007)
    label_c.set_y(label_c.get_position()[1] - 0.007)
    label_d.set_x(label_b.get_position()[0])
    label_e.set_x(label_b.get_position()[0])
    label_f.set_x(label_c.get_position()[0])
    return fig


def make_fig2(eb2, ch2, eb3):
    rng = np.random.default_rng(7)
    fig = plt.figure(figsize=(7.4, 7.62), constrained_layout=True)
    fig.get_layout_engine().set(rect=[0.0, 0.0, 1.0, 0.962])
    gs = GridSpec(3, 2, figure=fig, height_ratios=[0.82, 1.0, 1.05], hspace=0.25, wspace=0.10)

    rois = ["S1", "M1", "SMA", "PMd", "PPC", "Occ"]
    comb = pd.concat([
        eb2[[c for c in eb2.columns if any(c.startswith(p) for p in ("ME_", "MI_"))]],
        ch2[[c for c in ch2.columns if any(c.startswith(p) for p in ("ME_", "MI_"))]],
    ], ignore_index=True)

    # Top Row: Two white-background fsaverage PIAL cortical maps (real N=137 ROI means)
    ax_brain_a = fig.add_subplot(gs[0, 0])
    me_exp_means = {r: float(comb[f"ME_{r}_Lat_exp"].mean()) for r in rois}
    render_fsaverage_brain(
        ax_brain_a, me_exp_means, cmap_obj=CMAP_NPG_ME, vmin=0.0, vmax=0.11,
        cbar_label=r"ME $1/f$ Lat.",
        title=r"ME $1/f$"
    )

    ax_brain_b = fig.add_subplot(gs[0, 1])
    mi_mu_means = {r: float(comb[f"MI_{r}_Lat_mu"].mean()) for r in rois}
    render_fsaverage_brain(
        ax_brain_b, mi_mu_means, cmap_obj=CMAP_NPG_MI, vmin=-0.050, vmax=0.0,
        cbar_label=r"MI Periodic Mu Lat.",
        title="MI Mu"
    )

    ax_a = fig.add_subplot(gs[1, 0])
    cortical_pair_distributions(ax_a, comb, rois, "exp", C_ME, rng)
    ax_a.set_ylabel(r"$1/f$ Lateralization" + "\n(ME − MI; > 0 = ME steeper)")

    ax_b = fig.add_subplot(gs[1, 1])
    cortical_pair_distributions(ax_b, comb, rois, "mu", C_MI, rng)
    ax_b.set_ylabel("Mu Lateralization\n(ME − MI; > 0 = MI stronger)")

    # Panel C: distributions of participant coupling in each pathway and cohort.
    ax_c = fig.add_subplot(gs[2, 0])
    edge_keys = [(p, b) for b in ("mu", "beta") for p in ("SMA_M1", "PMd_M1", "S1_M1", "PPC_M1", "Occ_M1", "M1_inter")]

    def dwpli_fdr_map(df):
        raw_p = [ttest_rel(df[f"ME_{p}_dwpli_{b}"], df[f"MI_{p}_dwpli_{b}"]).pvalue for p, b in edge_keys]
        adj_p = multipletests(raw_p, method="fdr_bh")[1]
        return {k: (rp, ap) for k, rp, ap in zip(edge_keys, raw_p, adj_p)}

    eb_fdr = dwpli_fdr_map(eb3)
    ch_fdr = dwpli_fdr_map(ch2)
    coupling_specs = [
        (eb3["ME_S1_M1_dwpli_mu"].to_numpy(), eb3["MI_S1_M1_dwpli_mu"].to_numpy(), eb_fdr[("S1_M1", "mu")]),
        (ch2["ME_S1_M1_dwpli_mu"].to_numpy(), ch2["MI_S1_M1_dwpli_mu"].to_numpy(), ch_fdr[("S1_M1", "mu")]),
        (ch2["ME_SMA_M1_dwpli_mu"].to_numpy(), ch2["MI_SMA_M1_dwpli_mu"].to_numpy(), ch_fdr[("SMA_M1", "mu")]),
        (eb3["ME_SMA_M1_dwpli_beta"].to_numpy(), eb3["MI_SMA_M1_dwpli_beta"].to_numpy(), eb_fdr[("SMA_M1", "beta")]),
    ]
    coupling_pairs = [(me, mi) for me, mi, _ in coupling_specs]
    positions = np.arange(len(coupling_pairs)) * 1.15
    split_violin_plot(ax_c, coupling_pairs, positions,
                      ["S1–M1 Mu\nEEGBCI", "S1–M1 Mu\nChang2025", "SMA–M1 Mu\nChang2025", "SMA–M1 Beta\nEEGBCI"],
                      violin_w=0.34, show_zero=False, show_iqr=False)
    ax_c.tick_params(axis="x", labelsize=6.2)
    low = min(np.min(v) for pair in coupling_pairs for v in pair)
    high = max(np.max(v) for pair in coupling_pairs for v in pair)
    span = high - low
    for x, (_, _, (p_raw, p_adj)) in zip(positions, coupling_specs):
        marker = p_fdr_marker(p_raw, p_adj) or "n.s."
        add_sig_bracket(ax_c, x - 0.17, x + 0.17, high + 0.02 * span,
                        0.031 * span, marker, fontsize=6.8)
    ax_c.set_ylim(low - 0.08 * span, high + 0.30 * span)
    ax_c.set_ylabel("Source dwPLI")
    ax_c.legend(loc="upper center", frameon=False, ncol=2, fontsize=6.4)

    # Bottom Right (Panel D): Network-Local Coupling Bridge (OLS + 95% CI + Unboxed Stat)
    ax_d = fig.add_subplot(gs[2, 1])
    dx = (eb3["MI_S1_M1_dwpli_mu"] - eb3["ME_S1_M1_dwpli_mu"]).values
    dy = eb2["MI_M1_Lat_mu"].values
    r_eb, p_eb = pearsonr(dx, dy)
    ax_d.axhline(0.0, color=C_ZERO, linestyle="--", lw=0.6, alpha=0.7, zorder=0)
    ax_d.axvline(0.0, color=C_ZERO, linestyle="--", lw=0.6, alpha=0.7, zorder=0)
    ax_d.scatter(dx, dy, s=20, color=C_MI, alpha=0.68, edgecolors="white", linewidths=0.35, zorder=3)
    plot_ols_with_ci(ax_d, dx, dy, C_MI)
    ax_d.text(0.03, 0.04, rf"EEGBCI ($n$ = 109)" + "\n" + f"Pearson $r = {r_eb:+.3f}$, {fmt_p(p_eb)}",
              transform=ax_d.transAxes, ha="left", va="bottom", fontsize=6.8, color="#333333",
              bbox=dict(facecolor="white", alpha=0.80, edgecolor="none", pad=1.2), zorder=6)
    ax_d.set_ylim(dy.min() - 0.045, dy.max() + 0.035)
    ax_d.set_xlabel("MI − ME S1–M1 Mu dwPLI")
    ax_d.set_ylabel("MI Source M1 Mu Lat.\n(More negative = stronger)")

    # Align A/B to the left edge of the column forest/raincloud plots so they never collide with brain titles
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w, fig_h = fig.get_size_inches() * fig.dpi
    x_col0 = max(0.004, min(ax_a.get_tightbbox(renderer).x0, ax_c.get_tightbbox(renderer).x0) / fig_w - 0.010)
    x_col1 = max(0.004, min(ax_b.get_tightbbox(renderer).x0, ax_d.get_tightbbox(renderer).x0) / fig_w - 0.010)
    y_top_b = min(0.955, max(ax_brain_a.get_position().y1, ax_brain_b.get_position().y1) + 0.006)
    y_bot_c = min(0.990, max(ax_c.get_position().y1, ax_d.get_position().y1) + 0.014)
    for lx, ly, lbl in [(x_col0, y_top_b, "A"), (x_col1, y_top_b, "B"), (x_col0, y_bot_c, "C"), (x_col1, y_bot_c, "D")]:
        fig.text(lx, ly, lbl, fontsize=11.0, fontweight="bold", ha="left", va="bottom", color="#111111")

    # Add clear row labels distinguishing within-task cortical maps (top), paired contrasts (middle), and phase coupling (bottom)
    x_mid = 0.5 * (ax_a.get_position().x0 + ax_b.get_position().x1)
    y_row0_hdr = min(0.992, max(ax_brain_a.get_tightbbox(renderer).y1, ax_brain_b.get_tightbbox(renderer).y1) / fig_h + 0.008)
    y_cb_min = min(ax_brain_a.get_tightbbox(renderer).y0, ax_brain_b.get_tightbbox(renderer).y0) / fig_h
    y_row1_hdr = 0.5 * (y_cb_min + max(ax_a.get_position().y1, ax_b.get_position().y1))
    y_row1_bot = min(ax_a.get_tightbbox(renderer).y0, ax_b.get_tightbbox(renderer).y0) / fig_h
    y_row2_hdr = 0.5 * (y_row1_bot + max(ax_c.get_position().y1, ax_d.get_position().y1))
    fig.text(x_mid, y_row0_hdr, "Within-task lateralization", fontsize=8.4, fontweight="bold",
             color="#22272D", ha="center", va="bottom")
    fig.text(x_mid, y_row1_hdr, "Paired ME − MI", fontsize=8.4, fontweight="bold",
             color="#22272D", ha="center", va="center")
    fig.text(x_mid, y_row2_hdr, "Phase coupling", fontsize=8.4, fontweight="bold",
             color="#22272D", ha="center", va="center")
    return fig


def make_fig3(ch2, ch3, eb3):
    rng = np.random.default_rng(11)
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.75), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.09, h_pad=0.09, wspace=0.07, hspace=0.09)

    mods = ["MI", "Image", "VR", "MirrorActive", "Aux", "ME"]
    lbls_a = ["MI", "Image\n(MG)", "VR", "Mirror\nAct.", "Aux\nGlove", "ME"]
    cols_a = [C_MI, C_OTHER, C_OTHER, C_OTHER, C_AUX, C_ME]
    pos_m = np.arange(len(mods)) * 1.15

    # Panel A & B: 6-Modality S1 1/f and M1 Periodic Mu Lateralization (12-test BH-FDR)
    vals_a = [ch2[f"{m}_S1_Lat_exp"].values if m != "MirrorActive" else -ch2["Mirror_S1_Lat_exp"].values for m in mods]
    vals_b = [ch2[f"{m}_M1_Lat_mu"].values if m != "MirrorActive" else -ch2["Mirror_M1_Lat_mu"].values for m in mods]
    p_raw_ab = [ttest_rel(v, np.zeros_like(v))[1] for v in vals_a] + [ttest_rel(v, np.zeros_like(v))[1] for v in vals_b]
    _, p_fdr_ab, _, _ = multipletests(p_raw_ab, method="fdr_bh")
    p_fdr_a, p_fdr_b = p_fdr_ab[:len(mods)], p_fdr_ab[len(mods):]

    # Panel A: 6-Modality S1 1/f Lateralization
    ax = axes[0, 0]
    raincloud_plot(ax, vals_a, pos_m, cols_a, lbls_a, rng, cloud_w=0.27, box_w=0.12, rain_offset=0.14, rain_jitter=0.06, dot_size=10)
    for idx, (v, pf) in enumerate(zip(vals_a, p_fdr_a)):
        if pf < 0.05:
            ax.text(pos_m[idx], np.max(v) + 0.02, p_stars(pf), ha="center", va="bottom",
                    fontsize=7.0, fontweight="normal", color="#333333")
    ymin_a = min(np.min(v) for v in vals_a)
    ymax_a = max(np.max(v) for v in vals_a)
    ax.set_ylim(ymin_a - 0.05, ymax_a + 0.12)
    ax.text(0.99, 0.03, "* vs. 0 (FDR)", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=5.9, color="#5C6670", style="italic")
    ax.set_ylabel(r"Source S1 $1/f$ Lat." + "\n" + r"(Contra $-$ Ipsi, $n$ = 28)")

    # Panel B: 6-Modality M1 Periodic Mu Lateralization
    ax = axes[0, 1]
    raincloud_plot(ax, vals_b, pos_m, cols_a, lbls_a, rng, cloud_w=0.27, box_w=0.12, rain_offset=0.14, rain_jitter=0.06, dot_size=10)
    for idx, (v, pf) in enumerate(zip(vals_b, p_fdr_b)):
        if pf < 0.05:
            ax.text(pos_m[idx], np.max(v) + 0.012, p_stars(pf), ha="center", va="bottom",
                    fontsize=7.0, fontweight="normal", color="#333333")
    ymin_b = min(np.min(v) for v in vals_b)
    ymax_b = max(np.max(v) for v in vals_b)
    ax.set_ylim(ymin_b - 0.035, ymax_b + 0.055)
    ax.set_ylabel("Source M1 Periodic Mu Lat.\n" + r"(Contra $-$ Ipsi, $n$ = 28)")

    # Panel C: Temporal Dynamics in Chang2025 (4 x 3 Annotated Heatmap — ZERO line plot!)
    ax = axes[1, 0]
    wins = ["Early", "Late", "Post"]
    row_specs = [("ME", "ME (Active)"), ("Aux", "Aux (Glove)"), ("VR", "VR-MI"), ("MI", "MI (Pure)")]
    mat_m = np.zeros((len(row_specs), len(wins)))
    mat_p = np.ones((len(row_specs), len(wins)))
    for r_i, (m, _) in enumerate(row_specs):
        for c_j, w in enumerate(wins):
            v = ch3[f"{m}_{w}_S1_Lat_exp"].values
            mat_m[r_i, c_j] = v.mean()
            _, mat_p[r_i, c_j] = ttest_rel(v, np.zeros_like(v))

    vmax_h = 0.14
    im = ax.imshow(mat_m, cmap=CMAP_EFFECT, vmin=-vmax_h, vmax=vmax_h, aspect="auto")
    for r_i in range(len(row_specs)):
        for c_j in range(len(wins)):
            val = mat_m[r_i, c_j]
            pv = mat_p[r_i, c_j]
            st = f"\n{p_stars(pv)}" if pv < 0.05 else ""
            txt_col = "white" if abs(val) > 0.095 else "#333333"
            ax.text(c_j, r_i, f"{val:+.3f}{st}", ha="center", va="center",
                    fontsize=6.8, color=txt_col, fontweight="normal")

    # Crisp white cell separators, zero outer box
    ax.set_xticks(np.arange(len(wins)))
    ax.set_xticklabels(["Early\n0.2–1.2 s", "Late\n1.5–3.8 s", "Post\n4.0–5.2 s"])
    ax.set_yticks(np.arange(len(row_specs)))
    ax.set_yticklabels([lbl for _, lbl in row_specs])
    ax.set_xticks(np.arange(-0.5, len(wins), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_specs), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    for sp in ax.spines.values():
        sp.set_visible(False)

    _, p_aux_mi = ttest_rel(ch3["Aux_Post_S1_Lat_exp"], ch3["MI_Post_S1_Lat_exp"])
    _, p_aux_me = ttest_rel(ch3["Aux_Post_S1_Lat_exp"], ch3["ME_Post_S1_Lat_exp"])
    # Subtle highlight border on the Post column (x=2) where Aux diverges
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((1.51, -0.49), 0.98, 3.98, fill=False, edgecolor="#333333", lw=0.85, ls="--", zorder=5))
    ax.set_title(" ", fontsize=8.0, pad=14.5)
    ax.text(2.0, -0.54, "Post-task", ha="center", va="bottom", fontsize=6.6, color="#22272D")

    cb = plt.colorbar(im, ax=ax, fraction=0.045, pad=0.04, shrink=0.82)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.4, length=2.0, width=0.5, color="#333333", labelcolor="#333333")
    cb.set_label(r"S1 $1/f$, Contra − Ipsi", fontsize=6.8, color="#333333")

    # Panel D: late-minus-early distributions split by physical unit via explicit inset axes
    ax_d_host = axes[1, 1]
    ax_d_host.set_axis_off()
    ax_d1 = ax_d_host.inset_axes([0.16, 0.39, 0.82, 0.59])
    ax_d2 = ax_d_host.inset_axes([0.16, 0.00, 0.82, 0.20])
    ax_d2.patch.set_alpha(0.0)

    exp_specs = [
        ("ME", "S1", "exp", r"ME S1 $1/f$", C_ME),
        ("MI", "S1", "exp", r"MI S1 $1/f$", C_MI),
        ("MI", "SMA", "exp", r"MI SMA $1/f$", C_MI),
    ]
    y_d1 = np.arange(len(exp_specs))[::-1]
    ax_d1.axvline(0.0, color=C_ZERO, linestyle="--", lw=0.65, zorder=0)
    for y, (task, roi, feat, _, color) in zip(y_d1, exp_specs):
        early = eb3[f"{task}_Early_{roi}_Lat_{feat}"].to_numpy()
        late = eb3[f"{task}_Late_{roi}_Lat_{feat}"].to_numpy()
        difference = late - early
        x = np.linspace(-1.02, 1.02, 220)
        density = gaussian_kde(difference)(x)
        ridge = y + 0.42 * density / density.max()
        ax_d1.fill_between(x, y, ridge, facecolor=color, alpha=0.20, edgecolor="none", zorder=1)
        ax_d1.plot(x, ridge, color=color, linewidth=0.85, zorder=2)
        ax_d1.scatter(difference, y - rng.uniform(0.09, 0.23, len(difference)), s=6.3,
                      color=color, alpha=0.33, linewidths=0, zorder=3)
        m_v, ci_v = mean_t_ci(difference)
        ax_d1.errorbar(m_v, y, xerr=ci_v, fmt="o", color=color, markersize=2.6,
                       elinewidth=1.0, capsize=1.6, zorder=4)
        p = ttest_rel(early, late).pvalue
        if p < 0.05:
            ax_d1.text(m_v - ci_v - 0.10, y + 0.16, p_stars(p), ha="right", va="center",
                       fontsize=7.2, color="#222222")

    ax_d1.set(yticks=y_d1 + 0.10, yticklabels=[s[3] for s in exp_specs],
              xlim=(-1.04, 1.04), xticks=[-1.0, -0.5, 0.0, 0.5, 1.0], ylim=(-0.34, 2.58),
              xlabel=r"Late $-$ Early $1/f$ Lat.")
    ax_d1.set_title(" ", fontsize=8.0, pad=14.5)
    ax_d1.tick_params(axis="x", labelsize=6.8)
    ax_d1.tick_params(axis="y", length=0, labelsize=7.0)
    ax_d1.xaxis.label.set_size(7.2)
    ax_d1.spines["left"].set_visible(False)

    # Separate scaled sub-axis for periodic mu (log10 power)
    ax_d2.axvline(0.0, color=C_ZERO, linestyle="--", lw=0.65, zorder=0)
    early_mu = eb3["MI_Early_M1_Lat_mu"].to_numpy()
    late_mu = eb3["MI_Late_M1_Lat_mu"].to_numpy()
    diff_mu = late_mu - early_mu
    x_mu = np.linspace(-0.22, 0.22, 160)
    dens_mu = gaussian_kde(diff_mu)(x_mu)
    ridge_mu = 0.0 + 0.44 * dens_mu / dens_mu.max()
    ax_d2.fill_between(x_mu, 0.0, ridge_mu, facecolor=C_MI, alpha=0.20, edgecolor="none", zorder=1)
    ax_d2.plot(x_mu, ridge_mu, color=C_MI, linewidth=0.85, zorder=2)
    ax_d2.scatter(diff_mu, -rng.uniform(0.09, 0.24, len(diff_mu)), s=6.3,
                  color=C_MI, alpha=0.33, linewidths=0, zorder=3)
    m_mu, ci_mu = mean_t_ci(diff_mu)
    ax_d2.errorbar(m_mu, 0.0, xerr=ci_mu, fmt="o", color=C_MI, markersize=2.6,
                   elinewidth=1.0, capsize=1.6, zorder=4)
    ax_d2.set(yticks=[0.10], yticklabels=["MI M1 Mu"],
              xlim=(-0.24, 0.24), xticks=[-0.2, 0.0, 0.2], ylim=(-0.34, 0.56),
              xlabel=r"Late $-$ Early Mu Lat. ($\log_{10}$ power)")
    ax_d2.tick_params(axis="x", labelsize=6.8)
    ax_d2.tick_params(axis="y", length=0, labelsize=7.0)
    ax_d2.xaxis.label.set_size(7.2)
    ax_d2.spines["left"].set_visible(False)

    align_panel_labels_grid(fig, np.array([[axes[0, 0], axes[0, 1]], [axes[1, 0], ax_d1]]),
                            ["A", "B", "C", "D"], fontsize=11.0)
    # Place C and D titles on one shared vertical baseline cleanly above "Post-task"
    fig.canvas.draw()
    pos_c = axes[1, 0].get_position()
    pos_d = ax_d1.get_position()
    y_cd_title = max(pos_c.y1, pos_d.y1) + 0.036
    fig.text(0.5 * (pos_c.x0 + pos_c.x1), y_cd_title, r"Chang2025 ($n$ = 28): S1 $1/f$ by Window",
             ha="center", va="bottom", fontsize=8.0, color="#111111")
    fig.text(0.5 * (pos_d.x0 + pos_d.x1), y_cd_title, r"EEGBCI ($n$ = 109): Late $-$ Early Shift",
             ha="center", va="bottom", fontsize=8.0, color="#111111")
    return fig


def _add_scatter_with_marginals(fig, slot, x, y, color, xlabel, ylabel, title, badge_text, badge_pos, ls="-", bold_badge=False):
    """Build a scatter + 95% OLS ribbon with thin top & right marginal KDE strips."""
    sub = slot.subgridspec(2, 2, width_ratios=[1.0, 0.17], height_ratios=[0.17, 1.0], wspace=0.04, hspace=0.04)
    ax_top = fig.add_subplot(sub[0, 0])
    ax_main = fig.add_subplot(sub[1, 0])
    ax_right = fig.add_subplot(sub[1, 1])

    ax_main.axhline(0.0, color=C_ZERO, linestyle="--", lw=0.7, alpha=0.75, zorder=0)
    ax_main.scatter(x, y, s=20, color=color, alpha=0.68, edgecolors="white", linewidths=0.38, zorder=3)
    plot_ols_with_ci(ax_main, x, y, color, ls=ls)
    add_stat_badge(ax_main, badge_pos[0], badge_pos[1], badge_text, ha=badge_pos[2], va=badge_pos[3], bold=bold_badge)
    ax_main.set_xlabel(xlabel)
    ax_main.set_ylabel(ylabel)

    # Top marginal KDE
    xg = np.linspace(x.min(), x.max(), 120)
    dx_kde = gaussian_kde(x, bw_method="scott")(xg)
    ax_top.fill_between(xg, 0, dx_kde, color=color, alpha=0.13, edgecolor="none")
    ax_top.plot(xg, dx_kde, color=color, lw=0.95)
    ax_top.set_xlim(ax_main.get_xlim())
    ax_top.set_ylim(0, dx_kde.max() * 1.18)
    ax_top.axis("off")
    if title:
        ax_top.set_title(title, fontsize=8.4, fontweight="normal", color="#333333", pad=3.0)

    # Right marginal KDE
    yg = np.linspace(y.min(), y.max(), 120)
    dy_kde = gaussian_kde(y, bw_method="scott")(yg)
    ax_right.fill_betweenx(yg, 0, dy_kde, color=color, alpha=0.13, edgecolor="none")
    ax_right.plot(dy_kde, yg, color=color, lw=0.95)
    ax_right.set_ylim(ax_main.get_ylim())
    ax_right.set_xlim(0, dy_kde.max() * 1.18)
    ax_right.axis("off")

    return ax_main, ax_top


def make_fig4(eb2, eb3):
    rng = np.random.default_rng(19)
    fig = plt.figure(figsize=(7.4, 5.55), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.28, 0.72], hspace=0.18, wspace=0.16)

    # Panel A (Top Left): Trait Resting M1 Mu -> MI M1 Mu Lateralization + Marginal KDEs
    x = eb2["MI_Rest_M1_mu"].values
    y = eb2["MI_M1_Lat_mu"].values
    r_a, p_a = pearsonr(x, y)
    ax_a, ax_a_top = _add_scatter_with_marginals(
        fig, gs[0, 0], x, y, C_MI,
        xlabel="Resting (T0) Source M1 Mu",
        ylabel="MI Source M1 Mu Lat.\n" + r"($\downarrow$ stronger)",
        title=r"Trait M1 Mu $\rightarrow$ MI ($n$ = 109)",
        badge_text=f"Pearson $r = {r_a:+.3f}$\n{fmt_p(p_a)}",
        badge_pos=(0.04, 0.06, "left", "bottom"),
        ls="-", bold_badge=False
    )

    # Panel B (Top Right): Trait Resting M1 1/f -> ME M1 1/f Lateralization + Marginal KDEs
    x2 = eb2["ME_Rest_M1_exp"].values
    y2 = eb2["ME_M1_Lat_exp"].values
    r_b, p_b = pearsonr(x2, y2)
    ax_b, ax_b_top = _add_scatter_with_marginals(
        fig, gs[0, 1], x2, y2, C_ME,
        xlabel=r"Resting (T0) Source M1 $1/f$ Exp.",
        ylabel=r"ME Source M1 $1/f$ Lat." + "\n" + r"($\uparrow$ steeper)",
        title=r"Trait M1 $1/f$ $\rightarrow$ ME ($n$ = 109)",
        badge_text=f"Pearson $r = {r_b:+.3f}$\n{fmt_p(p_b)} (n.s.)",
        badge_pos=(0.04, 0.94, "left", "top"),
        ls="--", bold_badge=False
    )

    # Panel C (Bottom Left): Paired-Difference Estimation Plot — MI M1 Mu (PreMuHi - PreMuLo)
    ax_c = fig.add_subplot(gs[1, 0])
    diff_mi = (eb3["MI_PreMuHi_M1_Lat_mu"] - eb3["MI_PreMuLo_M1_Lat_mu"]).values
    plot_paired_difference_density(
        ax_c, diff_mi, C_MI, rng,
        xlabel=r"Paired Shift in MI M1 Mu Lat. (PreMuHi $-$ PreMuLo)",
        title="Pre-trial State (MI Mu)",
    )

    # Panel D (Bottom Right): Paired-Difference Estimation Plot — ME M1 1/f (PreMuHi - PreMuLo)
    ax_d = fig.add_subplot(gs[1, 1])
    diff_me = (eb3["ME_PreMuHi_M1_Lat_exp"] - eb3["ME_PreMuLo_M1_Lat_exp"]).values
    plot_paired_difference_density(
        ax_d, diff_me, C_ME, rng,
        xlabel=r"Paired Shift in ME M1 $1/f$ Lat. (PreMuHi $-$ PreMuLo)",
        title=r"Pre-trial State (ME $1/f$)",
    )

    # Align panel labels A/B to top KDE top-edge and C/D to bottom axes top-edge
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w, _ = fig.get_size_inches() * fig.dpi
    x_left = max(0.004, min(ax_a.get_tightbbox(renderer).x0, ax_c.get_tightbbox(renderer).x0) / fig_w - 0.010)
    x_right = max(0.004, min(ax_b.get_tightbbox(renderer).x0, ax_d.get_tightbbox(renderer).x0) / fig_w - 0.010)
    y_top = min(0.990, max(ax_a_top.get_position().y1, ax_b_top.get_position().y1) + 0.008)
    y_bot = min(0.990, max(ax_c.get_position().y1, ax_d.get_position().y1) + 0.014)
    for lx, ly, lbl in [(x_left, y_top, "A"), (x_right, y_top, "B"), (x_left, y_bot, "C"), (x_right, y_bot, "D")]:
        fig.text(lx, ly, lbl, fontsize=11.0, fontweight="bold", ha="left", va="bottom", color="#111111")

    return fig


def write_summary_md(eb1, ch1, ch21, eb2, ch2, eb3, ch3):
    lines = [
        "# 统计结果总表（Statistical Summary — N = 137 Healthy Subjects）",
        "",
        "所有统计值均直接由实测 CSV 程序化计算得出（配对双侧 t 检验 $p_t$ 与 Wilcoxon 符号秩检验 $p_w$），严禁跨队列硬比原始绝对值。",
        "",
        "## 1. Phase 1：传感器 CSD 层双分离与 EMG 排雷（$N=137$）",
        "",
        "| 指标与队列 | 样本量 | 条件 A 均值 ± SD | 条件 B 均值 ± SD | 差值 (B - A) | $t$ 值 | $p_t$ | $p_w$ | 来源 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    def add_row(lbl, a, b, src):
        d = b - a
        t, pt = ttest_rel(b, a)
        _, pw = wilcoxon(d)
        lines.append(
            f"| {lbl} | {len(a)} | {a.mean():+.4f} ± {a.std(ddof=1):.4f} | {b.mean():+.4f} ± {b.std(ddof=1):.4f} | "
            f"{d.mean():+.4f} | {t:+.3f} | {pt:.3e} | {pw:.3e} | `{src}` |"
        )

    add_row("EEGBCI Mot 1/f Lat_exp (ME vs MI)", eb1["ME_Lat_Mot_exp"], eb1["MI_Lat_Mot_exp"], "pilot_option1_eegbci.csv")
    add_row("EEGBCI Mot Per_mu Lat (ME vs MI)", eb1["ME_Lat_Mot_per_mu"], eb1["MI_Lat_Mot_per_mu"], "pilot_option1_eegbci.csv")
    add_row("Chang2025 Mot 1/f Lat_exp (ME vs MI)", ch1["ME_Lat_Mot_exp"], ch1["MI_Lat_Mot_exp"], "pilot_option1_chang2025.csv")
    add_row("Chang2025 Mot Per_mu Lat (ME vs MI)", ch1["ME_Lat_Mot_per_mu"], ch1["MI_Lat_Mot_per_mu"], "pilot_option1_chang2025.csv")
    add_row("EEGBCI Contra Mot 1/f Exp [2-30Hz] (ME vs MI)", eb1["ME_Contra_Mot_exp"], eb1["MI_Contra_Mot_exp"], "pilot_option1_eegbci.csv")
    add_row("EEGBCI Temp EMG Ctrl 1/f Exp (ME vs MI)", eb1["ME_Task_Temp_exp"], eb1["MI_Task_Temp_exp"], "pilot_option1_eegbci.csv")

    lines += [
        "",
        "## 2. Phase 2：137 人 `fsaverage` 源空间解剖定位与 6 模态干预",
        "",
        "| 指标与队列 | 样本量 | 对照/Ipsi 均值 ± SD | 目标/Contra 均值 ± SD | 差值 | $t$ 值 | $p_t$ | $p_w$ | 来源 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    comb = pd.concat([
        eb2[[c for c in eb2.columns if any(c.startswith(p) for p in ("ME_", "MI_"))]],
        ch2[[c for c in ch2.columns if any(c.startswith(p) for p in ("ME_", "MI_"))]],
    ], ignore_index=True)
    for r in ("S1", "M1", "SMA", "PPC", "Occ"):
        add_row(f"Combined ME {r} 1/f (Ipsi vs Contra)", comb[f"ME_{r}_Ipsi_exp"], comb[f"ME_{r}_Contra_exp"], "phase2_2_source_*.csv")
        add_row(f"Combined MI {r} 1/f (Ipsi vs Contra)", comb[f"MI_{r}_Ipsi_exp"], comb[f"MI_{r}_Contra_exp"], "phase2_2_source_*.csv")
        add_row(f"Combined ME vs MI {r} Lat_exp", comb[f"ME_{r}_Lat_exp"], comb[f"MI_{r}_Lat_exp"], "phase2_2_source_*.csv")
        add_row(f"Combined ME vs MI {r} Lat_mu", comb[f"ME_{r}_Lat_mu"], comb[f"MI_{r}_Lat_mu"], "phase2_2_source_*.csv")
    for m in ("MI", "Image", "VR", "Aux", "ME"):
        add_row(f"Chang2025 {m} S1 1/f (Ipsi vs Contra)", ch2[f"{m}_S1_Ipsi_exp"], ch2[f"{m}_S1_Contra_exp"], "phase2_2_source_chang2025.csv")
        add_row(f"Chang2025 {m} M1 1/f (Ipsi vs Contra)", ch2[f"{m}_M1_Ipsi_exp"], ch2[f"{m}_M1_Contra_exp"], "phase2_2_source_chang2025.csv")
        add_row(f"Chang2025 {m} M1 Mu (Ipsi vs Contra)", ch2[f"{m}_M1_Ipsi_mu"], ch2[f"{m}_M1_Contra_mu"], "phase2_2_source_chang2025.csv")

    lines += [
        "",
        "## 3. Phase 3：硬件去偏移连通性、时间动力学与状态依赖性",
        "",
        "| 指标与队列 | 样本量 | A 均值 ± SD | B 均值 ± SD | 差值 | $t$ 值 | $p_t$ | $p_w$ | 来源 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    add_row("EEGBCI De-skewed S1-M1 Mu dwPLI (ME vs MI)", eb3["ME_S1_M1_dwpli_mu"], eb3["MI_S1_M1_dwpli_mu"], "phase3_eegbci_closure.csv")
    add_row("EEGBCI De-skewed SMA-M1 Beta dwPLI (ME vs MI)", eb3["ME_SMA_M1_dwpli_beta"], eb3["MI_SMA_M1_dwpli_beta"], "phase3_eegbci_closure.csv")
    add_row("EEGBCI De-skewed M1_inter Beta PSI (ME vs MI)", eb3["ME_M1_ipsi_to_contra_psi_beta"], eb3["MI_M1_ipsi_to_contra_psi_beta"], "phase3_eegbci_closure.csv")
    add_row("Chang2025 S1-M1 Mu dwPLI (ME vs MI)", ch2["ME_S1_M1_dwpli_mu"], ch2["MI_S1_M1_dwpli_mu"], "phase2_2_source_chang2025.csv")
    add_row("Chang2025 SMA-M1 Mu dwPLI (ME vs MI)", ch2["ME_SMA_M1_dwpli_mu"], ch2["MI_SMA_M1_dwpli_mu"], "phase2_2_source_chang2025.csv")
    add_row("EEGBCI Early->Late MI SMA Lat_exp", eb3["MI_Early_SMA_Lat_exp"], eb3["MI_Late_SMA_Lat_exp"], "phase3_eegbci_closure.csv")
    add_row("EEGBCI Late S1 Lat_exp (ME vs MI)", eb3["ME_Late_S1_Lat_exp"], eb3["MI_Late_S1_Lat_exp"], "phase3_eegbci_closure.csv")
    add_row("Chang2025 Late S1 Lat_exp (ME vs MI)", ch3["ME_Late_S1_Lat_exp"], ch3["MI_Late_S1_Lat_exp"], "phase3_chang2025_closure.csv")
    add_row("Chang2025 Aux S1 Lat_exp (Post vs 0)", np.zeros(len(ch3)), ch3["Aux_Post_S1_Lat_exp"], "phase3_chang2025_closure.csv")
    add_row("EEGBCI PreMu Lo->Hi MI M1 Lat_mu", eb3["MI_PreMuLo_M1_Lat_mu"], eb3["MI_PreMuHi_M1_Lat_mu"], "phase3_eegbci_closure.csv")
    add_row("EEGBCI PreMu Lo->Hi ME M1 Lat_exp", eb3["ME_PreMuLo_M1_Lat_exp"], eb3["ME_PreMuHi_M1_Lat_exp"], "phase3_eegbci_closure.csv")

    lines += [
        "",
        "## 4. 关键相关性检验（Brain-Brain & Trait Prediction）",
        "",
        "| 变量 X | 变量 Y | 样本量 | Pearson $r$ | $p$ 值 | 来源 |",
        "|---|---|---:|---:|---:|---|",
    ]
    corrs = [
        ("EEGBCI Rest (T0) M1 Mu", "MI Source M1 Lat_mu", eb2["MI_Rest_M1_mu"], eb2["MI_M1_Lat_mu"], "phase2_2_source_eegbci.csv"),
        ("EEGBCI Rest (T0) M1 1/f Exp", "ME Source M1 Lat_exp", eb2["ME_Rest_M1_exp"], eb2["ME_M1_Lat_exp"], "phase2_2_source_eegbci.csv"),
        ("EEGBCI d(MI-ME) S1-M1 Mu dwPLI", "MI Source M1 Lat_mu", eb3["MI_S1_M1_dwpli_mu"] - eb3["ME_S1_M1_dwpli_mu"], eb2["MI_M1_Lat_mu"], "phase3 + phase2_2"),
        ("EEGBCI d(MI-ME) SMA-M1 Beta dwPLI", "MI Source M1 Lat_mu", eb3["MI_SMA_M1_dwpli_beta"] - eb3["ME_SMA_M1_dwpli_beta"], eb2["MI_M1_Lat_mu"], "phase3 + phase2_2"),
        ("Chang2025 MI S1-M1 Mu dwPLI", "MI Source M1 Lat_mu", ch2["MI_S1_M1_dwpli_mu"], ch2["MI_M1_Lat_mu"], "phase2_2_source_chang2025.csv"),
        ("EEGBCI ME S1 Lat_exp", "ME M1 Lat_exp", eb2["ME_S1_Lat_exp"], eb2["ME_M1_Lat_exp"], "phase2_2_source_eegbci.csv"),
        ("Chang2025 Aux S1 Lat_exp", "Aux M1 Lat_exp", ch2["Aux_S1_Lat_exp"], ch2["Aux_M1_Lat_exp"], "phase2_2_source_chang2025.csv"),
    ]
    for lx, ly, vx, vy, src in corrs:
        r, p = pearsonr(vx, vy)
        lines.append(f"| {lx} | {ly} | {len(vx)} | {r:+.4f} | {p:.3e} | `{src}` |")

    out_md = os.path.join(DATA_DIR, "STATISTICAL_SUMMARY.md")
    summary = "\n".join(lines) + "\n"
    if os.path.exists(out_md):
        with open(out_md, "r", encoding="utf-8") as f:
            _, phase5_heading, phase5_results = f.read().partition("\n## 5. Phase 5")
        if phase5_heading:
            summary += phase5_heading + phase5_results
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(summary)
    print(f"Saved statistical summary -> {out_md}")


def main():
    apply_publication_polish()
    eb1, ch1, ch21, eb2, ch2, eb3, ch3 = load_all()

    figs = [
        ("fig1_double_dissociation", make_fig1(eb1, ch1, eb2, ch2), (7.4, 7.90)),
        ("fig2_source_network", make_fig2(eb2, ch2, eb3), (7.4, 7.62)),
        ("fig3_modality_temporal", make_fig3(ch2, ch3, eb3), (7.4, 5.75)),
        ("fig4_trait_vs_state", make_fig4(eb2, eb3), (7.4, 5.55)),
    ]

    for name, fig, sz in figs:
        export_figure(
            fig,
            basename=os.path.join(FIG_DIR, name),
            formats=["pdf", "png"],
            size_inches=sz,
            dpi=300,
            grayscale_preview=True,
        )
        plt.close(fig)

    write_summary_md(eb1, ch1, ch21, eb2, ch2, eb3, ch3)


if __name__ == "__main__":
    main()

