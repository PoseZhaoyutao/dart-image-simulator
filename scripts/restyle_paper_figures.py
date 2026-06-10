"""Regenerate paper figures to the journal style spec (no recomputation).

Style: English axis labels, ticks pointing inward toward the curves, NO gridlines,
distinct line styles per curve, single-column width 7.5 cm (multi-panel stacked
vertically to keep the 7.5 cm width), axis labels as "variable/unit" with degrees
in parentheses. Italic variables via mathtext, upright units. Reads each
experiment's existing data files and overwrites the figure files in place.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CM = 1.0 / 2.54
W = 7.5 * CM                      # single-column width 7.5 cm
LS = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 1))]   # distinct line styles
GREY = "#222222"

matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.unicode_minus": True,
    "mathtext.fontset": "dejavusans",
    "axes.grid": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.2,
    "legend.frameon": False,
    "legend.fontsize": 7,
    "savefig.dpi": 300,
    "figure.dpi": 300,
})


def save(fig, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("restyled", stem)


def style_ax(ax):
    ax.grid(False)
    ax.tick_params(which="both", direction="in", top=True, right=True)


# ---------------- exp0: error vs SNR (single panel, median) ----------------
def fig_exp0_error_vs_snr():
    d = pd.read_csv(ROOT / "output/exp0_centroid_snr_psf_sweep/sweep_results.csv")
    g = d[d["condition"] == "gaussian_cand2"]
    methods = ["mask_center", "masked_iwc", "masked_quadratic", "single_gaussian_psf",
               "constrained_iterative_psf"]
    labels = {"mask_center": "Mask center", "masked_iwc": "Masked IWC",
              "masked_quadratic": "Quadratic peak", "single_gaussian_psf": "Single-frame PSF",
              "constrained_iterative_psf": "Constrained PSF"}
    snrs = sorted(g["snr"].unique())
    fig, ax = plt.subplots(figsize=(W, W * 0.78))
    for i, m in enumerate(methods):
        y = [float(g[(g["snr"] == s) & (g["method"] == m)]["median_px"].iloc[0]) for s in snrs]
        ax.plot(snrs, y, color=GREY, linestyle=LS[i % len(LS)], marker="o", ms=2.4, label=labels[m])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("SNR"); ax.set_ylabel(r"Median centroid error $e$/px")
    ax.legend(loc="upper right", ncol=1)
    style_ax(ax)
    save(fig, ROOT / "output/exp0_centroid_snr_psf_sweep/fig_error_vs_snr")


# ---------------- exp0: constrained PSF three conditions ----------------
def fig_exp0_conditions():
    d = pd.read_csv(ROOT / "output/exp0_centroid_snr_psf_sweep/sweep_results.csv")
    conds = [("gaussian_cand0", "Matched PSF, perfect cand."),
             ("gaussian_cand2", "Matched PSF, cand. 2 px"),
             ("moffat_cand2", "Moffat mismatch, cand. 2 px")]
    snrs = sorted(d["snr"].unique())
    fig, ax = plt.subplots(figsize=(W, W * 0.78))
    for i, (c, lab) in enumerate(conds):
        gg = d[(d["condition"] == c) & (d["method"] == "constrained_iterative_psf")]
        med = [float(gg[gg["snr"] == s]["median_px"].iloc[0]) for s in snrs]
        p95 = [float(gg[gg["snr"] == s]["p95_px"].iloc[0]) for s in snrs]
        ax.plot(snrs, med, color=GREY, linestyle=LS[i], marker="o", ms=2.4, label=lab)
        ax.fill_between(snrs, med, p95, color="0.6", alpha=0.12)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("SNR"); ax.set_ylabel(r"Constrained-PSF error $e$/px")
    ax.legend(loc="upper right")
    style_ax(ax)
    save(fig, ROOT / "output/exp0_centroid_snr_psf_sweep/fig_constrained_conditions")


# ---------------- exp9: tracking error vs time + vs snr ----------------
def _met(stem):
    m = re.search(r"dart_(\d+)_", str(stem))
    return float(m.group(1)) if m else float("nan")


def fig_exp9():
    d = pd.read_csv(ROOT / "output/dart_sim_did_only_3000_clean_centroid_benchmark/raw_mask_centroid_per_frame.csv")
    methods = ["mask_center", "masked_iwc", "single_gaussian_psf", "constrained_iterative_psf"]
    labels = {"mask_center": "Raw candidate", "masked_iwc": "Masked IWC",
              "single_gaussian_psf": "Single-frame PSF", "constrained_iterative_psf": "Constrained PSF"}
    d = d[d["method"].isin(methods)].copy()
    d["met"] = d["stem"].map(_met)
    fig, ax = plt.subplots(figsize=(W, W * 0.72))
    for i, m in enumerate(methods):
        gg = d[d["method"] == m].sort_values("met")
        ax.plot(np.arange(len(gg)), gg["err_px"], color=GREY, linestyle=LS[i], lw=0.7, label=labels[m])
    ax.set_yscale("log")
    ax.set_xlabel("Frame index"); ax.set_ylabel(r"Per-frame centroid error $e$/px")
    ax.legend(loc="upper right", ncol=2)
    style_ax(ax)
    save(fig, ROOT / "output/exp9_tracking_analysis/fig_track_error_vs_time")
    fig, ax = plt.subplots(figsize=(W, W * 0.72))
    for i, m in enumerate(["mask_center", "constrained_iterative_psf"]):
        gg = d[d["method"] == m]
        ax.scatter(gg["eval_snr"], gg["err_px"], s=3, marker=["o", "^"][i],
                   facecolors="none", edgecolors=GREY, linewidths=0.4, label=labels[m])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Per-frame SNR"); ax.set_ylabel(r"Centroid error $e$/px")
    ax.legend(loc="upper right")
    style_ax(ax)
    save(fig, ROOT / "output/exp9_tracking_analysis/fig_track_error_vs_snr")


# ---------------- exp5: roll & star shift (2-panel stacked) ----------------
def fig_exp5():
    d = pd.read_csv(ROOT / "output/exp5_spice_attitude_compare/per_frame.csv")
    d = d.sort_values("et")
    t = (d["et"].to_numpy() - d["et"].min()) / 60.0
    shift = d.loc[d["n_stars"] > 0, "star_shift_max_px"].to_numpy()
    fig, axes = plt.subplots(2, 1, figsize=(W, W * 1.25))
    axes[0].plot(t, d["roll_deg"], color=GREY, linestyle=LS[0])
    axes[0].set_xlabel(r"Terminal-sequence time $t$/min")
    axes[0].set_ylabel(r"Roll angle $\varphi$/($\degree$)")
    style_ax(axes[0])
    axes[1].hist(shift, bins=36, color="0.7", edgecolor=GREY, linewidth=0.4)
    axes[1].set_xlabel(r"Per-frame max star shift $\Delta_\mathrm{star}$/px")
    axes[1].set_ylabel("Frames")
    style_ax(axes[1])
    fig.tight_layout(h_pad=1.0)
    save(fig, ROOT / "output/exp5_spice_attitude_compare/fig_roll_and_shift")


# ---------------- exp7: detectability + matching (2-panel stacked) ----------------
def fig_exp7():
    star = pd.read_csv(ROOT / "output/dart_sim_did_only_tycho2_300_clean/simulated_star_manifest.csv")
    match = pd.read_csv(ROOT / "output/exp7_starid_feasibility/matching.csv")
    fig, axes = plt.subplots(2, 1, figsize=(W, W * 1.25))
    axes[0].hist(star["snr"], bins=24, color="0.7", edgecolor=GREY, linewidth=0.4)
    for thr, lsi in zip((3.0, 5.0), (LS[1], LS[2])):
        axes[0].axvline(thr, color=GREY, ls=lsi, lw=1.0, label=f"SNR={thr:.0f} thr.")
    axes[0].set_xlabel("Tycho-2 star SNR"); axes[0].set_ylabel("Star count")
    axes[0].legend(loc="upper right")
    style_ax(axes[0])
    axes[1].plot(match["n_stars"], match["id_rate_mean"], color=GREY, linestyle=LS[0],
                 marker="o", ms=2.4, label="ID rate")
    axes[1].plot(match["n_stars"], match["false_match_rate_mean"], color=GREY, linestyle=LS[1],
                 marker="s", ms=2.4, label="False-match rate")
    axes[1].set_ylim(-0.03, 1.03)
    axes[1].set_xlabel("Stars per frame"); axes[1].set_ylabel("Rate")
    axes[1].legend(loc="center right")
    style_ax(axes[1])
    fig.tight_layout(h_pad=1.0)
    save(fig, ROOT / "output/exp7_starid_feasibility/fig_starid")


# ---------------- exp8: two-target (2-panel stacked) ----------------
def fig_exp8():
    d = pd.read_csv(ROOT / "output/exp8_two_target_resolvability/per_frame.csv")
    cfg = json.load(open(ROOT / "output/exp8_two_target_resolvability/summary.json", encoding="utf-8"))
    fwhm = float(cfg["psf_fwhm_px"])
    sep = d["separation_px"].to_numpy()
    fig, axes = plt.subplots(2, 1, figsize=(W, W * 1.25))
    axes[0].hist(sep, bins=40, color="0.7", edgecolor=GREY, linewidth=0.3)
    axes[0].axvline(fwhm, color=GREY, ls=LS[1], lw=1.0, label=f"1 FWHM = {fwhm:.2f} px")
    axes[0].set_xlabel(r"DID-DIM separation $s$/px"); axes[0].set_ylabel("Frames")
    axes[0].legend(loc="upper right")
    style_ax(axes[0])
    res = d["resolvable"].to_numpy().astype(bool)
    axes[1].scatter(sep[res], d["dim_snr"].to_numpy()[res], s=2, marker="o",
                    facecolors="none", edgecolors=GREY, linewidths=0.3, label="Resolvable")
    axes[1].scatter(sep[~res], d["dim_snr"].to_numpy()[~res], s=5, marker="x",
                    color="0.45", linewidths=0.6, label="Unresolvable")
    axes[1].axvline(fwhm, color=GREY, ls=LS[1], lw=0.9)
    axes[1].set_yscale("log")
    axes[1].set_xlabel(r"DID-DIM separation $s$/px"); axes[1].set_ylabel("DIM SNR")
    axes[1].legend(loc="lower right")
    style_ax(axes[1])
    fig.tight_layout(h_pad=1.0)
    save(fig, ROOT / "output/exp8_two_target_resolvability/fig_two_target")


# ---------------- exp4b: joint comparison (single panel bars + hatch) ----------------
def fig_exp4b():
    c = json.load(open(ROOT / "output/exp4b_joint_comparison/comparison.json", encoding="utf-8"))
    n = c["network_weighted_median_px"]
    cl = c["classical_constrained_psf_median_px"]
    regimes = [("sim", "sim-only"), ("real", "real-only"), ("joint", "joint (sim+real)")]
    hatches = ["", "//", ".."]
    x = np.arange(2); width = 0.26
    fig, ax = plt.subplots(figsize=(W, W * 0.82))
    for i, (key, lab) in enumerate(regimes):
        vals = [n.get(f"{key}_on_sim"), n.get(f"{key}_on_real")]
        ax.bar(x + (i - 1) * width, vals, width, facecolor="0.8", edgecolor=GREY,
               hatch=hatches[i], linewidth=0.7, label=lab)
        for xi, v in zip(x + (i - 1) * width, vals):
            ax.text(xi, v, f"{v:.3f}" if v < 0.1 else f"{v:.2f}", ha="center", va="bottom", fontsize=6)
    for j, te in enumerate(("sim", "real")):
        ax.hlines(cl[te], x[j] - 0.42, x[j] + 0.42, color=GREY, ls=LS[1], lw=1.0)
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(["test on SIM", "test on REAL"])
    ax.set_ylabel(r"Median centroid error $e$/px")
    ax.legend(loc="upper center", ncol=3, columnspacing=0.8, handlelength=1.3, fontsize=6)
    style_ax(ax)
    save(fig, ROOT / "output/exp4b_joint_comparison/fig_joint_compare")


if __name__ == "__main__":
    fig_exp0_error_vs_snr()
    fig_exp0_conditions()
    fig_exp9()
    fig_exp5()
    fig_exp7()
    fig_exp8()
    fig_exp4b()
    print("done")
