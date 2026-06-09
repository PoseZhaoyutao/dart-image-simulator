from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits


ARCMIN_TO_URAD = 1.0 / 206264.80624709636 * 1.0e6
ARCSEC_TO_URAD = 4.84813681109536

METHOD_LABELS = {
    "candidate_center": "Candidate box",
    "network_weighted": "Network weighted",
    "network_peak": "Network peak",
    "network_local_iwc": "Network local IWC",
    "raw_quadratic_peak": "Raw quadratic peak",
    "psf_current": "PSF fit",
    "raw_iwc": "Raw IWC",
    "raw_moment": "Raw moment",
    "raw_threshold_centroid": "Threshold centroid",
}

COLORS = {
    "candidate": "#A8A8A8",
    "network_noaug": "#B4C0E4",
    "network_shift": "#0F4D92",
    "traditional": "#7884B4",
    "quadratic": "#E4CCD8",
    "grid": "#D8D8D8",
    "ink": "#272727",
    "muted": "#606060",
    "test": "#B64342",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create publication-style comparison figures for raw-patch centroid experiments."
    )
    parser.add_argument("--root", default="output/adsunet_raw_patch_full")
    parser.add_argument("--noaug-eval", default="eval_adsunet_raw_sigma1_e40")
    parser.add_argument("--shift-eval", default="eval_adsunet_raw_sigma1_shift16_e40")
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def apply_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def read_summary(root: Path, eval_name: str, experiment: str) -> pd.DataFrame:
    path = root / eval_name / "raw_centroid_summary.csv"
    df = pd.read_csv(path)
    df["experiment"] = experiment
    df["display_method"] = df["method"].map(METHOD_LABELS).fillna(df["method"])
    return df


def candidate_summary(root: Path) -> pd.DataFrame:
    test = pd.read_csv(root / "test_manifest.csv")
    pixscale = test["pixscale_arcsec"].astype(float).fillna(1.02)
    err_px = test["candidate_err_px"].astype(float)
    err_arcsec = err_px * pixscale
    err_urad = err_arcsec * ARCSEC_TO_URAD
    return pd.DataFrame([{
        "method": "candidate_center",
        "n": len(test),
        "err_px_mean": float(err_px.mean()),
        "err_px_median": float(err_px.median()),
        "err_px_rmse": float(np.sqrt(np.mean(np.square(err_px)))),
        "err_px_p95": float(err_px.quantile(0.95)),
        "err_arcsec_median": float(err_arcsec.median()),
        "err_arcsec_rmse": float(np.sqrt(np.mean(np.square(err_arcsec)))),
        "err_arcsec_p95": float(err_arcsec.quantile(0.95)),
        "err_urad_median": float(err_urad.median()),
        "err_urad_rmse": float(np.sqrt(np.mean(np.square(err_urad)))),
        "err_urad_p95": float(err_urad.quantile(0.95)),
        "experiment": "candidate",
        "display_method": "Candidate box",
    }])


def split_candidate_audit(root: Path) -> pd.DataFrame:
    rows = []
    for split in ["train", "val", "test"]:
        df = pd.read_csv(root / f"{split}_manifest.csv")
        err = df["candidate_err_px"].astype(float)
        rows.append({
            "split": split,
            "n": len(df),
            "candidate_err_px_median": float(err.median()),
            "candidate_err_px_rmse": float(np.sqrt(np.mean(np.square(err)))),
            "candidate_err_px_p95": float(err.quantile(0.95)),
            "label_x_median": float(df["label_x"].astype(float).median()),
            "label_y_median": float(df["label_y"].astype(float).median()),
        })
    return pd.DataFrame(rows)


def make_range_snr_summary(root: Path, shift_eval: str) -> pd.DataFrame:
    manifest = pd.read_csv(root / "test_manifest.csv")
    per_frame = pd.read_csv(root / shift_eval / "raw_centroid_per_frame.csv")
    keep = manifest[["stem", "range_km", "snr"]].copy()
    keep["range_bin"] = pd.qcut(keep["range_km"].astype(float), q=3, labels=["near", "mid", "far"])
    keep["snr_bin"] = pd.qcut(keep["snr"].astype(float), q=3, labels=["low", "mid", "high"])
    joined = per_frame.merge(keep, on="stem", how="left")
    selected = joined[joined["method"].isin(["network_weighted", "raw_quadratic_peak", "psf_current"])]
    grouped = selected.groupby(["method", "range_bin", "snr_bin"], observed=True)
    return grouped.agg(
        n=("err_px", "size"),
        err_px_median=("err_px", "median"),
        err_px_rmse=("err_px", lambda s: float(np.sqrt(np.mean(np.square(s))))),
        err_px_p95=("err_px", lambda s: float(np.quantile(s, 0.95))),
        err_urad_median=("err_urad", "median"),
        err_urad_rmse=("err_urad", lambda s: float(np.sqrt(np.mean(np.square(s))))),
        err_urad_p95=("err_urad", lambda s: float(np.quantile(s, 0.95))),
    ).reset_index()


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.16,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        ha="left",
        va="bottom",
        color=COLORS["ink"],
    )


def plot_candidate_shift(ax: plt.Axes, root: Path) -> None:
    values = []
    labels = []
    palette = ["#D8D8D8", "#B4C0E4", "#F0C0CC"]
    for split in ["train", "val", "test"]:
        df = pd.read_csv(root / f"{split}_manifest.csv")
        values.append(df["candidate_err_px"].astype(float).to_numpy())
        labels.append(split)
    box = ax.boxplot(values, patch_artist=True, widths=0.55, showfliers=False)
    for patch, color in zip(box["boxes"], palette):
        patch.set_facecolor(color)
        patch.set_edgecolor(COLORS["ink"])
        patch.set_linewidth(0.7)
    for median in box["medians"]:
        median.set_color(COLORS["ink"])
        median.set_linewidth(1.0)
    for whisker in box["whiskers"]:
        whisker.set_color(COLORS["muted"])
        whisker.set_linewidth(0.7)
    for cap in box["caps"]:
        cap.set_color(COLORS["muted"])
        cap.set_linewidth(0.7)
    ax.set_xticks(np.arange(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Candidate error (px)")
    ax.set_title("Candidate-box shift is the main test-set mismatch", loc="left", pad=5)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    for idx, arr in enumerate(values, start=1):
        ax.text(
            idx,
            np.quantile(arr, 0.75) + 0.6,
            f"med {np.median(arr):.2f}",
            ha="center",
            va="bottom",
            fontsize=6,
            color=COLORS["muted"],
        )
    panel_label(ax, "a")


def plot_leaderboard(ax: plt.Axes, all_results: pd.DataFrame) -> None:
    aug = all_results[
        (all_results["experiment"] == "shift16")
        & all_results["method"].isin([
            "network_weighted",
            "network_peak",
            "network_local_iwc",
            "raw_quadratic_peak",
            "psf_current",
            "raw_threshold_centroid",
        ])
    ].copy()
    candidate = all_results[all_results["method"] == "candidate_center"].copy()
    df = pd.concat([candidate, aug], ignore_index=True)
    df = df.sort_values("err_urad_median", ascending=True)
    colors = []
    for method in df["method"]:
        if method == "network_weighted":
            colors.append(COLORS["network_shift"])
        elif method.startswith("network"):
            colors.append(COLORS["network_noaug"])
        elif method == "raw_quadratic_peak":
            colors.append(COLORS["quadratic"])
        else:
            colors.append(COLORS["traditional"])
    y = np.arange(len(df))
    ax.barh(y, df["err_urad_median"], color=colors, edgecolor="white", linewidth=0.6)
    ax.errorbar(
        df["err_urad_median"],
        y,
        xerr=[
            np.zeros(len(df)),
            df["err_urad_p95"] - df["err_urad_median"],
        ],
        fmt="none",
        ecolor="#4D4D4D",
        elinewidth=0.8,
        capsize=2,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(df["display_method"])
    ax.invert_yaxis()
    ax.set_xlabel("Angular error (microrad), median with p95 whisker")
    ax.set_title("Shift-augmented network recovers part of the coarse-box error", loc="left", pad=5)
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    for yi, value in zip(y, df["err_urad_median"]):
        ax.text(value + 1.0, yi, f"{value:.1f}", va="center", ha="left", fontsize=6)
    panel_label(ax, "b")


def plot_network_shift_gain(ax: plt.Axes, all_results: pd.DataFrame) -> None:
    methods = ["network_weighted", "network_peak", "network_local_iwc"]
    x = np.arange(len(methods))
    width = 0.34
    noaug = all_results[(all_results["experiment"] == "no_aug") & all_results["method"].isin(methods)]
    shift = all_results[(all_results["experiment"] == "shift16") & all_results["method"].isin(methods)]
    noaug = noaug.set_index("method").loc[methods]
    shift = shift.set_index("method").loc[methods]
    ax.bar(
        x - width / 2,
        noaug["err_px_median"],
        width,
        label="No offset aug.",
        color=COLORS["network_noaug"],
        edgecolor="white",
        linewidth=0.6,
    )
    ax.bar(
        x + width / 2,
        shift["err_px_median"],
        width,
        label="Shift16 aug.",
        color=COLORS["network_shift"],
        edgecolor="white",
        linewidth=0.6,
    )
    for idx, method in enumerate(methods):
        before = float(noaug.loc[method, "err_px_median"])
        after = float(shift.loc[method, "err_px_median"])
        gain = 100.0 * (before - after) / before
        ax.text(idx, max(before, after) + 0.45, f"-{gain:.0f}%", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels(["weighted", "peak", "local IWC"], rotation=0)
    ax.set_ylabel("Median error (px)")
    ax.set_title("Offset augmentation reduces the network center prior", loc="left", pad=5)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right")
    panel_label(ax, "c")


def save_figure(fig: mpl.figure.Figure, stem: Path) -> None:
    for suffix, kwargs in [
        (".png", {"dpi": 450}),
        (".svg", {}),
        (".pdf", {}),
        (".tiff", {"dpi": 600}),
    ]:
        fig.savefig(stem.with_suffix(suffix), bbox_inches="tight", **kwargs)


def _normalize_image(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros_like(arr, dtype=np.float32)
    lo, hi = np.percentile(arr[finite], [1.0, 99.7])
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    out = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    out[~finite] = 0.0
    return out.astype(np.float32)


def _sample_rows(df: pd.DataFrame, count: int) -> pd.DataFrame:
    if len(df) <= count:
        return df
    idx = np.linspace(0, len(df) - 1, count).round().astype(int)
    return df.iloc[idx]


def _resolve_manifest_path(path_text: str, root: Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    for candidate in [Path.cwd() / path, root / path, root.parent / path]:
        if candidate.exists():
            return candidate
    return Path.cwd() / path


def plot_contact_sheet(root: Path, output_dir: Path) -> None:
    rows = []
    for split in ["train", "val", "test"]:
        df = pd.read_csv(root / f"{split}_manifest.csv")
        sample = _sample_rows(df, 4).copy()
        sample["contact_split"] = split
        rows.append(sample)
    sheet = pd.concat(rows, ignore_index=True)

    fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.4), facecolor="black")
    for ax, (_, row) in zip(axes.flat, sheet.iterrows()):
        image_path = _resolve_manifest_path(row["image_fits"], root)
        image = _normalize_image(fits.getdata(image_path))
        ax.imshow(image, cmap="gray", origin="upper", interpolation="nearest")
        gt_x = float(row["label_x"])
        gt_y = float(row["label_y"])
        cand_x = float(row["candidate_x"]) - float(row["origin_x"])
        cand_y = float(row["candidate_y"]) - float(row["origin_y"])
        ax.scatter([cand_x], [cand_y], marker="+", s=54, linewidths=1.1, color="#22D7E6")
        ax.scatter([gt_x], [gt_y], marker="x", s=44, linewidths=1.1, color="#FF2AD4")
        ax.set_title(
            f"{row['contact_split']} | err {float(row['candidate_err_px']):.1f}px",
            color="white",
            fontsize=6.5,
            pad=3,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    for ax in axes.flat[len(sheet):]:
        ax.set_visible(False)
    handles = [
        plt.Line2D([0], [0], marker="+", color="#22D7E6", linestyle="none", markersize=7, label="candidate"),
        plt.Line2D([0], [0], marker="x", color="#FF2AD4", linestyle="none", markersize=6, label="GT label"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        labelcolor="white",
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle(
        "Raw patch QA: training boxes are centered, test boxes are offset",
        x=0.02,
        y=0.995,
        ha="left",
        color="white",
        fontsize=9,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    for suffix, kwargs in [
        (".png", {"dpi": 350}),
        (".svg", {}),
        (".pdf", {}),
    ]:
        fig.savefig(output_dir / f"raw_patch_contact_sheet{suffix}", bbox_inches="tight", facecolor=fig.get_facecolor(), **kwargs)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    output_dir = Path(args.output_dir) if args.output_dir else root / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    noaug = read_summary(root, args.noaug_eval, "no_aug")
    shift = read_summary(root, args.shift_eval, "shift16")
    candidate = candidate_summary(root)
    all_results = pd.concat([candidate, noaug, shift], ignore_index=True, sort=False)
    all_results.to_csv(output_dir / "raw_centroid_method_comparison.csv", index=False)

    audit = split_candidate_audit(root)
    audit.to_csv(output_dir / "candidate_shift_summary.csv", index=False)

    range_snr = make_range_snr_summary(root, args.shift_eval)
    range_snr.to_csv(output_dir / "raw_centroid_range_snr_summary.csv", index=False)

    apply_style()
    fig = plt.figure(figsize=(7.2, 4.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25], height_ratios=[1.0, 1.0])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_b = fig.add_subplot(gs[:, 1])
    plot_candidate_shift(ax_a, root)
    plot_network_shift_gain(ax_c, all_results)
    plot_leaderboard(ax_b, all_results)
    fig.suptitle(
        "Raw star-field patch centroiding under dynamic candidate-box error",
        x=0.01,
        y=1.02,
        ha="left",
        fontsize=9,
        fontweight="bold",
        color=COLORS["ink"],
    )
    save_figure(fig, output_dir / "raw_centroid_candidate_shift_comparison")
    plt.close(fig)
    plot_contact_sheet(root, output_dir)

    print(f"method_comparison={output_dir / 'raw_centroid_method_comparison.csv'}")
    print(f"candidate_shift={output_dir / 'candidate_shift_summary.csv'}")
    print(f"range_snr={output_dir / 'raw_centroid_range_snr_summary.csv'}")
    print(f"figure={output_dir / 'raw_centroid_candidate_shift_comparison.png'}")
    print(f"contact_sheet={output_dir / 'raw_patch_contact_sheet.png'}")


if __name__ == "__main__":
    main()
