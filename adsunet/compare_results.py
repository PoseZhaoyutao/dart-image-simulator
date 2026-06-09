from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare ADS-DART-UNet experiments with PSF baseline.")
    parser.add_argument("--baseline-csv", default="output/raw_cal_point_accuracy/method_summary.csv")
    parser.add_argument("--ads-root", default="output/adsunet")
    parser.add_argument("--output-dir", default="output/adsunet")
    return parser.parse_args()


def _read_ads_summaries(root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(root.rglob("evaluation_summary.csv")):
        df = pd.read_csv(path)
        if df.empty:
            continue
        row = df.iloc[0].to_dict()
        rel = path.relative_to(root).parent.as_posix()
        row["experiment"] = rel if rel != "." else "smoke_default"
        row["family"] = "ADS-DART-UNet"
        rows.append(row)
    return pd.DataFrame(rows)


def _read_psf_baseline(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    row = df[df["method"] == "raw_psf_current"].iloc[0].to_dict()
    row["experiment"] = "raw_psf_current"
    row["family"] = "Traditional PSF"
    return pd.DataFrame([row])


def _style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    })


def _save_pub(fig: mpl.figure.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")


def plot_comparison(best: pd.DataFrame, output_dir: Path) -> None:
    _style()
    metrics = [
        ("err_px_median", "Median"),
        ("err_px_rmse", "RMSE"),
        ("err_px_p95", "95th pct."),
    ]
    labels = best["display_label"].tolist()
    color_map = {
        "Traditional PSF": "#6C757D",
        "ADS weighted": "#7FB3D5",
        "ADS best local-IWC": "#2B6F9E",
    }
    colors = [color_map.get(label, "#3A7CA5") for label in labels]

    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    x = np.arange(len(metrics))
    width = 0.34
    offsets = np.linspace(-width, width, len(labels))

    for idx, (_, row) in enumerate(best.iterrows()):
        values = [float(row[key]) for key, _ in metrics]
        bars = ax.bar(
            x + offsets[idx],
            values,
            width=width,
            color=colors[idx],
            edgecolor="white",
            linewidth=0.6,
            label=labels[idx],
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.025,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylabel("Pixel error (px)")
    ax.set_ylim(0, max(best["err_px_p95"].max() * 1.22, 1.0))
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", ncol=1)
    ax.set_title("ADS-DART-UNet improves median/RMSE while retaining a wider tail", loc="left", pad=8)
    ax.text(
        0.0,
        -0.28,
        "DART/DRACO point-target subset, n=96 frames with reference coordinates; lower is better.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7,
        color="#4B5563",
    )
    fig.tight_layout()
    _save_pub(fig, output_dir / "adsunet_vs_psf_metrics")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline = _read_psf_baseline(Path(args.baseline_csv))
    ads = _read_ads_summaries(Path(args.ads_root))
    all_results = pd.concat([baseline, ads], ignore_index=True, sort=False)
    all_results = all_results.sort_values(["family", "err_px_rmse", "err_px_median"])
    all_path = output_dir / "adsunet_vs_psf_all_results.csv"
    all_results.to_csv(all_path, index=False)

    best_ads = ads.sort_values(["err_px_rmse", "err_px_median"]).iloc[[0]].copy()
    weighted = ads[ads["experiment"].str.endswith("weighted")].head(1).copy()
    selected = pd.concat([baseline, weighted, best_ads], ignore_index=True, sort=False)
    selected["display_label"] = selected["experiment"].replace({
        "raw_psf_current": "Traditional PSF",
        "pseudo_e40/weighted": "ADS weighted",
        str(best_ads.iloc[0]["experiment"]): "ADS best local-IWC",
    })
    selected_path = output_dir / "adsunet_vs_psf_selected_results.csv"
    selected.to_csv(selected_path, index=False)
    plot_comparison(selected, output_dir)

    print(f"all_results={all_path}")
    print(f"selected_results={selected_path}")
    print(f"figure={output_dir / 'adsunet_vs_psf_metrics.png'}")


if __name__ == "__main__":
    main()
