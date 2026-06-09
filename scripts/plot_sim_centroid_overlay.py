from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from astropy.io import fits

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot qualitative centroid overlays for simulated DART crops.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--per-frame", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def display_image(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float64)
    valid = np.isfinite(arr) & (arr >= 0.0) & (arr < 4095.0)
    if not bool(valid.any()):
        return np.zeros_like(arr, dtype=np.float32)
    lo, hi = np.percentile(arr[valid], [1.0, 99.8])
    if hi <= lo:
        hi = lo + 1.0
    out = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    out[~valid] = 0.0
    return out.astype(np.float32)


def select_rows(manifest: pd.DataFrame) -> pd.DataFrame:
    picks = []
    for suffix in ("did", "dim"):
        sub = manifest[manifest["stem"].str.endswith(f"_{suffix}")].copy().sort_values("snr")
        if sub.empty:
            continue
        mid = len(sub) // 2
        picks.append(pd.concat([sub.head(3), sub.iloc[mid:mid + 3], sub.tail(3)]))
    if not picks:
        return manifest.head(12)
    return pd.concat(picks).drop_duplicates("stem").head(12)


def main() -> int:
    args = parse_args()
    manifest = pd.read_csv(args.manifest)
    per_frame = pd.read_csv(args.per_frame)
    methods = ["single_gaussian_psf", "adsunet_weighted"]
    pred = per_frame[per_frame["method"].isin(methods)].pivot(
        index="stem",
        columns="method",
        values=["pred_x", "pred_y"],
    )
    rows = select_rows(manifest)

    fig, axes = plt.subplots(3, 4, figsize=(9.6, 7.2), constrained_layout=True)
    axes = axes.ravel()
    for ax, row in zip(axes, rows.to_dict("records")):
        image = fits.getdata(row["image_fits"]).astype(np.float32)
        ax.imshow(display_image(image), cmap="magma", origin="upper", interpolation="nearest")

        origin_x = float(row["origin_x"])
        origin_y = float(row["origin_y"])
        gt_x = float(row["gt_x"]) - origin_x
        gt_y = float(row["gt_y"]) - origin_y
        cand_x = float(row["candidate_x"]) - origin_x
        cand_y = float(row["candidate_y"]) - origin_y
        ax.scatter([gt_x], [gt_y], marker="+", s=70, c="#59D36E", linewidths=1.6, label="GT")
        ax.scatter([cand_x], [cand_y], marker="o", s=38, facecolors="none", edgecolors="#FFE15B", linewidths=1.2, label="Candidate")

        stem = row["stem"]
        if stem in pred.index:
            for method, color, label in [
                ("single_gaussian_psf", "#2BD6FF", "PSF"),
                ("adsunet_weighted", "#FF6FB1", "ADSUNet"),
            ]:
                try:
                    px = float(pred.loc[stem, ("pred_x", method)]) - origin_x
                    py = float(pred.loc[stem, ("pred_y", method)]) - origin_y
                except Exception:
                    continue
                ax.scatter([px], [py], marker="x", s=46, c=color, linewidths=1.3, label=label)

        ax.set_title(f"{row['target']} SNR={float(row['snr']):.1f}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

    for ax in axes[len(rows):]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.03), frameon=False)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=240, bbox_inches="tight")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
