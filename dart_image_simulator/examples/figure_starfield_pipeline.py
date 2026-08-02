"""Star-field simulation pipeline showcase (float-truth backend).

Three panels that re-state the underlying algorithm end to end:

  A. SNR(magnitude, exposure) heat map with the detection contour -- the rule
     that decides whether a Gaia star is rendered.
  B. Exposure -> noise: robust background sigma vs exposure time, for the
     DART-calibrated sensor (FPN/read floor) and an ideal low-noise sensor
     (almost no noise at very short exposure).
  C. Time-series trailing / smear: the same moving target at 1 ms vs 100 ms;
     intra-exposure integration produces a streak whose length ~ rate*exposure.

Run:
    python examples/figure_starfield_pipeline.py
Writes output/backend_showcase/starfield_pipeline.png
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

PKG = Path(__file__).resolve().parents[1]
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

for _fp in (r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\msyh.ttc"):
    if Path(_fp).exists():
        font_manager.fontManager.addfont(_fp)
        plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=_fp).get_name()]
        break
plt.rcParams["axes.unicode_minus"] = False

from dart_sim import Simulator, prepare_config
from dart_sim.detector import simulate_detector_products
from dart_sim.snr import magnitude_exposure_grid


def _robust_sigma(arr: np.ndarray) -> float:
    med = np.median(arr)
    return float(1.4826 * np.median(np.abs(arr - med)))


def panel_a(ax):
    cfg = prepare_config(str(PKG / "configs" / "long_exposure_90ms.yaml"))
    mags = np.linspace(4, 16, 60)
    exps = np.geomspace(1e-3, 0.2, 60)  # 1 ms .. 200 ms
    grid = magnitude_exposure_grid(mags, exps, cfg.optics, cfg.detector, cfg.observability)
    thr = cfg.observability.detection_threshold_snr
    im = ax.pcolormesh(mags, exps * 1000.0, np.log10(np.clip(grid, 1e-3, None)),
                       shading="auto", cmap="viridis")
    cs = ax.contour(mags, exps * 1000.0, grid, levels=[thr], colors="white", linewidths=2)
    ax.clabel(cs, fmt=f"SNR={thr:g}", fontsize=9)
    ax.set_yscale("log")
    ax.set_xlabel("目标星等 (mag)")
    ax.set_ylabel("曝光时间 / ms")
    ax.set_title("A. SNR(星等, 曝光) 热力图 — 白线为渲染判据 (SNR≥5)")
    plt.colorbar(im, ax=ax, label="log10(SNR)")


def panel_b(ax):
    dart = prepare_config(str(PKG / "configs" / "long_exposure_90ms.yaml")).detector
    clean = prepare_config({
        "dimensions": [128, 128], "exposure_ms": 10,
        "detector": {"gain_e_per_dn": 4.0, "read_noise_e": 2.0,
                     "dark_current_e_per_s": 0.02, "bias_dn": 0.0,
                     "saturation_dn": 4095},
        "targets": [{"name": "t", "model": "fixed_pixel", "x": 64, "y": 64,
                     "signal_electrons": 1.0}],
    }).detector
    exps = np.geomspace(1e-4, 0.2, 24)  # 0.1 ms .. 200 ms
    shape = (128, 128)
    for det, color, label in ((dart, "#c54f36", "DART 标定传感器 (FPN/读出底噪)"),
                              (clean, "#1f9d55", "理想低噪声传感器")):
        sig = []
        for e in exps:
            prod = simulate_detector_products(np.zeros(shape), float(e), det, seed=7)
            sig.append(_robust_sigma(prod.detector_float))
        ax.plot(exps * 1000.0, sig, "o-", color=color, lw=2, ms=4, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("曝光时间 / ms")
    ax.set_ylabel("背景鲁棒噪声 σ / DN")
    ax.set_title("B. 曝光越短噪声越小；理想传感器极短曝光几乎无噪点")
    ax.grid(alpha=0.3); ax.legend()


def _moving_target_image(exposure_ms: float, rate_px_s: float) -> np.ndarray:
    cfg = prepare_config({
        "dimensions": [96, 96], "exposure_ms": exposure_ms, "seed": 3,
        "timeline": {"start_epoch_utc": "2022-09-26T23:14:00Z",
                     "integration_samples": 21},
        "detector": {"gain_e_per_dn": 4.0, "read_noise_e": 2.0,
                     "dark_current_e_per_s": 0.02, "bias_dn": 0.0,
                     "saturation_dn": 60000},
        "psf": {"model": "gaussian_integrated", "sigma_px": 1.1},
        "targets": [{"name": "M", "model": "fixed_pixel", "x": 20.0, "y": 48.0,
                     "signal_electrons_per_s": 4.0e5,
                     "velocity_x_px_s": rate_px_s,
                     "reference_epoch_utc": "2022-09-26T23:14:00Z"}],
    })
    return Simulator(cfg).run().frames[0].detector_float


def panel_c(ax_short, ax_long):
    rate = 300.0  # px/s
    short = _moving_target_image(1.0, rate)    # 1 ms  -> ~0.3 px smear
    long = _moving_target_image(100.0, rate)   # 100 ms -> ~30 px streak
    for ax, img, ms in ((ax_short, short, 1.0), (ax_long, long, 100.0)):
        lo, hi = np.percentile(img, [1, 99.8])
        ax.imshow(img, cmap="magma", vmin=lo, vmax=hi, origin="upper")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"曝光 {ms:g} ms · 拖尾≈{rate*ms/1000:.1f}px", fontsize=10)


def main() -> Path:
    out_dir = PKG / "output" / "backend_showcase"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "starfield_pipeline.png"
    fig = plt.figure(figsize=(13.5, 9.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.3, wspace=0.25)
    panel_a(fig.add_subplot(gs[0, 0]))
    panel_b(fig.add_subplot(gs[0, 1]))
    sub = gs[1, :].subgridspec(1, 2, wspace=0.1)
    ax_short = fig.add_subplot(sub[0, 0]); ax_long = fig.add_subplot(sub[0, 1])
    panel_c(ax_short, ax_long)
    fig.text(0.5, 0.485, "C. 时序拖尾 / 条纹 (smear)：拖尾长度 ≈ 角速度 × 曝光时间",
             ha="center", fontsize=12)
    fig.suptitle("星图仿真底层算法：SNR 渲染判据 · 曝光-噪声关系 · 时序拖尾", fontsize=14, y=0.997)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()
