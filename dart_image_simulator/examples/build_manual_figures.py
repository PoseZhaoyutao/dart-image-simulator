"""Generate the manual figures into the committed ``docs/figures/`` directory.

Produces a pipeline/architecture diagram, a real simulated star-map example
(bundled projected catalog + SNR-gated target), and a layered detector-product
triptych, then copies any pre-rendered real figures (GUI, SNR heatmap, PSF
models, RAW denoising) alongside them so the manual is fully self-contained.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

PKG = Path(__file__).resolve().parents[1]
FIG = PKG / "docs" / "figures"
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from dart_sim.services import simulate  # noqa: E402

# Use a CJK-capable font so Chinese labels render in the figures.
for _candidate in (r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\msyh.ttc"):
    if Path(_candidate).is_file():
        font_manager.fontManager.addfont(_candidate)
        plt.rcParams["font.sans-serif"] = [
            font_manager.FontProperties(fname=_candidate).get_name()
        ]
        break
plt.rcParams["axes.unicode_minus"] = False


def _box(ax, xy, w, h, text, fc, tc="#182126", fs=10):
    ax.add_patch(
        FancyBboxPatch(
            xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.04",
            linewidth=1.2, edgecolor="#33414a", facecolor=fc,
        )
    )
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, wrap=True)


def _arrow(ax, p0, p1):
    ax.add_patch(
        FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=14,
                        linewidth=1.3, color="#33414a")
    )


def pipeline_diagram(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    _box(ax, (3.0, 5.3), 4.0, 0.7,
         "任务 / 仪器 / 场景配置\nYAML · Python · Streamlit GUI", "#cedffe", fs=10)
    _box(ax, (0.4, 3.5), 4.1, 1.2,
         "正向成像仿真管线\n星表 · 目标 · SPICE · PSF · 曝光积分", "#d8ece0", fs=10)
    _box(ax, (5.5, 3.5), 4.1, 1.2,
         "真实 RAW 恢复管线\n标定 · 条纹 · 背景 · 保星去噪", "#f6e2cf", fs=10)
    _box(ax, (2.2, 2.0), 5.6, 1.0,
         "共享核心：相机 · 光学 · 光度/SNR · PSF · 探测器链 · 浮点真值", "#ffe9a8", fs=10)
    _box(ax, (2.2, 0.7), 5.6, 0.9,
         "FITS · 浮点真值清单 · 显示图 · 质量统计  →  Python API · CLI(dart-sim) · GUI",
         "#e6e8f0", fs=9.5)
    _arrow(ax, (5.0, 5.3), (2.6, 4.7))
    _arrow(ax, (5.0, 5.3), (7.4, 4.7))
    _arrow(ax, (2.6, 3.5), (4.0, 3.0))
    _arrow(ax, (7.4, 3.5), (6.0, 3.0))
    _arrow(ax, (5.0, 2.0), (5.0, 1.6))
    ax.set_title("天基图像仿真：共享核心 + 双管线架构", fontsize=12, color="#182126")
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _stretch(img: np.ndarray):
    finite = img[np.isfinite(img)]
    return np.percentile(finite, [1.0, 99.5])


def starmap_figure(path: Path) -> None:
    result = simulate(
        str(PKG / "configs" / "dart_projected_starfield.yaml")).data["result"]
    frame = result.frames[0]
    img = frame.detector_float
    lo, hi = _stretch(img)
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    ax.imshow(img, cmap="gray", origin="upper", vmin=lo, vmax=hi)
    n_star = n_tgt = 0
    for t in frame.targets:
        if not getattr(t, "rendered", True):
            continue
        if t.kind == "star":
            ax.add_patch(plt.Circle((t.x, t.y), 9, fill=False, color="#5fd0d6", lw=0.8))
            n_star += 1
        else:
            ax.plot(t.x, t.y, "+", ms=16, mew=1.8, color="#ffd166")
            ax.text(t.x + 10, t.y + 10, t.name, color="#ffd166", fontsize=9)
            n_tgt += 1
    ax.set_xlabel("x / pixel")
    ax.set_ylabel("y / pixel")
    ax.set_title(
        f"仿真星图示例：预置投影星表（{n_star} 颗可见星）+ 目标（{n_tgt}），"
        f"按 SNR 判定可见性", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def detector_products_figure(path: Path) -> None:
    result = simulate(
        str(PKG / "configs" / "dart_projected_starfield.yaml")).data["result"]
    frame = result.frames[0]
    products = [
        ("scene_float\n理想电子场景", frame.scene_float, "electron"),
        ("detector_float\n含噪未量化 DN", frame.detector_float, "DN"),
        ("raw_dn\n量化权威 RAW", frame.raw_dn.astype(float), "DN"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4))
    for ax, (title, im, unit) in zip(axes, products):
        lo, hi = _stretch(im)
        m = ax.imshow(im, cmap="gray", origin="upper", vmin=lo, vmax=hi)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(m, ax=ax, fraction=0.046, pad=0.04, label=unit)
    fig.suptitle("分层科学产品：理想真值 → 含噪浮点 → 量化 RAW", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    pipeline_diagram(FIG / "pipeline.png")
    starmap_figure(FIG / "starmap_example.png")
    detector_products_figure(FIG / "detector_products.png")

    out = PKG.parent / "output"
    copies = {
        "gui_workbench.png": out / "dart_image_simulator_examples/gui_validation/desktop_result.png",
        "snr_heatmap.png": out / "dart_image_simulator_observability/snr_heatmap.png",
        "psf_models.png": out / "dart_image_simulator_examples/psf_comparison/psf_models.png",
        "raw_denoised.png": out / "dart_image_simulator_raw/reference_2022_240/estimates/denoised_estimate.png",
    }
    for name, src in copies.items():
        if src.is_file():
            shutil.copy(src, FIG / name)
            print(f"copied {name}")
        else:
            print(f"[warn] missing source for {name}: {src}")
    print(f"figures written to {FIG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
