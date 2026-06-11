from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from dart_sim.models import PSFConfig
from dart_sim.psf import render_psf


def main():
    output = Path("output/dart_image_simulator_examples/psf_comparison")
    output.mkdir(parents=True, exist_ok=True)
    configs = [
        PSFConfig(model="gaussian_integrated", sigma_px=1.15),
        PSFConfig(model="gaussian_elliptical", sigma_x_px=1.6, sigma_y_px=0.8, angle_deg=30),
        PSFConfig(model="moffat", alpha_px=1.2, beta=3.5),
        PSFConfig(model="airy", sigma_px=1.2),
        PSFConfig(model="motion", sigma_px=1.0, motion_dx_px=5, motion_dy_px=1),
    ]
    fig, axes = plt.subplots(1, len(configs), figsize=(14, 3))
    for ax, config in zip(axes, configs):
        image = render_psf((41, 41), (20.25, 20.75), 1, config)
        ax.imshow(np.log10(image + 1e-8), cmap="magma")
        ax.set_title(config.model.replace("_", "\n"), fontsize=8)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(output / "psf_models.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
