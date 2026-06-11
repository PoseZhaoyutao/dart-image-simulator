from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fits")
    args = parser.parse_args()
    with fits.open(args.fits) as hdul:
        image = np.asarray(hdul[0].data, dtype=float)
        print(repr(hdul[0].header))
    lo, hi = np.percentile(image[np.isfinite(image)], [1, 99.9])
    plt.imshow(image, cmap="gray", vmin=lo, vmax=hi)
    plt.colorbar(label="DN")
    plt.show()


if __name__ == "__main__":
    main()
