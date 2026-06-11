# DART/DRACO Image Simulator

Standalone scientific image simulator for small-body optical navigation,
small-target detection, and floating-point training-data generation. The
package is independent of the repository's existing `adsunet` implementation.

## Features

- adjustable scalar, sequence, and sweep exposures;
- full-frame floating-point simulation with multiple targets;
- fixed-pixel, pixel-trajectory, inertial-direction, template, and SPICE input;
- projected CSV or reproducible random star catalogs;
- integrated Gaussian, elliptical Gaussian, Moffat, Airy, and motion PSFs;
- photon, dark-current, read-noise, PRNU, hot-pixel, column-FPN, row-FPN, and
  dual-readout half-frame response;
- float32 FITS, 8-bit PNG, 16-bit TIFF, target truth, and star truth;
- Python API, `dart-sim` CLI, and Streamlit scientific workbench.

## Install

```powershell
cd dart_image_simulator
python -m pip install -e ".[gui,spice]"
```

## Quick Start

```powershell
dart-sim validate-config configs/short_exposure.yaml
dart-sim simulate --config configs/short_exposure.yaml --output-dir output/short
dart-sim inspect output/short/fits/frame_0000.fits
streamlit run app.py
```

Python:

```python
from dart_sim import Simulator, prepare_config
from dart_sim.io import write_run

config = prepare_config("configs/long_exposure_90ms.yaml")
result = Simulator(config).run()
write_run(result, "output/long_90ms")
```

## Input Modes

| Mode | Main input | Typical use |
|---|---|---|
| `direct` | pixel coordinates and electrons | controlled algorithm tests |
| `physical` | optics, detector, magnitude | physical sensitivity studies |
| `preset` | supplied YAML | reproducible examples |
| `template` | FITS metadata | match a real camera product |
| `spice` | SPK/CK/FK/IK/SCLK/LSK kernels | mission geometry and attitude |

The projected catalog CSV schema is:

```csv
name,x,y,apparent_magnitude
TYC-0001,132.25,87.75,10.8
```

## Outputs

Each run writes:

```text
run/
|-- fits/frame_0000.fits
|-- images/frame_0000.png
|-- images/frame_0000.tiff
|-- truth/targets.csv
|-- truth/stars.csv
`-- summary.json
```

FITS is the scientific product. PNG and TIFF are display products with a
percentile stretch and must not be used as radiometric truth.

## SPICE Preflight

```powershell
python tools/spice_preflight.py --meta-kernel path/to/mission.tm
python examples/simulate_spice_scene.py --config configs/spice_multi_target.yaml
```

The preflight reports every resolved and missing kernel before SpiceyPy is
asked to load the meta-kernel.

## Verification

```powershell
python -m pytest tests -q
python examples/simulate_short_exposure.py
python examples/simulate_full_frame_90ms.py --reference-fits path/to/reference.fits
python examples/compare_psf_models.py
```

The calibrated 90.003543 ms preset is matched to the supplied DART frame by
robust noise, row/column medians, sparse bright pixels, and gross morphology.
It is a parameterized simulator, not a pixel-copying reproduction.

Detailed Chinese documentation is in
[`docs/USER_MANUAL_zh.md`](docs/USER_MANUAL_zh.md).

## License

BSD-3-Clause. See `LICENSE`.
