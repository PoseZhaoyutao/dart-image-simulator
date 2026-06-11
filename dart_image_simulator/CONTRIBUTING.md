# Contributing

1. Keep `dart_sim` independent from `adsunet`.
2. Add tests for public behavior and scientific conventions.
3. Preserve float truth until the explicit detector/output stage.
4. Document coordinate frame, unit, exposure, and random seed assumptions.
5. Run `python -m pytest tests -q` before submitting a change.
6. Do not commit mission kernels or proprietary catalogs; document download
   and checksum procedures instead.

Public APIs require docstrings. New PSF or detector models should include a
normalization test, deterministic-seed test, and one example configuration.
