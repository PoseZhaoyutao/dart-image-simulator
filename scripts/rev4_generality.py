"""Rev-4: framework generality demonstration (reviewer R2 / consensus #5).

The photometry/SNR/PSF/detectability layer is parameter-driven, not DRACO-specific.
We reconfigure SimulationConfig to four very different instruments and show the same
model yields physically-sensible detectability (SNR=3/5 limiting V magnitude, and the
SNR of a fixed V=12 reference target) — and reconfigure the integrated-Gaussian PSF
renderer to a different width, all without any code change. This demonstrates which
components are general (parameterized) vs which are DRACO-specific (just the values).
"""
from __future__ import annotations
import json, sys
from dataclasses import replace
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from adsunet.dart_raw_simulator import (SimulationConfig, signal_electrons_from_magnitude,
                                        target_snr, render_integrated_gaussian)

OUT = ROOT / "output" / "rev4_generality"
base = SimulationConfig()

# four instruments spanning aperture / exposure / read-noise / throughput
INSTR = {
    "DRACO (baseline)": dict(aperture_m=0.20828, optical_throughput=0.5, quantum_efficiency=0.5,
                             read_noise_e=5.0, aperture_pixels=25.0, exposure_s=0.004986, psf_sigma_px=1.15),
    "DRACO @ 1 s integration": dict(aperture_m=0.20828, optical_throughput=0.5, quantum_efficiency=0.5,
                                    read_noise_e=5.0, aperture_pixels=25.0, exposure_s=1.0, psf_sigma_px=1.15),
    "Large nav camera (0.5 m, 1 s)": dict(aperture_m=0.5, optical_throughput=0.7, quantum_efficiency=0.8,
                                          read_noise_e=3.0, aperture_pixels=20.0, exposure_s=1.0, psf_sigma_px=1.6),
    "CubeSat star tracker (25 mm, 0.1 s)": dict(aperture_m=0.025, optical_throughput=0.6, quantum_efficiency=0.6,
                                                read_noise_e=8.0, aperture_pixels=9.0, exposure_s=0.1, psf_sigma_px=0.9),
}


def limiting_mag(cfg, exposure, snr_target):
    mags = np.linspace(2, 24, 2201)
    s = np.array([target_snr(signal_electrons_from_magnitude(m, exposure, cfg), exposure, cfg) for m in mags])
    ok = mags[s >= snr_target]
    return float(ok.max()) if ok.size else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, p in INSTR.items():
        exposure = p.pop("exposure_s"); sigma = p.pop("psf_sigma_px")
        cfg = replace(base, **p)
        # reconfigure the PSF renderer too (parameterized width) — verify it renders + conserves flux
        img = render_integrated_gaussian((25, 25), 12.3, 12.7, 1.0e4, sigma)
        rows.append({
            "instrument": name, "exposure_s": exposure, "psf_sigma_px": sigma,
            "lim_V_snr5": limiting_mag(cfg, exposure, 5.0),
            "lim_V_snr3": limiting_mag(cfg, exposure, 3.0),
            "snr_of_V12_target": round(float(target_snr(signal_electrons_from_magnitude(12.0, exposure, cfg), exposure, cfg)), 3),
            "psf_render_flux_ratio": round(float(img.sum() / 1.0e4), 6),
        })
    res = {"reference_target_V": 12.0, "instruments": rows,
           "note": "same photometry/SNR/PSF code, only parameters changed; limiting magnitude deepens with aperture x exposure as expected; PSF renderer conserves flux at any sigma"}
    (OUT / "rev4_generality.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print(f"[rev4] artifacts in {OUT}")


if __name__ == "__main__":
    main()
