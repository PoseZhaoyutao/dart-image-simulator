"""Rev-2: Gaia DR3 injection control experiment (reviewer R1#1 / consensus #1).

Queries Gaia DR3 over the DRACO terminal-269 window FOV, converts G->Johnson V,
computes each star's signal electrons and aperture SNR at the 4.99 ms exposure with
the paper's photometry model, and reports: in-FOV yield, SNR distribution, fraction
above SNR=3, the single-frame SNR=5 limiting magnitude, AND the collective
(stacked) faint-star background per pixel vs read noise — the second-order effect
the reviewer asked about. Confirms (or refutes) the exposure-limited conclusion.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from adsunet.dart_raw_simulator import SimulationConfig, signal_electrons_from_magnitude, target_snr

OUT = ROOT / "output" / "rev2_gaia_injection"
EXPOSURE = 0.004985619           # DRACO terminal exposure (s)
BORE = (307.554, -17.562)        # terminal-269 start boresight (deg)
FOV_RADIUS_DEG = 0.10            # ~ DRACO 512-window FOV (0.145 deg square)


def g_to_v(g, bp_rp):
    """Gaia DR3 G -> Johnson-Cousins V (Riello et al. 2021, valid -0.5<BP-RP<5)."""
    c = np.where(np.isfinite(bp_rp), bp_rp, 0.8)
    gV = -0.02704 + 0.01424 * c - 0.2156 * c**2 + 0.01426 * c**3   # G - V
    return g - gV


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = SimulationConfig()
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astroquery.gaia import Gaia
    Gaia.MAIN_GAIA_TABLE = "gaiadr3.gaia_source"
    Gaia.ROW_LIMIT = -1
    job = Gaia.cone_search_async(SkyCoord(BORE[0], BORE[1], unit="deg"), radius=FOV_RADIUS_DEG * u.deg)
    t = job.get_results()
    g = np.asarray(t["phot_g_mean_mag"], float)
    bp = np.asarray(t["phot_bp_mean_mag"], float)
    rp = np.asarray(t["phot_rp_mean_mag"], float)
    g = g[np.isfinite(g)]
    V = g_to_v(np.asarray(t["phot_g_mean_mag"], float), np.asarray(t["phot_bp_mean_mag"], float) - np.asarray(t["phot_rp_mean_mag"], float))
    V = V[np.isfinite(V)]

    Ne = np.array([signal_electrons_from_magnitude(float(m), EXPOSURE, cfg) for m in V])
    snr = np.array([target_snr(float(s), EXPOSURE, cfg) for s in Ne])

    # single-frame SNR=5 limiting magnitude (same as exp7, in V)
    mags = np.linspace(4, 22, 1801)
    snr_curve = np.array([target_snr(signal_electrons_from_magnitude(m, EXPOSURE, cfg), EXPOSURE, cfg) for m in mags])
    lim5 = float(mags[snr_curve >= 5.0].max()) if (snr_curve >= 5.0).any() else None

    # stacked faint background: total electrons / window pixels vs read noise
    win_pix = 512 * 512
    total_e = float(np.sum(Ne))
    bg_per_pix = total_e / win_pix
    read_var = float(cfg.read_noise_e) ** 2

    res = {
        "boresight_deg": BORE, "fov_radius_deg": FOV_RADIUS_DEG, "exposure_s": EXPOSURE,
        "gaia_in_fov": int(V.size),
        "tycho2_reference": {"in_fov_per_300_frames": 216, "mean_per_frame": 0.72, "Vmag": "11.1-11.6"},
        "V_mag": {"min": float(np.min(V)), "median": float(np.median(V)), "max": float(np.max(V))},
        "snr": {"median": float(np.median(snr)), "max": float(np.max(snr)),
                "frac_ge_3": float(np.mean(snr >= 3)), "frac_ge_5": float(np.mean(snr >= 5)),
                "n_ge_3": int(np.sum(snr >= 3))},
        "single_frame_limiting_V_for_SNR5": lim5,
        "stacked_faint_background": {
            "total_signal_e": total_e, "per_pixel_e": bg_per_pix,
            "read_noise_e": float(cfg.read_noise_e), "per_pixel_over_read_noise": bg_per_pix / float(cfg.read_noise_e),
            "per_pixel_var_over_read_var": bg_per_pix / read_var,
        },
        "conclusion": "exposure-limited confirmed if frac_ge_3≈0 and per_pixel stacked background << read noise",
    }
    (OUT / "rev2_gaia_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    # save the catalog for reproducibility
    np.savez(OUT / "gaia_fov.npz", V=V, Ne=Ne, snr=snr)
    print(json.dumps(res, indent=2))
    print(f"[rev2] artifacts in {OUT}")


if __name__ == "__main__":
    main()
