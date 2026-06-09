"""Experiment 8: two-target (DID + DIM) resolvability characterization.

The user's primary problem is DID-only subpixel centroiding; the DID+DIM
two-target case is the explicitly deferred second problem. This script does not
build a full two-target resolver; it characterizes *when* two-target ID is even
feasible in the DART terminal geometry, from the existing DID+DIM simulation
manifest, so the paper can bound the second problem honestly.

For every frame it pairs the DID and DIM truths and reports:
  - angular/pixel separation between the two targets;
  - the secondary (DIM) SNR;
  - a resolvability flag (separation > 1 PSF FWHM AND DIM SNR > 3), i.e. the two
    targets are both detectable and optically separable.

Outputs under --output-dir: per_frame.csv, summary.json, fig_two_target.(png|svg).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adsunet.dart_raw_simulator import SimulationConfig  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path,
                   default=PROJECT_ROOT / "output/dart_sim_did_dim_3000_clean/simulated_manifest.csv")
    p.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output" / "exp8_two_target_resolvability")
    p.add_argument("--psf-sigma-px", type=float, default=SimulationConfig.psf_sigma_px)
    p.add_argument("--dim-snr-detect", type=float, default=3.0)
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fwhm = 2.0 * math.sqrt(2.0 * math.log(2.0)) * float(args.psf_sigma_px)
    df = pd.read_csv(args.manifest)

    rows = []
    for sidx, g in df.groupby("source_index"):
        did = g[g["target"] == "DID"]
        dim = g[g["target"] == "DIM"]
        if did.empty or dim.empty:
            continue
        did = did.iloc[0]
        dim = dim.iloc[0]
        sep = math.hypot(float(did["gt_x"]) - float(dim["gt_x"]),
                         float(did["gt_y"]) - float(dim["gt_y"]))
        dim_snr = float(dim["snr"])
        did_snr = float(did["snr"])
        resolvable = bool(sep > fwhm and dim_snr > float(args.dim_snr_detect))
        rows.append({
            "source_index": int(sidx),
            "separation_px": sep,
            "separation_fwhm": sep / fwhm,
            "did_snr": did_snr,
            "dim_snr": dim_snr,
            "range_km": float(did.get("range_km", float("nan"))),
            "resolvable": int(resolvable),
        })

    rdf = pd.DataFrame(rows)
    rdf.to_csv(out_dir / "per_frame.csv", index=False)

    sep = rdf["separation_px"].to_numpy()
    dim_snr = rdf["dim_snr"].to_numpy()
    summary = {
        "n_frames": int(len(rdf)),
        "psf_fwhm_px": fwhm,
        "separation_px": {"median": float(np.median(sep)), "p05": float(np.percentile(sep, 5)),
                          "p95": float(np.percentile(sep, 95)), "min": float(np.min(sep)),
                          "max": float(np.max(sep))},
        "dim_snr": {"median": float(np.median(dim_snr)), "min": float(np.min(dim_snr)),
                    "max": float(np.max(dim_snr))},
        "frac_separation_gt_fwhm": float(np.mean(sep > fwhm)),
        "frac_dim_detectable_snr3": float(np.mean(dim_snr > float(args.dim_snr_detect))),
        "frac_resolvable": float(rdf["resolvable"].mean()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
        axes[0].hist(sep, bins=40, color="#5477C4", alpha=0.85)
        axes[0].axvline(fwhm, color="#CC6F47", ls="--", label=f"1 PSF FWHM = {fwhm:.2f} px")
        axes[0].set_xlabel("DID-DIM separation (px)")
        axes[0].set_ylabel("Frames")
        axes[0].set_title(f"Two-target separation (median {np.median(sep):.2f} px)")
        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.25)
        sc = axes[1].scatter(sep, dim_snr, c=rdf["resolvable"], cmap="coolwarm_r", s=6, alpha=0.5)
        axes[1].axvline(fwhm, color="#CC6F47", ls="--")
        axes[1].axhline(args.dim_snr_detect, color="#444", ls=":")
        axes[1].set_xlabel("DID-DIM separation (px)")
        axes[1].set_ylabel("DIM (secondary) SNR")
        axes[1].set_yscale("log")
        axes[1].set_title(f"Resolvable (sep>FWHM & SNR>3): {summary['frac_resolvable']*100:.1f}% of frames")
        axes[1].grid(True, which="both", alpha=0.25)
        fig.tight_layout()
        for ext in ("png", "svg"):
            fig.savefig(out_dir / f"fig_two_target.{ext}", dpi=160, bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:
        print(f"[warn] figure skipped: {exc}")

    print("[exp8] summary:", json.dumps(summary, indent=2))
    print(f"[exp8] artifacts in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
