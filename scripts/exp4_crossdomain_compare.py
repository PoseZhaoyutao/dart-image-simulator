"""Experiment 4: consolidate the sim->real cross-domain centroid comparison.

Reads the three evaluate_raw_centroid summaries (sim-trained on sim, sim-trained
on real, real-trained on real) plus the real candidate-box prior, and produces a
single comparison table + bar figure that quantifies the domain gap.

The honest conclusion: a sim-only ADSUNet is near-perfect in-domain but does not
transfer to real DART patches (it collapses to ~the candidate prior), whereas a
real-trained network beats the prior -> the task is learnable; the failure is the
sim->real domain gap, which the float-truth framework lets us measure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def net_median(summary_csv: Path, method: str = "network_weighted") -> float:
    d = pd.read_csv(summary_csv)
    row = d[d["method"] == method]
    return float(row["err_px_median"].iloc[0]) if not row.empty else float("nan")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim-on-sim", type=Path, default=PROJECT_ROOT / "output/exp4_eval_sim_on_sim/raw_centroid_summary.csv")
    p.add_argument("--sim-on-real", type=Path, default=PROJECT_ROOT / "output/exp4_eval_sim_on_real/raw_centroid_summary.csv")
    p.add_argument("--real-on-real", type=Path,
                   default=PROJECT_ROOT / "output/adsunet_raw_patch_full/eval_adsunet_raw_sigma1_shift16_e40/raw_centroid_summary.csv")
    p.add_argument("--real-test-manifest", type=Path, default=PROJECT_ROOT / "output/adsunet_raw_patch_full/test_manifest.csv")
    p.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output" / "exp4_crossdomain_comparison")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    candidate_floor = float(pd.read_csv(args.real_test_manifest)["candidate_err_px"].median())
    sim_on_sim = net_median(args.sim_on_sim)
    sim_on_real = net_median(args.sim_on_real)
    real_on_real = net_median(args.real_on_real)

    comparison = {
        "metric": "network_weighted err_px_median",
        "sim_trained_on_sim_test_in_domain": sim_on_sim,
        "sim_trained_on_real_test_cross_domain": sim_on_real,
        "real_trained_on_real_test_reference": real_on_real,
        "real_candidate_box_prior_floor": candidate_floor,
        "domain_gap_factor_in_to_cross": (sim_on_real / sim_on_sim) if sim_on_sim else None,
        "interpretation": {
            "in_domain": "sim-only ADSUNet learns the simulated centroid almost perfectly",
            "cross_domain": "transferred to real DART it does not correct (>= candidate prior): no benefit",
            "reference": "a real-trained network beats the prior -> the task is learnable on real data",
            "conclusion": "naive sim-only training is insufficient; domain adaptation / few-shot real fine-tuning is the next step",
        },
    }
    (out_dir / "crossdomain_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        labels = ["sim-trained\n-> sim\n(in-domain)", "sim-trained\n-> real\n(cross-domain)",
                  "real-trained\n-> real\n(reference)", "candidate\nprior\n(floor)"]
        vals = [sim_on_sim, sim_on_real, real_on_real, candidate_floor]
        colors = ["#1B8A8F", "#CC6F47", "#2E4780", "#9aa0b4"]
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        bars = ax.bar(labels, vals, color=colors, alpha=0.9)
        ax.set_yscale("log")
        ax.set_ylabel("Centroid error median (px), log scale")
        ax.set_title("Sim->real cross-domain gap (ADSUNet, real DART patches)")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}" if v < 1 else f"{v:.2f}",
                    ha="center", va="bottom", fontsize=9)
        ax.grid(True, axis="y", which="both", alpha=0.25)
        fig.tight_layout()
        for ext in ("png", "svg"):
            fig.savefig(out_dir / f"fig_crossdomain.{ext}", dpi=160, bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:
        print(f"[warn] figure skipped: {exc}")

    print("[exp4] cross-domain comparison:")
    print(json.dumps(comparison, indent=2))
    print(f"[exp4] artifacts in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
