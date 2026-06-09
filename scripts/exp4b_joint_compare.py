"""Experiment 4b: corrected cross-domain + joint sim/real training comparison.

Reads the 3 (training regime) x 2 (test domain) evaluations on matched-format
sim and real-269 candidate patches and builds a comparison table + grouped bar
figure. Training regimes: sim-only, real-only, joint(sim+real). Test domains:
simulated test, real-269 test. Reports the learned network (network_weighted)
and the training-free classical constrained-PSF (psf_current) as reference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EVALS = {
    ("sim", "sim"): "output/exp4_eval_sim_on_sim",
    ("sim", "real"): "output/exp4b_eval_simonly_on_real",
    ("real", "sim"): "output/exp4b_eval_real_trained_on_sim",
    ("real", "real"): "output/exp4b_eval_real_trained_on_real",
    ("joint", "sim"): "output/exp4b_eval_joint_on_sim",
    ("joint", "real"): "output/exp4b_eval_joint_on_real",
}


def med(path: Path, method: str) -> float:
    d = pd.read_csv(path / "raw_centroid_summary.csv")
    row = d[d["method"] == method]
    return float(row["err_px_median"].iloc[0]) if not row.empty else float("nan")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output" / "exp4b_joint_comparison")
    args = p.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    table = {}
    classical = {}
    for (train, test), rel in EVALS.items():
        path = PROJECT_ROOT / rel
        if not (path / "raw_centroid_summary.csv").exists():
            print(f"[warn] missing {rel}")
            continue
        table[(train, test)] = med(path, "network_weighted")
        classical[(train, test)] = med(path, "psf_current")

    # classical is training-free: per test domain it should match across regimes.
    classical_by_test = {}
    for (train, test), v in classical.items():
        classical_by_test.setdefault(test, []).append(v)
    classical_by_test = {k: float(pd.Series(v).median()) for k, v in classical_by_test.items()}

    result = {
        "network_weighted_median_px": {f"{tr}_on_{te}": table.get((tr, te)) for tr in ("sim", "real", "joint") for te in ("sim", "real")},
        "classical_constrained_psf_median_px": classical_by_test,
        "interpretation": {
            "corrected_cross_domain_sim_on_real": table.get(("sim", "real")),
            "joint_on_real_vs_real_only_on_real": {
                "joint": table.get(("joint", "real")),
                "real_only": table.get(("real", "real")),
            },
            "joint_on_sim_vs_sim_only_on_sim": {
                "joint": table.get(("joint", "sim")),
                "sim_only": table.get(("sim", "sim")),
            },
        },
    }
    (out / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        regimes = ["sim", "real", "joint"]
        labels = {"sim": "sim-only", "real": "real-only", "joint": "joint (sim+real)"}
        x = np.arange(2)  # sim test, real test
        width = 0.25
        colors = {"sim": "#1B8A8F", "real": "#2E4780", "joint": "#CC6F47"}
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for i, reg in enumerate(regimes):
            vals = [table.get((reg, "sim"), np.nan), table.get((reg, "real"), np.nan)]
            bars = ax.bar(x + (i - 1) * width, vals, width, label=labels[reg], color=colors[reg], alpha=0.9)
            for b, v in zip(bars, vals):
                if np.isfinite(v):
                    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}" if v >= 0.1 else f"{v:.3f}",
                            ha="center", va="bottom", fontsize=8)
        # classical reference lines per test domain
        for j, te in enumerate(("sim", "real")):
            cv = classical_by_test.get(te)
            if cv:
                ax.hlines(cv, x[j] - 0.4, x[j] + 0.4, color="#888", ls="--", lw=1.2)
                ax.text(x[j], cv, f" classical {cv:.2f}", va="bottom", ha="left", fontsize=7, color="#555")
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(["test on SIM", "test on REAL (269)"])
        ax.set_ylabel("network centroid error median (px), log scale")
        ax.set_title("Joint sim+real training vs sim-only / real-only (matched datasets)")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", which="both", alpha=0.25)
        fig.tight_layout()
        for ext in ("png", "svg"):
            fig.savefig(out / f"fig_joint_compare.{ext}", dpi=160, bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:
        print(f"[warn] figure skipped: {exc}")

    print(json.dumps(result, indent=2))
    print(f"[exp4b] artifacts in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
