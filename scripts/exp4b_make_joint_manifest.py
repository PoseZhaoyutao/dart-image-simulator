"""Build combined sim+real training/val manifests for the joint-training experiment.

Concatenates the simulated candidate-patch manifest and the matched real-269
candidate-patch manifest (column union; the dataset loader reads via row.get so
missing columns are harmless). Output under output/exp4b_joint/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SIM = PROJECT_ROOT / "output/dart_sim_did_only_3000_clean_candidate_patches"
REAL = PROJECT_ROOT / "output/real_269_candidate_patches"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim-dir", type=Path, default=SIM)
    p.add_argument("--real-dir", type=Path, default=REAL)
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "output" / "exp4b_joint")
    p.add_argument("--seed", type=int, default=20260609)
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        s = pd.read_csv(args.sim_dir / f"{split}_manifest.csv")
        r = pd.read_csv(args.real_dir / f"{split}_manifest.csv")
        s["domain"] = "sim"
        r["domain"] = "real"
        both = pd.concat([s, r], ignore_index=True, sort=False)
        both = both.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
        both["rank"] = range(len(both))
        both.to_csv(out / f"{split}_manifest.csv", index=False)
        print(f"[joint] {split}: sim {len(s)} + real {len(r)} = {len(both)} -> {out / f'{split}_manifest.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
