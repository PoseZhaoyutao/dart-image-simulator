"""Rev-1 ablation: build single-frame manifests (temporal diff channels zeroed).

Setting prev_image_fits = next_image_fits = image_fits makes build_temporal_channels
return [current, 0, 0] — the network sees only the current frame. Training the same
ADSUNet on these vs the temporal manifests isolates the temporal-input contribution.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "rev1_singleframe"
OUT.mkdir(parents=True, exist_ok=True)

SRC = {
    "joint_train": ROOT / "output/exp4b_joint/train_manifest.csv",
    "joint_val": ROOT / "output/exp4b_joint/val_manifest.csv",
    "sim_test": ROOT / "output/dart_sim_did_only_3000_clean_candidate_patches/test_manifest.csv",
    "real_test": ROOT / "output/real_269_candidate_patches/test_manifest.csv",
}

for name, p in SRC.items():
    d = pd.read_csv(p)
    if "image_fits" not in d.columns:
        raise SystemExit(f"{p} lacks image_fits")
    d["prev_image_fits"] = d["image_fits"]
    d["next_image_fits"] = d["image_fits"]
    out = OUT / f"{name}.csv"
    d.to_csv(out, index=False)
    print(f"[rev1] {name}: {len(d)} rows -> {out}")
print("[rev1] single-frame manifests ready")
