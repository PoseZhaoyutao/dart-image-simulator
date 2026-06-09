from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_GT = Path("dart_e2e/outputs/metrics/per_frame_results_full.csv")
DEFAULT_ROOT = Path("output/adsunet_raw_patch_full")


METHOD_ROUTING = {
    "point_source": {
        "keep_for_point_training": True,
        "method_family": "point_source_centroiding",
        "recommended_method": "raw-patch ADSUNet heatmap + PSF/IWC centroid refinement",
        "reason": "目标近似点扩散函数，适合点源检测、PSF 拟合和亚像素质心提取。",
    },
    "extended_source": {
        "keep_for_point_training": False,
        "method_family": "extended_body_navigation",
        "recommended_method": "limb/ellipse/silhouette fitting, photocenter, shape-template registration",
        "reason": "目标已呈扩展盘面或非点状光斑，点源 PSF 假设失效，质心应转为轮廓、边缘或形状模型估计。",
    },
    "texture_visible": {
        "keep_for_point_training": False,
        "method_family": "texture_feature_navigation",
        "recommended_method": "feature matching, optical flow, template/terrain-relative registration, keypoint tracking",
        "reason": "表面纹理已经可见，目标不再是单个点源，应使用纹理/地形相对导航或图像配准类方法。",
    },
    "skipped": {
        "keep_for_point_training": False,
        "method_family": "quality_control",
        "recommended_method": "manual QC or exclusion",
        "reason": "该帧未进入有效处理阶段，训练和评测均应排除。",
    },
}


def method_for_stage(stage: str) -> dict[str, Any]:
    return METHOD_ROUTING.get(
        str(stage),
        {
            "keep_for_point_training": False,
            "method_family": "unknown_stage",
            "recommended_method": "manual audit before training",
            "reason": "未知阶段不能默认并入点源训练集，需人工核验目标形态。",
        },
    )


def summarize_split_stages(root: Path) -> pd.DataFrame:
    rows = []
    for split in ["train", "val", "test"]:
        manifest = root / f"{split}_manifest.csv"
        if not manifest.exists():
            rows.append({
                "split": split,
                "stage": "missing_manifest",
                "count": 0,
                "keep_for_point_training": False,
                "non_point_count": 0,
            })
            continue
        df = pd.read_csv(manifest)
        counts = df["stage"].fillna("missing_stage").value_counts().sort_index()
        for stage, count in counts.items():
            route = method_for_stage(str(stage))
            rows.append({
                "split": split,
                "stage": str(stage),
                "count": int(count),
                "keep_for_point_training": bool(route["keep_for_point_training"]),
                "non_point_count": 0 if route["keep_for_point_training"] else int(count),
            })
    return pd.DataFrame(rows)


def excluded_non_point_targets(gt_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(gt_csv)
    df["stage"] = df["stage"].fillna("missing_stage").astype(str)
    route_rows = []
    for stage in df["stage"]:
        route_rows.append(method_for_stage(stage))
    route_df = pd.DataFrame(route_rows)
    out = pd.concat([df.reset_index(drop=True), route_df], axis=1)
    out = out[~out["keep_for_point_training"].astype(bool)].copy()

    columns = [
        "frame",
        "filename",
        "utc",
        "stage",
        "gt_body",
        "has_gt",
        "gt_x",
        "gt_y",
        "range_km",
        "snr",
        "apparent_diam_px",
        "extent_px",
        "raw_path",
        "cal_path",
        "method_family",
        "recommended_method",
        "reason",
    ]
    existing = [col for col in columns if col in out.columns]
    return out[existing].sort_values(["stage", "frame"], kind="mergesort")


def routing_summary(gt_csv: Path, split_audit: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_csv(gt_csv)
    rows = []
    for stage, count in df["stage"].fillna("missing_stage").astype(str).value_counts().sort_index().items():
        route = method_for_stage(stage)
        rows.append({
            "stage": stage,
            "total_frames": int(count),
            "in_current_point_splits": int(
                split_audit.loc[split_audit["stage"] == stage, "count"].sum()
            ),
            "keep_for_point_training": bool(route["keep_for_point_training"]),
            "method_family": route["method_family"],
            "recommended_method": route["recommended_method"],
            "reason": route["reason"],
        })
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit point-source split filtering and route non-point target stages to other methods."
    )
    parser.add_argument("--gt-csv", type=Path, default=DEFAULT_GT)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir or (args.root / "stage_filter_audit")
    output_dir.mkdir(parents=True, exist_ok=True)

    split_audit = summarize_split_stages(args.root)
    excluded = excluded_non_point_targets(args.gt_csv)
    summary = routing_summary(args.gt_csv, split_audit)
    split_audit.to_csv(output_dir / "split_stage_counts.csv", index=False)
    excluded.to_csv(output_dir / "excluded_non_point_targets.csv", index=False)
    summary.to_csv(output_dir / "method_routing_summary.csv", index=False)

    result = {
        "split_non_point_count": int(split_audit["non_point_count"].sum()),
        "excluded_non_point_count": int(len(excluded)),
        "outputs": {
            "split_stage_counts": str(output_dir / "split_stage_counts.csv"),
            "excluded_non_point_targets": str(output_dir / "excluded_non_point_targets.csv"),
            "method_routing_summary": str(output_dir / "method_routing_summary.csv"),
        },
    }
    (output_dir / "stage_filter_audit.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["split_non_point_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
