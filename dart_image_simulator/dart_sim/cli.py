"""Chinese command-line interface for all public simulator pipelines."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

from astropy.io import fits
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .errors import DartSimError
from .models import TaskCapabilities
from .raw_pipeline import load_raw_input, resolve_authoritative_raw_path
from .services import (
    analyze_snr,
    build_catalog,
    process_real_raw,
    run_experiment_service,
    simulate,
    validate_config,
    write_products,
)
from .tycho2 import iter_tycho2_cache


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dart-sim",
        description="DART/DRACO 浮点图像仿真、可观测性分析与 RAW 恢复工具",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate-config", help="校验 YAML 配置")
    validate.add_argument("config")

    inspect = sub.add_parser("inspect", help="检查 FITS 科学图像")
    inspect.add_argument("fits")

    simulation = sub.add_parser("simulate", help="运行正向仿真")
    simulation.add_argument("--config", required=True)
    simulation.add_argument(
        "--input-mode",
        choices=["direct", "physical", "preset", "template", "spice"],
    )
    simulation.add_argument("--output-dir", required=True)

    experiment = sub.add_parser("experiment", help="run backend sequence experiment")
    experiment_sub = experiment.add_subparsers(
        dest="experiment_command",
        required=True,
    )
    experiment_run = experiment_sub.add_parser("run", help="run parameter sweep")
    experiment_run.add_argument("--config", required=True)
    experiment_run.add_argument("--output-dir", required=True)

    catalog = sub.add_parser("catalog", help="构建或筛选 Tycho-2 本地星表")
    catalog_sub = catalog.add_subparsers(dest="catalog_command", required=True)
    catalog_build = catalog_sub.add_parser("build", help="构建 SQLite 缓存")
    catalog_build.add_argument("--source-root", required=True)
    catalog_build.add_argument("--pattern", default="tyc2.dat.[0-9][0-9]")
    catalog_build.add_argument("--output", required=True)
    catalog_build.add_argument("--skip-malformed", action="store_true")
    catalog_subset = catalog_sub.add_parser("subset", help="导出亮度筛选子表")
    catalog_subset.add_argument("--cache", required=True)
    catalog_subset.add_argument("--output", required=True)
    catalog_subset.add_argument("--max-mag", type=float, default=15.0)
    catalog_gaia = catalog_sub.add_parser(
        "gaia", help="查询 Gaia 并生成投影 csv_pixel 星表"
    )
    catalog_gaia.add_argument("--ra", type=float, required=True)
    catalog_gaia.add_argument("--dec", type=float, required=True)
    catalog_gaia.add_argument("--radius-deg", type=float, default=0.05)
    catalog_gaia.add_argument("--mag-limit", type=float, default=16.0)
    catalog_gaia.add_argument("--width", type=int, default=1024)
    catalog_gaia.add_argument("--height", type=int, default=1024)
    catalog_gaia.add_argument("--pixel-pitch-um", type=float, default=13.0)
    catalog_gaia.add_argument("--focal-length-m", type=float, default=2.6283343)
    catalog_gaia.add_argument("--roll-deg", type=float, default=0.0)
    catalog_gaia.add_argument("--output", required=True)

    snr = sub.add_parser("snr", help="电子域 SNR 与极限星等")
    snr_sub = snr.add_subparsers(dest="snr_command", required=True)
    snr_plot = snr_sub.add_parser("plot", help="生成星等-曝光-SNR 图")
    snr_plot.add_argument("--config", required=True)
    snr_plot.add_argument("--output-dir", required=True)
    snr_plot.add_argument("--min-mag", type=float, default=5.0)
    snr_plot.add_argument("--max-mag", type=float, default=16.0)
    snr_plot.add_argument("--mag-steps", type=int, default=111)
    snr_plot.add_argument("--min-exposure-ms", type=float, default=1.0)
    snr_plot.add_argument("--max-exposure-ms", type=float, default=100.0)
    snr_plot.add_argument("--exposure-steps", type=int, default=81)

    raw = sub.add_parser("raw", help="处理真实 DART/DRACO RAW")
    raw_sub = raw.add_subparsers(dest="raw_command", required=True)
    raw_process = raw_sub.add_parser("process", help="生成保星去噪估计")
    raw_process.add_argument("--input", required=True)
    raw_process.add_argument("--output-dir", required=True)
    raw_process.add_argument(
        "--preset",
        choices=["conservative", "standard", "strong"],
        default="standard",
    )
    raw_process.add_argument("--gain-e-per-dn", type=float, default=15.0)
    raw_process.add_argument("--bit-depth", type=int, default=16)
    raw_process.add_argument("--orientation", default="detector_native")
    raw_process.add_argument("--overwrite", action="store_true")

    raw_folder = raw_sub.add_parser(
        "process-folder", help="批量处理整个文件夹内的 RAW（结果存入 dest，不改动原图）"
    )
    raw_folder.add_argument("--input-dir", required=True)
    raw_folder.add_argument(
        "--dest", default=None, help="默认在输入文件夹内的 processed 子目录"
    )
    raw_folder.add_argument(
        "--preset",
        choices=["conservative", "standard", "strong"],
        default="standard",
    )
    raw_folder.add_argument("--gain-e-per-dn", type=float, default=15.0)
    raw_folder.add_argument("--bit-depth", type=int, default=16)
    raw_folder.add_argument("--orientation", default="detector_native")
    raw_folder.add_argument(
        "--no-overwrite",
        action="store_true",
        help="若每个文件的结果子目录已存在则报错而不是覆盖",
    )

    gui = sub.add_parser("gui", help="启动中文 Streamlit 工作台")
    gui.add_argument("--port", type=int, default=8501)

    fetch = sub.add_parser("fetch", help="首次下载缺失的核心文件（SPICE 内核）")
    fetch_sub = fetch.add_subparsers(dest="fetch_command", required=True)
    fetch_dart = fetch_sub.add_parser(
        "dart-spice", help="下载最小 DART 内核集并生成本地 meta-kernel"
    )
    fetch_dart.add_argument("--dest", required=True)
    fetch_dart.add_argument("--meta-kernel-name", default="dart_local.tm")
    fetch_dart.add_argument(
        "--force", action="store_true", help="重新下载已存在文件"
    )
    return parser


def _json_print(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


def _write_simulation_metadata(service, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    config = service.data["config"]
    (output / "normalized_config.json").write_text(
        json.dumps(asdict(config), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    (output / "run_provenance.json").write_text(
        json.dumps(
            {
                "operation": "simulate",
                "config_hash": service.data["config_hash"],
                "frame_count": len(service.data["result"].frames),
                "product_roles": ["scene_float", "detector_float", "raw_dn"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _catalog_subset(args: argparse.Namespace) -> dict:
    rows = [
        record
        for record in iter_tycho2_cache(args.cache)
        if record.johnson_v_mag is not None
        and record.johnson_v_mag <= args.max_mag
    ]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["catalog_id", "ra_deg", "dec_deg", "johnson_v_mag"])
        writer.writerows(
            (
                record.catalog_id,
                record.ra_deg,
                record.dec_deg,
                record.johnson_v_mag,
            )
            for record in rows
        )
    return {"output": output.resolve(), "record_count": len(rows)}


def _snr_plot(args: argparse.Namespace) -> dict:
    magnitudes = np.linspace(args.min_mag, args.max_mag, args.mag_steps)
    exposures_s = (
        np.geomspace(
            args.min_exposure_ms,
            args.max_exposure_ms,
            args.exposure_steps,
        )
        * 1e-3
    )
    service = analyze_snr(
        args.config,
        magnitudes=magnitudes,
        exposures_s=exposures_s,
    )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    grid = service.data["snr_grid"]
    csv_path = output / "snr_grid.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["exposure_s", "magnitude", "snr"])
        for row, exposure_s in enumerate(exposures_s):
            for column, magnitude in enumerate(magnitudes):
                writer.writerow([exposure_s, magnitude, grid[row, column]])
    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    mesh = axis.pcolormesh(
        exposures_s * 1000.0,
        magnitudes,
        np.log10(np.maximum(grid.T, 1e-9)),
        shading="auto",
        cmap="viridis",
    )
    axis.set_xscale("log")
    axis.invert_yaxis()
    axis.set_xlabel("曝光时间 / ms")
    axis.set_ylabel("视星等")
    figure.colorbar(mesh, ax=axis, label="log10(SNR)")
    figure.tight_layout()
    image_path = output / "snr_heatmap.png"
    figure.savefig(image_path, dpi=180)
    plt.close(figure)
    limits_path = output / "limiting_magnitude.json"
    limits_path.write_text(
        json.dumps(
            {
                "exposures_s": service.data["exposures_s"],
                "limiting_magnitude": service.data["limiting_magnitude"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "snr_grid": csv_path.resolve(),
        "heatmap": image_path.resolve(),
        "limiting_magnitude": limits_path.resolve(),
    }


def _run(args: argparse.Namespace) -> dict:
    if args.command == "validate-config":
        result = validate_config(args.config)
        return {
            "状态": "配置有效",
            "目标数": len(result.data["config"].targets),
            "配置哈希": result.data["config_hash"],
        }
    if args.command == "inspect":
        path = Path(args.fits)
        data = fits.getdata(path)
        header = fits.getheader(path)
        return {
            "路径": path.resolve(),
            "形状": list(data.shape),
            "数据类型": str(data.dtype),
            "曝光时间_s": header.get("EXPTIME"),
            "产品类型": header.get("PRODTYPE"),
            "目标数": header.get("NTARGET"),
        }
    if args.command == "simulate":
        service = simulate(args.config, input_mode=args.input_mode)
        output = Path(args.output_dir)
        written = write_products(service.data["result"], output)
        _write_simulation_metadata(service, output)
        return {
            "状态": "仿真完成",
            "输出目录": output.resolve(),
            "帧数": len(service.data["result"].frames),
            "配置哈希": service.data["config_hash"],
            "summary": written.data["paths"]["summary"],
        }
    if args.command == "experiment" and args.experiment_command == "run":
        service = run_experiment_service(args.config, args.output_dir)
        result = service.data["result"]
        return {
            "operation": "run_experiment",
            "case_count": service.data["case_count"],
            "failed_case_count": service.data["failed_case_count"],
            "output_dir": str(result.output_dir.resolve()),
            "cases": [
                {
                    "case_index": case.case_index,
                    "case_id": case.case_id,
                    "status": case.status,
                    "error": case.error,
                }
                for case in result.cases
            ],
        }
    if args.command == "catalog" and args.catalog_command == "build":
        sources = sorted(Path(args.source_root).glob(args.pattern))
        if not sources:
            raise FileNotFoundError(
                f"未找到 Tycho-2 分片：{args.source_root}/{args.pattern}"
            )
        service = build_catalog(
            sources,
            args.output,
            on_malformed="skip" if args.skip_malformed else "error",
        )
        return service.data
    if args.command == "catalog" and args.catalog_command == "subset":
        return _catalog_subset(args)
    if args.command == "catalog" and args.catalog_command == "gaia":
        from .gaia import (
            build_gaia_pixel_catalog,
            pixel_scale_rad,
            write_pixel_catalog_csv,
        )

        rows = build_gaia_pixel_catalog(
            args.ra, args.dec, args.radius_deg, args.mag_limit,
            args.width, args.height,
            pixel_scale_rad(args.pixel_pitch_um, args.focal_length_m),
            roll_deg=args.roll_deg,
        )
        output = write_pixel_catalog_csv(rows, args.output)
        return {
            "状态": "Gaia 投影星表已生成",
            "视场内星数": len(rows),
            "输出": str(output.resolve()),
        }
    if args.command == "snr" and args.snr_command == "plot":
        return _snr_plot(args)
    if args.command == "raw" and args.raw_command == "process":
        requested = Path(args.input)
        source = resolve_authoritative_raw_path(requested)
        raw = load_raw_input(
            source,
            capabilities=TaskCapabilities(
                simulation=True,
                spice=True,
                real_raw=True,
            ),
            fits_metadata={
                "product_role": "raw_dn",
                "gain_e_per_dn": args.gain_e_per_dn,
                "bit_depth": args.bit_depth,
                "orientation": args.orientation,
                "instrument": "DRACO",
            },
        )
        restored = process_real_raw(raw, preset=args.preset)
        written = write_products(
            restored.data["result"],
            args.output_dir,
            overwrite=args.overwrite,
        )
        return {
            "状态": "RAW 恢复完成",
            "请求输入": requested.resolve(),
            "科学输入": source.resolve(),
            "真值可用": False,
            "产品": written.data["paths"],
        }
    if args.command == "raw" and args.raw_command == "process-folder":
        from .raw_batch import process_raw_folder

        report = process_raw_folder(
            args.input_dir,
            args.dest,
            preset=args.preset,
            gain_e_per_dn=args.gain_e_per_dn,
            bit_depth=args.bit_depth,
            orientation=args.orientation,
            overwrite=not args.no_overwrite,
        )
        status = "批处理完成"
        if not report.outcomes:
            status = "未找到 RAW 输入"
        elif report.failed:
            status = "部分失败"
        return {
            "状态": status,
            "目标目录": str(report.dest.resolve()),
            "成功": len(report.processed),
            "失败": [
                {"文件": str(o.source), "错误": o.error} for o in report.failed
            ],
        }
    if args.command == "gui":
        app = Path(__file__).resolve().parents[1] / "app.py"
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(app),
                "--server.port",
                str(args.port),
            ],
            check=False,
        )
        if completed.returncode:
            raise RuntimeError(f"Streamlit 退出码：{completed.returncode}")
        return {"状态": "GUI 已退出"}
    if args.command == "fetch" and args.fetch_command == "dart-spice":
        from .data_fetch import fetch_dart_spice

        report, mk = fetch_dart_spice(
            args.dest,
            skip_existing=not args.force,
            meta_kernel_name=args.meta_kernel_name,
        )
        return {
            "状态": "下载完成" if report.ok else "部分失败",
            "下载": len(report.downloaded),
            "跳过": len(report.skipped),
            "失败": [
                {"文件": o.asset.rel_dest, "错误": o.error}
                for o in report.failed
            ],
            "meta_kernel": str(mk) if mk else None,
            "目录": str(report.root.resolve()),
        }
    raise ValueError("未知命令")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        _json_print(_run(args))
        return 0
    except FileNotFoundError as error:
        _json_print({"状态": "缺少外部数据", "错误": str(error), "退出码": 2})
        return 2
    except DartSimError as error:
        _json_print({"状态": "失败", **error.to_dict()})
        return 4 if error.code.startswith("SPICE-") else 1
    except (TypeError, ValueError) as error:
        _json_print({"状态": "配置或科学参数错误", "错误": str(error), "退出码": 1})
        return 1
    except OSError as error:
        _json_print({"状态": "输入输出失败", "错误": str(error), "退出码": 3})
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
