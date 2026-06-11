"""List resolved and missing files referenced by a SPICE meta-kernel."""

from __future__ import annotations

import argparse
import json
import sys

from dart_sim.errors import DartSimError
from dart_sim.spice_backend import parse_meta_kernel_paths


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta-kernel", required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        report = parse_meta_kernel_paths(args.meta_kernel)
    except DartSimError as error:
        if args.json:
            print(json.dumps(error.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(error)
        return 2 if error.code in {"SPICE-E001", "SPICE-E002"} else 1
    payload = {
        "meta_kernel": str(report.meta_kernel),
        "resolved": [str(path) for path in report.resolved],
        "missing": [str(path) for path in report.missing],
        "parse_errors": list(report.parse_errors),
        "kernel_types": report.kernel_types,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print("SPICE 内核预检")
        print(f"Meta-kernel：{report.meta_kernel}")
        print(f"已解析文件：{len(report.resolved)}")
        if report.missing:
            print(f"缺失文件：{len(report.missing)}")
            for path in report.missing:
                print(f"  - {path}")
        if report.parse_errors:
            print(f"解析错误：{len(report.parse_errors)}")
            for message in report.parse_errors:
                print(f"  - {message}")
        if not report.missing and not report.parse_errors:
            print("状态：通过")
    if report.parse_errors:
        return 1
    return 2 if report.missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
