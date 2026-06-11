"""List resolved and missing files referenced by a SPICE meta-kernel."""

from __future__ import annotations

import argparse
import json

from dart_sim.spice_backend import parse_meta_kernel_paths


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta-kernel", required=True)
    args = parser.parse_args()
    report = parse_meta_kernel_paths(args.meta_kernel)
    print(json.dumps({
        "meta_kernel": str(report.meta_kernel),
        "resolved": [str(path) for path in report.resolved],
        "missing": [str(path) for path in report.missing],
    }, indent=2))
    return 2 if report.missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
