"""Build a local Tycho-2 SQLite cache without modifying source catalog files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from dart_sim.tycho2 import build_tycho2_cache


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="构建 Tycho-2 本地只读科学缓存")
    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="Tycho-2 I/259 数据目录，例如 E:/Datasets/Tycho2/I_259",
    )
    parser.add_argument(
        "--pattern",
        default="tyc2.dat.[0-9][0-9]",
        help="主表分片匹配模式",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "output/dart_image_simulator_catalogs/tycho2_cache/tycho2.sqlite"
        ),
    )
    parser.add_argument(
        "--skip-malformed",
        action="store_true",
        help="跳过坏行并在元数据中记录数量；默认遇到坏行立即失败",
    )
    args = parser.parse_args()

    sources = sorted(args.source_root.glob(args.pattern))
    if not sources:
        parser.error(
            f"未在 {args.source_root} 找到匹配 {args.pattern!r} 的 Tycho-2 分片"
        )
    metadata = build_tycho2_cache(
        sources,
        args.output,
        on_malformed="skip" if args.skip_malformed else "error",
    )
    print(f"缓存已写入: {args.output.resolve()}")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
