"""Command-line interface for simulation, inspection, and validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from astropy.io import fits

from .io import write_run
from .scene import prepare_config
from .simulator import Simulator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dart-sim")
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate-config", help="validate a YAML configuration")
    validate.add_argument("config")
    inspect = sub.add_parser("inspect", help="inspect a FITS image")
    inspect.add_argument("fits")
    simulate = sub.add_parser("simulate", help="run a simulation")
    simulate.add_argument("--config", required=True)
    simulate.add_argument(
        "--input-mode",
        choices=["direct", "physical", "preset", "template", "spice"],
    )
    simulate.add_argument("--output-dir", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "validate-config":
        config = prepare_config(args.config)
        print(f"valid: {len(config.targets)} targets")
        return 0
    if args.command == "inspect":
        path = Path(args.fits)
        data = fits.getdata(path)
        header = fits.getheader(path)
        print(json.dumps({
            "path": str(path),
            "shape": list(data.shape),
            "dtype": str(data.dtype),
            "exposure_s": header.get("EXPTIME"),
            "target_count": header.get("NTARGET"),
        }, indent=2))
        return 0
    result = Simulator(
        prepare_config(args.config, input_mode=args.input_mode)
    ).run()
    paths = write_run(result, args.output_dir)
    print(json.dumps({"output_dir": args.output_dir, "frames": len(paths["fits"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
