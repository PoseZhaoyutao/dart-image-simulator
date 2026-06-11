from __future__ import annotations

import argparse
from pathlib import Path

from dart_sim import Simulator, prepare_config
from dart_sim.io import write_run


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=Path(__file__).parents[1] / "configs" / "short_exposure.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", default="output/dart_image_simulator_examples/short_exposure")
    args = parser.parse_args()
    config = prepare_config(args.config)
    if args.seed is not None:
        from dataclasses import replace
        config = replace(config, seed=args.seed)
    paths = write_run(Simulator(config).run(), args.output_dir)
    print(paths["summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
