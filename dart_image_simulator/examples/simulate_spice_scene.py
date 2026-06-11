from __future__ import annotations

import argparse
from pathlib import Path

from dart_sim import Simulator, prepare_config
from dart_sim.io import write_run


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parents[1] / "configs" / "spice_multi_target.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/dart_image_simulator_examples/spice"),
    )
    args = parser.parse_args()
    config = prepare_config(args.config, input_mode="spice")
    paths = write_run(Simulator(config).run(), args.output_dir)
    print(paths["summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
